import os
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict
from pydantic import ValidationError

import dotenv
import argparse
from tqdm import tqdm

import langchain_core.exceptions
from langchain_openai import ChatOpenAI
from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from structure import Structure

if os.path.exists('.env'):
    dotenv.load_dotenv()
template = open("template.txt", "r").read()
system = open("system.txt", "r").read()


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to the jsonline data file")
    parser.add_argument("--max_workers", type=int, default=5, help="Maximum number of parallel workers")
    return parser.parse_args()


def validated_ai(value):
    """正常输出与修复后的结果使用相同的五字段校验。"""
    ai = Structure.model_validate(value).model_dump()
    if any(v.strip() in ("", "...", "…", "Error") for v in ai.values()):
        raise ValueError("Empty or placeholder field in AI summary")
    return ai


def recover_ai(message):
    """只解析工具参数，优先处理最后一次工具调用，跳过思考中的示例。"""
    marker = "Function Structure arguments:"
    if marker not in message:
        return None
    raw = message.split(marker, 1)[1].split("are not valid JSON", 1)[0].strip()
    if "<tool_call>" in raw:
        raw = raw.rsplit("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
    elif "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1].strip() or raw.split("</think>", 1)[0].strip()
    raw = raw.removesuffix("</tool_call>").strip()
    # 先保留所有合法 JSON 转义。仅在解析失败时修复非法的 LaTeX 反斜杠。
    try:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = json.loads(re.sub(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
                                       lambda m: '\\\\' if m[0] == '\\' else m[0], raw))
        return validated_ai(value)
    except ValueError:
        return None


def process_single_item(chain, item: Dict, language: str) -> Dict:
    """处理单个数据项"""
    try:
        response: Structure = chain.invoke({
            "language": language,
            "content": item['summary']
        })
        ai = validated_ai(response)
    except langchain_core.exceptions.OutputParserException as e:
        ai = recover_ai(str(e))
        if ai is None:
            raise ValueError("Could not recover a valid tool response") from e
        print(f"Recovered AI summary for {item['id']}", file=sys.stderr)
    return {**item, "AI": ai}


def process_all_items(data: List[Dict], model_name: str, language: str, max_workers: int) -> List[Dict]:
    """并行处理所有数据项"""
    llm = ChatOpenAI(model=model_name).with_structured_output(Structure, method="function_calling")
    print('Connect to:', model_name, file=sys.stderr)

    prompt_template = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(system),
        HumanMessagePromptTemplate.from_template(template=template)
    ])
    chain = prompt_template | llm

    processed_data = [None] * len(data)
    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(process_single_item, chain, item, language): idx
            for idx, item in enumerate(data)
        }
        for future in tqdm(as_completed(future_to_idx), total=len(data), desc="Processing items"):
            idx = future_to_idx[future]
            try:
                processed_data[idx] = future.result()
            except Exception as e:
                # 保留原论文，确保 Markdown 转换始终能读取五个字段。
                failed += 1
                item = data[idx]
                status = getattr(e, "status_code", None)
                reason = type(e).__name__
                if status is not None:
                    reason += f" HTTP {status}"
                elif isinstance(e, ValidationError):
                    reason += " " + str([err["loc"] for err in e.errors(include_input=False)])
                print(f"AI failed for {item.get('id', idx)}: {reason}", file=sys.stderr)
                processed_data[idx] = {
                    **item,
                    "AI": dict.fromkeys(Structure.model_fields, "Error"),
                }

    if failed:
        print(f"AI summaries unavailable: {failed}/{len(data)}", file=sys.stderr)
        if failed == len(data):
            raise RuntimeError("All AI summaries failed. Check the model and API settings.")
    return processed_data


def main():
    args = parse_args()
    model_name = os.environ.get("MODEL_NAME", 'deepseek-chat')
    language = os.environ.get("LANGUAGE", 'Chinese')

    target_file = args.data.replace('.jsonl', f'_AI_enhanced_{language}.jsonl')
    if os.path.exists(target_file):
        os.remove(target_file)
        print(f'Removed existing file: {target_file}', file=sys.stderr)

    data = []
    with open(args.data, "r") as f:
        for line in f:
            data.append(json.loads(line))

    seen_ids = set()
    unique_data = []
    for item in data:
        if item['id'] not in seen_ids:
            seen_ids.add(item['id'])
            unique_data.append(item)

    data = unique_data
    print('Open:', args.data, file=sys.stderr)

    processed_data = process_all_items(
        data,
        model_name,
        language,
        args.max_workers
    )

    with open(target_file, "w") as f:
        for item in processed_data:
            f.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    main()
