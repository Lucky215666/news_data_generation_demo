import json
import os
import re
import time
from typing import Any, Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


load_dotenv()

INPUT_FILE = "raw_news.csv"
OUTPUT_FILE = "generated_news.jsonl"
FAILED_FILE = "failed_news.jsonl"
REPORT_FILE = "quality_report.xlsx"

MODEL_NAME = os.getenv("MODEL_NAME", "qwen-plus")
PROMPT_VERSION = "v1"
MOCK_MODE = os.getenv("MOCK_MODE", "1") == "1"


def clean_text(value: Any) -> str:
    """基础文本清洗：去空值、去多余空格、压缩换行。"""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def build_prompt(row: Dict[str, str]) -> str:
    """根据单条新闻构造 Prompt。"""
    return f"""
你是一个严谨的数据生成助手。请基于下面的新闻原文，生成结构化训练数据。

要求：
1. summary：用 80 到 120 字总结新闻核心内容。
2. qa_pairs：生成 2 个问答对，答案必须来自原文，不允许编造。
3. tags：生成 1 到 3 个标签，标签应简短、准确。
4. 只输出 JSON，不要输出 Markdown，不要输出解释。
5. JSON 字段必须严格包含：id、title、category、summary、qa_pairs、tags。

新闻 ID：{row["id"]}
标题：{row["title"]}
频道：{row["category"]}
正文：{row["content"]}

请输出如下 JSON 格式：
{{
  "id": "{row["id"]}",
  "title": "{row["title"]}",
  "category": "{row["category"]}",
  "summary": "...",
  "qa_pairs": [
    {{"question": "...", "answer": "..."}},
    {{"question": "...", "answer": "..."}}
  ],
  "tags": ["...", "..."]
}}
""".strip()


def get_client() -> OpenAI:
    """初始化 OpenAI-compatible 客户端。"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    if not api_key:
        raise ValueError("缺少 DASHSCOPE_API_KEY，请在 .env 中配置。")

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
    )


def mock_generate(row: Dict[str, str]) -> str:
    """无 API Key 时的模拟模型输出，用于先跑通流程。"""
    result = {
        "id": row["id"],
        "title": row["title"],
        "category": row["category"],
        "summary": f"{row['title']}。该新闻主要围绕{row['category']}领域展开，介绍了相关背景、应用进展和实际影响，并指出后续仍需要关注质量控制、数据安全、落地效果和用户体验等问题。",
        "qa_pairs": [
            {
                "question": "这条新闻主要关注什么内容？",
                "answer": f"主要关注{row['category']}领域中与「{row['title']}」相关的情况。"
            },
            {
                "question": "新闻中提到后续需要关注哪些问题？",
                "answer": "需要关注质量控制、数据安全、落地效果和用户体验等问题。"
            }
        ],
        "tags": [row["category"], "AI", "数据生成"]
    }
    return json.dumps(result, ensure_ascii=False)


def call_model(prompt: str, row: Dict[str, str]) -> Tuple[str, Dict[str, Any]]:
    """调用模型，返回模型文本和 usage 信息。"""
    if MOCK_MODE:
        return mock_generate(row), {"mock": True}

    client = get_client()

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "你是一个严谨的数据生成助手，只输出符合要求的 JSON。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=1000,
    )

    text = completion.choices[0].message.content
    usage = completion.usage.model_dump() if completion.usage else {}
    return text, usage


def extract_json(text: str) -> Dict[str, Any]:
    """从模型输出中提取 JSON。兼容 ```json 代码块。"""
    if not text:
        raise ValueError("模型输出为空")

    text = text.strip()

    text = re.sub(r"^```json", "", text)
    text = re.sub(r"^```", "", text)
    text = re.sub(r"```$", "", text)
    text = text.strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError("未找到合法 JSON 对象")

    json_text = text[start:end + 1]
    return json.loads(json_text)


def validate_record(record: Dict[str, Any]) -> List[str]:
    """自动质检，返回错误列表。"""
    errors = []

    required_fields = ["id", "title", "category", "summary", "qa_pairs", "tags"]
    for field in required_fields:
        if field not in record:
            errors.append(f"字段缺失:{field}")

    if errors:
        return errors

    if not isinstance(record["summary"], str) or not record["summary"].strip():
        errors.append("summary为空")
    else:
        summary_len = len(record["summary"])
        if summary_len < 60 or summary_len > 160:
            errors.append(f"summary长度异常:{summary_len}")

    if not isinstance(record["qa_pairs"], list):
        errors.append("qa_pairs不是列表")
    elif len(record["qa_pairs"]) != 2:
        errors.append(f"qa_pairs数量异常:{len(record['qa_pairs'])}")
    else:
        for i, qa in enumerate(record["qa_pairs"]):
            if not isinstance(qa, dict):
                errors.append(f"qa_pairs[{i}]不是对象")
                continue
            if not qa.get("question"):
                errors.append(f"qa_pairs[{i}].question为空")
            if not qa.get("answer"):
                errors.append(f"qa_pairs[{i}].answer为空")

    if not isinstance(record["tags"], list):
        errors.append("tags不是列表")
    elif not (1 <= len(record["tags"]) <= 3):
        errors.append(f"tags数量异常:{len(record['tags'])}")

    return errors


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    """写 JSONL 文件。"""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_quality_report(
    success_rows: List[Dict[str, Any]],
    failed_rows: List[Dict[str, Any]],
    all_error_rows: List[Dict[str, Any]],
) -> None:
    """生成 Excel 质检报告。"""
    total = len(success_rows) + len(failed_rows)

    summary_df = pd.DataFrame([
        {"metric": "total_records", "value": total},
        {"metric": "success_records", "value": len(success_rows)},
        {"metric": "failed_records", "value": len(failed_rows)},
        {"metric": "success_rate", "value": round(len(success_rows) / total, 4) if total else 0},
        {"metric": "error_count", "value": len(all_error_rows)},
        {"metric": "model", "value": MODEL_NAME},
        {"metric": "prompt_version", "value": PROMPT_VERSION},
        {"metric": "mock_mode", "value": MOCK_MODE},
    ])

    success_df = pd.DataFrame(success_rows)
    failed_df = pd.DataFrame(failed_rows)
    error_df = pd.DataFrame(all_error_rows)

    if success_rows:
        category_df = success_df.groupby("category").size().reset_index(name="count")
    else:
        category_df = pd.DataFrame(columns=["category", "count"])

    with pd.ExcelWriter(REPORT_FILE, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="summary")
        category_df.to_excel(writer, index=False, sheet_name="category_distribution")
        success_df.to_excel(writer, index=False, sheet_name="generated_samples")
        failed_df.to_excel(writer, index=False, sheet_name="failed_samples")
        error_df.to_excel(writer, index=False, sheet_name="error_details")


def main() -> None:
    df = pd.read_csv(INPUT_FILE)

    success_rows = []
    failed_rows = []
    all_error_rows = []

    for _, item in tqdm(df.iterrows(), total=len(df), desc="生成数据中"):
        row = {
            "id": clean_text(item.get("id")),
            "title": clean_text(item.get("title")),
            "category": clean_text(item.get("category")),
            "content": clean_text(item.get("content")),
        }

        if not row["id"] or not row["title"] or not row["content"]:
            failed_rows.append({
                "id": row.get("id"),
                "title": row.get("title"),
                "error_type": "input_invalid",
                "error_message": "输入字段缺失",
            })
            continue

        prompt = build_prompt(row)

        max_attempts = 2
        last_error = ""

        for attempt in range(1, max_attempts + 1):
            try:
                start_time = time.time()
                raw_text, usage = call_model(prompt, row)
                elapsed = round(time.time() - start_time, 3)

                record = extract_json(raw_text)
                errors = validate_record(record)

                if errors:
                    last_error = ";".join(errors)

                    for error in errors:
                        all_error_rows.append({
                            "id": row["id"],
                            "title": row["title"],
                            "attempt": attempt,
                            "error": error,
                        })

                    if attempt < max_attempts:
                        continue

                    failed_rows.append({
                        "id": row["id"],
                        "title": row["title"],
                        "error_type": "quality_check_failed",
                        "error_message": last_error,
                        "raw_output": raw_text,
                    })
                else:
                    record["model"] = MODEL_NAME
                    record["prompt_version"] = PROMPT_VERSION
                    record["elapsed_seconds"] = elapsed
                    record["usage"] = usage
                    success_rows.append(record)

                break

            except Exception as e:
                last_error = str(e)

                if attempt < max_attempts:
                    continue

                failed_rows.append({
                    "id": row["id"],
                    "title": row["title"],
                    "error_type": "exception",
                    "error_message": last_error,
                })

    write_jsonl(OUTPUT_FILE, success_rows)
    write_jsonl(FAILED_FILE, failed_rows)
    build_quality_report(success_rows, failed_rows, all_error_rows)

    print("任务完成")
    print(f"成功样本：{len(success_rows)}")
    print(f"失败样本：{len(failed_rows)}")
    print(f"输出文件：{OUTPUT_FILE}")
    print(f"失败文件：{FAILED_FILE}")
    print(f"质检报告：{REPORT_FILE}")


if __name__ == "__main__":
    main()