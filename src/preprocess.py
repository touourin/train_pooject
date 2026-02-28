import argparse
import csv
import json
import os
import re
from collections import Counter
from typing import Dict, List, Tuple


WHITESPACE_RE = re.compile(r"\s+")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def parse_args():
    parser = argparse.ArgumentParser(description="清洗文本分类 CSV 数据")
    parser.add_argument("--input_path", type=str, required=True, help="原始 CSV 路径")
    parser.add_argument("--output_path", type=str, required=True, help="清洗后 CSV 输出路径")
    parser.add_argument("--text_col", type=str, default="text", help="文本列名")
    parser.add_argument("--label_col", type=str, default="label", help="标签列名")
    parser.add_argument("--keep_duplicates", action="store_true", help="保留重复样本")
    parser.add_argument("--min_text_len", type=int, default=2, help="最小文本长度")
    parser.add_argument("--max_text_len", type=int, default=256, help="最大文本长度，<=0 表示不限制")
    parser.add_argument("--report_path", type=str, default="", help="可选：输出清洗报告 JSON")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = text.replace("\ufeff", " ").replace("\u3000", " ")
    text = CONTROL_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def read_rows(input_path: str, text_col: str, label_col: str) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        print(f"fieldnames: {fieldnames}")
        if text_col not in fieldnames or label_col not in fieldnames:
            raise ValueError(
                f"{input_path} 必须包含列: {text_col},{label_col}；当前列为: {fieldnames}"
            )
        for row in reader:
            rows.append((row.get(text_col, ""), row.get(label_col, "")))
    return rows


def clean_rows(
    rows: List[Tuple[str, str]],
    keep_duplicates: bool,
    min_text_len: int,
    max_text_len: int,
):
    cleaned: List[Tuple[str, str]] = []
    label_counter = Counter()

    stats: Dict[str, int] = {
        "total_rows": 0,
        "kept_rows": 0,
        "dropped_empty": 0,
        "dropped_length": 0,
        "dropped_duplicate": 0,
    }

    seen = set()

    for raw_text, raw_label in rows:
        stats["total_rows"] += 1

        text = normalize_text(raw_text)
        label = normalize_text(raw_label)

        if not text or not label:
            stats["dropped_empty"] += 1
            continue

        text_len = len(text)
        if text_len < min_text_len:
            stats["dropped_length"] += 1
            continue
        if max_text_len > 0 and text_len > max_text_len:
            stats["dropped_length"] += 1
            continue

        key = (text, label)
        if not keep_duplicates and key in seen:
            stats["dropped_duplicate"] += 1
            continue

        seen.add(key)
        cleaned.append((text, label))
        label_counter[label] += 1

    stats["kept_rows"] = len(cleaned)
    return cleaned, stats, label_counter


def write_rows(output_path: str, rows: List[Tuple[str, str]]):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        for text, label in rows:
            writer.writerow([text, label])


def main():
    args = parse_args()

    rows = read_rows(args.input_path, args.text_col, args.label_col)
    cleaned, stats, label_counter = clean_rows(
        rows=rows,
        keep_duplicates=args.keep_duplicates,
        min_text_len=args.min_text_len,
        max_text_len=args.max_text_len,
    )

    if not cleaned:
        raise ValueError("清洗后无有效样本，请检查输入数据和过滤参数")

    write_rows(args.output_path, cleaned)

    report = {
        "input_path": args.input_path,
        "output_path": args.output_path,
        "stats": stats,
        "label_distribution": dict(label_counter),
    }

    print("Clean finished:")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.report_path:
        os.makedirs(os.path.dirname(args.report_path) or ".", exist_ok=True)
        with open(args.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Report saved to: {args.report_path}")


if __name__ == "__main__":
    main()
