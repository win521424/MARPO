"""Convert JSON Lines or original AQuA splits to verl's Parquet format."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .labels import MARKERS, check_labels


def as_aqua(record):
    """Keep the option texts and their original order. Never include the rationale."""
    options = record["options"]
    if len(options) != 5:
        raise ValueError(f"Expected 5 AQuA options, got {len(options)}")
    return {
        "task": "math",
        "language": "en",
        "input": record["question"] + "\nOptions:\n" + "\n".join(options),
        "candidates": list("abcde"),
        "gold": record["correct"],
    }


def make_row(record: dict, source: str, index: int) -> dict:
    language = record.get("language", "en")
    if language not in MARKERS:
        raise ValueError("language must be en or zh")
    if not isinstance(record["candidates"], list) or not record["input"].strip():
        raise ValueError("Expected a nonempty input and a list of candidates.")
    labels, gold = check_labels(record["candidates"], record["gold"])
    marker = MARKERS[language]
    if language == "en":
        task = record.get("task", "classification")
        system = (
            f"You are a {task} reasoning assistant. Select the correct answer from the following "
            f"candidates: {', '.join(labels)}.\nAfter reasoning, output exactly:\n{marker} <candidate>\n"
            "The answer must belong to the candidate set."
        )
        instruction = "First analyze the problem step by step, and then provide the final result."
    else:
        task = record.get("task", "分类")
        system = (
            f"你是一名{task}推理助手。请从以下候选项中选出正确答案：{'、'.join(labels)}。"
            f"\n推理后，请严格按以下格式输出：\n{marker}<候选项>\n答案必须属于候选集合。"
        )
        instruction = "请先逐步分析问题，再给出最终结果。"
    return {
        "data_source": source,
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": record["input"].strip() + "\n" + instruction},
        ],
        "reward_model": {"style": "rule", "ground_truth": gold},
        "extra_info": {"index": index, "language": language, "candidates": labels},
    }


def convert(path: Path, output: Path, source: str, *, aqua=False):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                rows.append(make_row(as_aqua(item) if aqua else item, source, number - 1))
            except (KeyError, ValueError, AttributeError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not rows:
        raise ValueError(f"No examples in {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output)
    print(f"{output} — {len(rows):,} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="One split in JSONL format")
    inputs.add_argument(
        "--aqua-dir", type=Path, help="Directory containing train.json, dev.json and test.json"
    )
    parser.add_argument("--output", type=Path, required=True, help="Parquet file or AQuA output directory")
    parser.add_argument("--source", default="custom", help="Dataset name for metrics and MACL")
    args = parser.parse_args()
    if args.aqua_dir:
        for raw, split in [("train", "train"), ("dev", "validation"), ("test", "test")]:
            convert(args.aqua_dir / f"{raw}.json", args.output / f"{split}.parquet", "aqua", aqua=True)
    else:
        convert(args.input, args.output, args.source)


if __name__ == "__main__":
    main()
