import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from marpo.prepare import as_aqua, convert, make_row


def test_launcher_parity(recipes):
    full, ablation = [OmegaConf.to_container(c) for c in recipes]
    assert full["data"]["sampler"].pop("class_path") == "pkg://marpo.curriculum"
    assert ablation["data"]["sampler"].pop("class_path") is None
    for key in ("experiment_name", "default_local_dir"):
        assert full["trainer"].pop(key) != ablation["trainer"].pop(key)
    assert full == ablation


def test_data_roundtrip(tmp_path):
    path = tmp_path / "examples.parquet"
    convert(Path(__file__).resolve().parents[1] / "examples/sample.jsonl", path, "example")
    rows = pq.read_table(path).to_pylist()
    assert [r["extra_info"]["index"] for r in rows] == list(range(4))
    assert rows[0]["reward_model"]["ground_truth"] == "smart home"
    assert "分类结果：" in rows[2]["prompt"][0]["content"]
    assert rows[1]["extra_info"]["candidates"] == ["a", "b", "c"]


def test_aqua_does_not_leak_answers():
    question = {
        "question": "Pick one.",
        "options": ["A)2", "B)1", "C)5", "D)3", "E)4"],
        "correct": "B",
        "rationale": "This text must remain private.",
    }
    row = make_row(as_aqua(question), "aqua", 0)
    assert row["reward_model"]["ground_truth"] == "b"
    assert question["rationale"] not in str(row)
    assert "\n".join(question["options"]) in row["prompt"][1]["content"]
    question["correct"] = "A"
    assert make_row(as_aqua(question), "aqua", 0)["prompt"] == row["prompt"]


def test_bad_row_reports_location(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"input": "x", "candidates": ["a", "b"], "gold": "c"}))
    with pytest.raises(ValueError, match="rows.jsonl:1"):
        convert(path, tmp_path / "broken.parquet", "example")
