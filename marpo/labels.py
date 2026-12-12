"""Prompt and answer conventions shared by preprocessing, training and evaluation."""

import re
import unicodedata

MARKERS = {"en": "Classification result:", "zh": "分类结果："}
_MARKER = re.compile(r"(?:\bclassification\s+result|分类结果)\s*[:：]", re.IGNORECASE)
_EDGES = " \t\n\r\"'“”‘’<>《》〈〉.,;:!?。、"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip(_EDGES)
    return " ".join(text.lower().split())


def check_labels(candidates: list[str], gold: str) -> tuple[list[str], str]:
    labels = [normalize(c) for c in candidates]
    if len(labels) < 2 or "" in labels or len(set(labels)) != len(labels):
        raise ValueError("Provide at least two distinct, nonempty candidates after normalization.")
    gold = normalize(gold)
    if gold not in labels:
        raise ValueError(f"Gold label {gold!r} is absent from {labels!r}.")
    return labels, gold


def parse(text: str, labels: list[str]) -> tuple[str, str | None]:
    """Keep the final marker in the scoring context and require an exact label."""
    matches = list(_MARKER.finditer(text))
    if not matches:
        return text, None
    end = matches[-1].end()
    answer = normalize(text[end:])
    return text[:end], answer if answer in labels else None


def verbalizer(label: str, language: str) -> str:
    if language not in MARKERS:
        raise ValueError(f"Unknown language {language!r}. Expected en or zh.")
    return (" " if language == "en" else "") + label
