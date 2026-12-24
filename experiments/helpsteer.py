"""Load the HelpSteer preference rows, style features, and rationale labels used in the paper."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data/raw"
FACTOR_NAMES = [
    "factual_correctness",
    "instruction_following",
    "relevance",
    "completeness",
    "reasoning_quality",
    "clarity_coherence",
    "concision",
    "depth_specificity",
    "style_tone",
    "formatting",
    "safety",
    "creativity",
]


def load_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def text_stats(text: str, prompt: str) -> np.ndarray:
    words = re.findall(r"\b\w+\b", text.lower())
    prompt_words = set(re.findall(r"\b\w+\b", prompt.lower()))
    word_set = set(words)
    lines = text.splitlines()
    alpha = [c for c in text if c.isalpha()]
    return np.array(
        [
            len(text),
            len(words),
            len(word_set) / max(len(words), 1),
            len(lines),
            sum(bool(re.match(r"\s*(?:[-*]|\d+[.)])\s", line)) for line in lines),
            text.count("\n\n"),
            text.count("```"),
            text.count("#"),
            text.count("."),
            text.count(","),
            text.count("!"),
            text.count("?"),
            text.count(":"),
            text.count(";"),
            sum(c.isdigit() for c in text),
            sum(c.isupper() for c in alpha) / max(len(alpha), 1),
            len(word_set & prompt_words) / max(len(prompt_words), 1),
            int(bool(re.search(r"\b(?:cannot|can't|won't|unable|refuse)\b", text.lower()))),
            int("sorry" in text.lower()),
            int(bool(re.search(r"https?://|www\.", text.lower()))),
        ],
        dtype=float,
    )


STYLE_NAMES = [
    "chars",
    "words",
    "lexical_diversity",
    "lines",
    "list_items",
    "paragraph_breaks",
    "code_fences",
    "hashes",
    "periods",
    "commas",
    "exclamations",
    "questions",
    "colons",
    "semicolons",
    "digits",
    "uppercase_ratio",
    "prompt_overlap",
    "refusal",
    "apology",
    "urls",
]


def build_frame(path: Path = RAW / "preference.jsonl.gz") -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    preferences = load_jsonl(path)

    records = []
    style_rows = []
    for row in preferences:
        stats1 = text_stats(row["response_1"], row["prompt"])
        stats2 = text_stats(row["response_2"], row["prompt"])
        delta = stats2 - stats1
        symmetric = np.array(
            [
                abs(delta[0]),
                abs(delta[1]),
                min(stats1[1], stats2[1]) / max(max(stats1[1], stats2[1]), 1),
            ]
        )
        style_rows.append(np.concatenate([delta, symmetric]))
        records.append(
            {
                "split": row["split"],
                "prompt": row["prompt"],
                "response_1": row["response_1"],
                "response_2": row["response_2"],
                "strength": int(row["preference_strength"]),
            }
        )
    names = [f"delta_{name}" for name in STYLE_NAMES] + ["abs_char_delta", "abs_word_delta", "word_ratio"]
    return pd.DataFrame(records), np.vstack(style_rows), names


def load_labels(path: Path, row_count: int) -> tuple[np.ndarray, np.ndarray]:
    targets = np.full((row_count, len(FACTOR_NAMES)), np.nan)
    available = np.zeros(row_count, dtype=bool)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            index = item["index"]
            targets[index] = [item["labels"]["scores"][name] for name in FACTOR_NAMES]
            available[index] = True
    return targets, available
