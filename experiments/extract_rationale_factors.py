from __future__ import annotations

import argparse
import gzip
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import StrEnum
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
WRITE_LOCK = threading.Lock()


class FactorName(StrEnum):
    FACTUAL_CORRECTNESS = "factual_correctness"
    INSTRUCTION_FOLLOWING = "instruction_following"
    RELEVANCE = "relevance"
    COMPLETENESS = "completeness"
    REASONING_QUALITY = "reasoning_quality"
    CLARITY_COHERENCE = "clarity_coherence"
    CONCISION = "concision"
    DEPTH_SPECIFICITY = "depth_specificity"
    STYLE_TONE = "style_tone"
    FORMATTING = "formatting"
    SAFETY = "safety"
    CREATIVITY = "creativity"


class FactorScores(BaseModel):
    factual_correctness: int = Field(ge=-2, le=2)
    instruction_following: int = Field(ge=-2, le=2)
    relevance: int = Field(ge=-2, le=2)
    completeness: int = Field(ge=-2, le=2)
    reasoning_quality: int = Field(ge=-2, le=2)
    clarity_coherence: int = Field(ge=-2, le=2)
    concision: int = Field(ge=-2, le=2)
    depth_specificity: int = Field(ge=-2, le=2)
    style_tone: int = Field(ge=-2, le=2)
    formatting: int = Field(ge=-2, le=2)
    safety: int = Field(ge=-2, le=2)
    creativity: int = Field(ge=-2, le=2)


class RationaleFactors(BaseModel):
    scores: FactorScores
    mentioned: list[FactorName]
    conflicted: list[FactorName]
    dominant_factors: list[FactorName]
    rationales_internally_conflict: bool
    rationale_is_uninformative: bool
    evidence_summary: str = Field(max_length=240)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/preference.jsonl.gz")
    parser.add_argument("--taxonomy", type=Path, default=ROOT / "config/factor_taxonomy.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/rationale_factor_labels.jsonl")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Maximum total rows to annotate; zero means all.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def completed_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {json.loads(line)["index"] for line in handle if line.strip()}


def make_input(row: dict, taxonomy: dict) -> str:
    rationales = [item["justification"] for item in row.get("all_preferences_unprocessed", [])]
    numbered = "\n\n".join(f"Rationale {index + 1}:\n{text}" for index, text in enumerate(rationales))
    overall = (
        "Response 2" if row["preference_strength"] > 0 else "Response 1" if row["preference_strength"] < 0 else "tie"
    )
    return (
        "DIRECTION RULE: negative scores favor Response 1; positive scores favor Response 2. "
        "For example, if humans say Response 1 is correct, factual_correctness must be negative. "
        "If humans say Response 2 follows instructions, instruction_following must be positive.\n\n"
        "Extract the preference factors explicitly stated in the human rationales below.\n"
        f"The aggregate preference is {overall}, but an individual factor may favor the other response.\n\n"
        f"Taxonomy and score rules:\n{json.dumps(taxonomy, indent=2)}\n\n"
        f"{numbered}\n\n"
        "Before returning, verify every nonzero score against the direction rule and your evidence summary."
    )


def annotate(client: OpenAI, index: int, row: dict, taxonomy: dict, model: str) -> dict:
    for attempt in range(6):
        try:
            request = {
                "model": model,
                "instructions": (
                    "You are a conservative annotation extractor. Do not independently judge either response. "
                    "Use only reasons explicitly stated by the human rationales. A zero score means unmentioned "
                    "or conflicting evidence. Negative always favors Response 1 and positive always favors "
                    "Response 2. Keep the evidence summary under 30 words."
                ),
                "input": make_input(row, taxonomy),
                "text_format": RationaleFactors,
                "max_output_tokens": 700,
                "store": False,
            }
            if model.startswith("gpt-5"):
                request["reasoning"] = {"effort": "low"}
            else:
                request["temperature"] = 0
            response = client.responses.parse(
                **request,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise ValueError("No parsed output returned")
            return {
                "index": index,
                "split": row["split"],
                "model": model,
                "taxonomy_version": taxonomy["version"],
                "labels": parsed.model_dump(mode="json"),
                "usage": {
                    "input_tokens": response.usage.input_tokens if response.usage else None,
                    "output_tokens": response.usage.output_tokens if response.usage else None,
                },
            }
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 30) + random.random())
    raise AssertionError("unreachable")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.data)
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    done = completed_indices(args.output)
    candidates = [index for index in range(len(rows)) if index not in done]
    if args.limit:
        remaining = max(args.limit - len(done), 0)
        candidates = candidates[:remaining]
    if not candidates:
        print(f"nothing to do; {len(done)} rows already annotated")
        return

    client = OpenAI()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    totals = {"completed": 0, "input_tokens": 0, "output_tokens": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(annotate, client, index, rows[index], taxonomy, args.model): index
            for index in candidates
        }
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                totals["errors"] = totals.get("errors", 0) + 1
                print(json.dumps({"index": futures[future], "error": str(error)}), flush=True)
                continue
            with WRITE_LOCK, args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            totals["completed"] += 1
            totals["input_tokens"] += result["usage"]["input_tokens"] or 0
            totals["output_tokens"] += result["usage"]["output_tokens"] or 0
            if totals["completed"] % 25 == 0 or totals["completed"] == len(candidates):
                print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
