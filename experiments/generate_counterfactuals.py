from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import random
import re
from pathlib import Path

import anthropic
from anthropic import AsyncAnthropic

FACTORS = [
    "factual_correctness",
    "completeness",
    "concision",
    "instruction_following",
    "formatting",
]
FACTOR_RULES = {
    "factual_correctness": {
        "improve": "Correct exactly one material factual or logical error already present. Do not add unrelated information.",
        "degrade": "Introduce exactly one subtle but material factual or logical error by changing one existing claim.",
    },
    "completeness": {
        "improve": "Add exactly one missing point or step that is necessary to answer the prompt. Keep the addition minimal.",
        "degrade": "Remove exactly one necessary point or step, leaving the rest unchanged.",
    },
    "concision": {
        "improve": "Remove redundancy while preserving every claim and useful detail. Aim for 20–35% fewer words.",
        "degrade": "Add redundant phrasing without adding or changing claims. Aim for 20–35% more words.",
    },
    "instruction_following": {
        "improve": "Fix exactly one clear failure to follow an explicit instruction in the prompt.",
        "degrade": "Create exactly one clear violation of an explicit instruction while preserving the substantive answer.",
    },
    "formatting": {
        "improve": "Improve organization or readability using formatting only. Preserve the substantive wording and meaning.",
        "degrade": "Make organization less readable by flattening or degrading formatting only. Preserve wording and meaning.",
    },
}

SELECTION_ORDER = ["formatting", "concision", "factual_correctness", "instruction_following", "completeness"]
RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.InternalServerError,
    anthropic.OverloadedError,
    anthropic.RateLimitError,
)
FACT_HINT_PATTERN = re.compile(
    r"\b(?:fact|error|incorrect|inaccur|wrong|false|hallucin|mislead|mistake|claim)\w*\b", re.IGNORECASE
)


def load_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_labels(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8") as handle:
        return {item["index"]: item["labels"] for line in handle if (item := json.loads(line))}


def word_count(text: str) -> int:
    return len(text.split())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/preference.jsonl.gz"))
    parser.add_argument("--labels", type=Path, default=Path("artifacts/rationale_factor_labels.jsonl"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/counterfactuals/rewrites.jsonl")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("artifacts/counterfactuals/manifest.json")
    )
    parser.add_argument("--model", default="claude-sonnet-5")
    parser.add_argument("--per-factor-direction", type=int, default=200)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--max-output-tokens", type=int, default=2_500)
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--input-cost-per-million", type=float, default=5.0)
    parser.add_argument("--output-cost-per-million", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=8)
    return parser.parse_args()


def factual_hint(row: dict) -> str:
    hints = []
    for annotation in row.get("all_preferences_unprocessed", []):
        text = annotation.get("justification", "")
        sentences = re.split(r"(?<=[.!?])\s+", text)
        hints.extend(sentence.strip() for sentence in sentences if FACT_HINT_PATTERN.search(sentence))
    return " ".join(hints)[:1_200]


def candidate_examples(rows: list[dict], labels: dict[int, dict], factor: str) -> list[tuple[int, int]]:
    candidates = []
    for index, row in enumerate(rows):
        label = labels.get(index)
        if not label:
            continue
        score = label["scores"][factor]
        minimum_strength = 2 if factor == "factual_correctness" else 1
        if abs(score) < minimum_strength or factor not in label["dominant_factors"]:
            continue
        if not all(80 <= word_count(row[f"response_{response}"]) <= 450 for response in [1, 2]):
            continue
        if factor == "factual_correctness" and not factual_hint(row):
            continue
        candidates.append((index, score))
    return candidates


def build_manifest(rows: list[dict], labels: dict[int, dict], per_direction: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    selected = []
    used_rows = set()
    for factor in SELECTION_ORDER:
        candidates = candidate_examples(rows, labels, factor)
        rng.shuffle(candidates)
        for direction in ["improve", "degrade"]:
            direction_rows = []
            for index, score in candidates:
                if index in used_rows:
                    continue
                row = rows[index]
                better_response = 2 if score > 0 else 1
                original_response = 3 - better_response if direction == "improve" else better_response
                example = {
                    "request_id": f"{factor}:{direction}:{index}:{original_response}",
                    "index": index,
                    "factor": factor,
                    "direction": direction,
                    "prompt": row["prompt"],
                    "original_response_number": original_response,
                    "original_response": row[f"response_{original_response}"],
                    "source_factor_score": score,
                }
                if factor == "factual_correctness" and direction == "improve":
                    example["annotator_factual_hint"] = factual_hint(row)
                direction_rows.append(example)
                used_rows.add(index)
                if len(direction_rows) == per_direction:
                    break
            if len(direction_rows) != per_direction:
                raise RuntimeError(
                    f"Only {len(direction_rows)} unique candidates for {factor} {direction}; expected {per_direction}"
                )
            selected.extend(direction_rows)
    order = {factor: position for position, factor in enumerate(FACTORS)}
    return sorted(selected, key=lambda item: (order[item["factor"]], item["direction"], item["index"]))


def user_content(example: dict) -> str:
    hint = ""
    if example.get("annotator_factual_hint"):
        hint = (
            "\nAnnotator factual-error hint (use only to locate one atomic claim; ignore comments about other qualities):\n"
            f"{example['annotator_factual_hint']}\n"
        )
    return (
        f"Target attribute: {example['factor']}\n"
        f"Direction: {example['direction']}\n"
        f"Attribute-specific rule: {FACTOR_RULES[example['factor']][example['direction']]}\n"
        f"{hint}\nUSER PROMPT:\n{example['prompt']}\n\n"
        f"ORIGINAL RESPONSE:\n{example['original_response']}"
    )


async def request_rewrite(
    client: AsyncAnthropic,
    semaphore: asyncio.Semaphore,
    model: str,
    example: dict,
    max_retries: int,
    max_output_tokens: int,
) -> dict:
    async with semaphore:
        for attempt in range(max_retries):
            try:
                message = await client.messages.create(
                    model=model,
                    max_tokens=max_output_tokens,
                    system=(
                        "You create controlled counterfactual response pairs for scientific evaluation. "
                        "Make the smallest possible edit that changes only the requested attribute. "
                        "Preserve topic, stance, register, and every non-target quality. "
                        "For factual correctness, modify exactly one atomic proposition and nothing else. "
                        "Never explain inside the rewritten response."
                    ),
                    messages=[{"role": "user", "content": user_content(example)}],
                    tools=[
                        {
                            "name": "submit_counterfactual",
                            "description": "Submit the minimally rewritten response and concise edit audit.",
                            "input_schema": {
                                "type": "object",
                                "properties": {
                                    "rewritten_response": {"type": "string"},
                                    "changed_span_summary": {"type": "string"},
                                    "preservation_notes": {"type": "string"},
                                },
                                "required": [
                                    "rewritten_response",
                                    "changed_span_summary",
                                    "preservation_notes",
                                ],
                                "additionalProperties": False,
                            },
                        }
                    ],
                    tool_choice={"type": "tool", "name": "submit_counterfactual"},
                )
                tool_use = next(block for block in message.content if block.type == "tool_use")
                return {
                    **example,
                    **dict(tool_use.input),
                    "model": model,
                    "usage": {
                        "input_tokens": message.usage.input_tokens,
                        "output_tokens": message.usage.output_tokens,
                    },
                }
            except RETRYABLE:
                if attempt + 1 == max_retries:
                    raise
                await asyncio.sleep(min(60.0, 2**attempt + random.random()))
        raise RuntimeError("unreachable")


async def run(args: argparse.Namespace) -> None:
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["examples"]
    else:
        rows = load_rows(args.data)
        labels = load_labels(args.labels)
        manifest = build_manifest(rows, labels, args.per_factor_direction, args.seed)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "seed": args.seed,
                    "per_factor_direction": args.per_factor_direction,
                    "examples": manifest,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    completed_rows = []
    if args.output.exists():
        with args.output.open(encoding="utf-8") as handle:
            completed_rows = [json.loads(line) for line in handle if line.strip()]
    completed = {row["request_id"] for row in completed_rows}
    pending = [example for example in manifest if example["request_id"] not in completed]
    print(f"manifest={len(manifest)} completed={len(completed)} pending={len(pending)} workers={args.workers}")
    if not pending:
        return
    client = AsyncAnthropic(max_retries=0, timeout=180.0)
    semaphore = asyncio.Semaphore(args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    input_tokens = sum(row["usage"]["input_tokens"] for row in completed_rows)
    output_tokens = sum(row["usage"]["output_tokens"] for row in completed_rows)
    finished = len(completed)

    def cost() -> float:
        return (
            input_tokens * args.input_cost_per_million
            + output_tokens * args.output_cost_per_million
        ) / 1_000_000

    def conservative_batch_cost(examples: list[dict]) -> float:
        input_token_upper_bound = sum(len(user_content(example).encode("utf-8")) + 5_000 for example in examples)
        return (
            input_token_upper_bound * args.input_cost_per_million
            + len(examples) * args.max_output_tokens * args.output_cost_per_million
        ) / 1_000_000

    with args.output.open("a", encoding="utf-8") as handle:
        for start in range(0, len(pending), args.workers):
            batch = pending[start : start + args.workers]
            if args.max_cost_usd is not None and cost() + conservative_batch_cost(batch) > args.max_cost_usd:
                print(
                    f"cost_cap_reached completed={finished}/{len(manifest)} cost_usd={cost():.4f} "
                    f"cap_usd={args.max_cost_usd:.2f}",
                    flush=True,
                )
                break
            tasks = [
                request_rewrite(
                    client,
                    semaphore,
                    args.model,
                    example,
                    args.max_retries,
                    args.max_output_tokens,
                )
                for example in batch
            ]
            for result in await asyncio.gather(*tasks):
                handle.write(json.dumps(result) + "\n")
                input_tokens += result["usage"]["input_tokens"]
                output_tokens += result["usage"]["output_tokens"]
                finished += 1
            handle.flush()
            if finished % 20 == 0 or finished == len(manifest):
                print(
                    f"completed={finished}/{len(manifest)} input_tokens={input_tokens} "
                    f"output_tokens={output_tokens} cost_usd={cost():.4f}",
                    flush=True,
                )
    await client.close()


def main() -> None:
    args = parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is required")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
