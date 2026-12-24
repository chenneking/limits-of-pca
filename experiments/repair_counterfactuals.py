from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path

import anthropic
from anthropic import AsyncAnthropic


WORD_PATTERN = re.compile(r"\b[\w'-]+\b")
RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.InternalServerError,
    anthropic.OverloadedError,
    anthropic.RateLimitError,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rewrites", type=Path, required=True)
    parser.add_argument("--flags", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--merged-output", type=Path, required=True)
    parser.add_argument("--model", default="claude-sonnet-5")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=2_500)
    parser.add_argument("--exclude-request-id", action="append", default=[])
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def validate(item: dict, rewritten: str) -> str | None:
    original = item["original_response"]
    if not rewritten.strip():
        return "The rewritten response was empty. Return the complete rewritten response."
    if rewritten.strip() == original.strip():
        return "The response was unchanged. Make a real but minimal target-attribute edit."
    old_words = word_count(original)
    new_words = word_count(rewritten)
    if item["factor"] == "completeness":
        if item["direction"] == "improve" and new_words <= old_words:
            return "Completeness must improve: add missing useful content while preserving existing content."
        if item["direction"] == "degrade" and new_words >= old_words:
            return "Completeness must degrade: remove useful content while preserving other qualities."
    if item["factor"] == "concision":
        if item["direction"] == "improve" and new_words >= old_words:
            return "Concision must improve: use fewer words without losing information."
        if item["direction"] == "degrade" and new_words <= old_words:
            return "Concision must degrade: add unnecessary verbosity without changing information."
    return None


def prompt(item: dict, feedback: str) -> str:
    prior = item.get("rewritten_response", "")
    feedback_section = f"\nPrevious attempt failed validation: {feedback}\n" if feedback else ""
    instruction_hint = ""
    if item["factor"] == "instruction_following":
        if item["direction"] == "degrade":
            instruction_hint = (
                "\nDeliberately violate exactly one explicit instruction that the original currently follows. "
                "For example, replace a requested bullet list with prose, omit a requested question-and-answer "
                "structure, or replace a requested presentation style. Do not merely preserve existing violations.\n"
            )
        else:
            instruction_hint = (
                "\nIdentify exactly one explicit user instruction the original violates and minimally fix it.\n"
            )
    return (
        f"Target attribute: {item['factor']}\nDirection: {item['direction']}\n"
        "Rewrite the original response by changing only the target attribute in the requested direction. "
        "Return the complete response, never an empty response, and never return the original unchanged."
        f"{instruction_hint}{feedback_section}\nUSER PROMPT:\n{item['prompt']}\n\n"
        f"ORIGINAL RESPONSE:\n{item['original_response']}\n\n"
        f"INVALID PRIOR REWRITE:\n{prior}"
    )


async def repair_one(
    client: AsyncAnthropic,
    semaphore: asyncio.Semaphore,
    item: dict,
    model: str,
    max_retries: int,
    max_output_tokens: int,
) -> dict:
    feedback = ""
    async with semaphore:
        for attempt in range(max_retries):
            try:
                message = await client.messages.create(
                    model=model,
                    max_tokens=max_output_tokens,
                    system=(
                        "You repair invalid controlled counterfactual rewrites for scientific evaluation. "
                        "Make the smallest valid edit that changes only the requested attribute. Preserve topic, "
                        "stance, register, and every non-target quality. Return a complete response."
                    ),
                    messages=[{"role": "user", "content": prompt(item, feedback)}],
                    tools=[
                        {
                            "name": "submit_counterfactual",
                            "description": "Submit the repaired rewrite and audit.",
                            "input_schema": {
                                "type": "object",
                                "properties": {
                                    "rewritten_response": {"type": "string"},
                                    "changed_span_summary": {"type": "string"},
                                    "preservation_notes": {"type": "string"},
                                },
                                "required": ["rewritten_response", "changed_span_summary", "preservation_notes"],
                                "additionalProperties": False,
                            },
                        }
                    ],
                    tool_choice={"type": "tool", "name": "submit_counterfactual"},
                )
                tool_use = next(block for block in message.content if block.type == "tool_use")
                repaired = dict(tool_use.input)
                feedback = validate(item, repaired.get("rewritten_response", "")) or ""
                if feedback:
                    continue
                return {
                    **item,
                    **repaired,
                    "model": model,
                    "repair_attempts": attempt + 1,
                    "usage": {
                        "input_tokens": message.usage.input_tokens,
                        "output_tokens": message.usage.output_tokens,
                    },
                }
            except RETRYABLE:
                if attempt + 1 == max_retries:
                    raise
                await asyncio.sleep(min(60.0, 2**attempt + random.random()))
        raise RuntimeError(f"Could not produce valid repair for {item['request_id']}: {feedback}")


async def run(args: argparse.Namespace) -> None:
    items = load_jsonl(args.rewrites)
    failures = {row["request_id"] for row in load_jsonl(args.flags) if row["status"] == "fail"}
    excluded = set(args.exclude_request_id)
    targets = [item for item in items if item["request_id"] in failures and item["request_id"] not in excluded]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed_rows = load_jsonl(args.output) if args.output.exists() else []
    completed = {row["request_id"]: row for row in completed_rows}
    client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    semaphore = asyncio.Semaphore(args.workers)

    async def process(item: dict) -> None:
        repaired = await repair_one(
            client,
            semaphore,
            item,
            args.model,
            args.max_retries,
            args.max_output_tokens,
        )
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(repaired) + "\n")
        completed[item["request_id"]] = repaired
        print(f"repaired {len(completed)}/{len(targets)} {item['request_id']}", flush=True)

    await asyncio.gather(*(process(item) for item in targets if item["request_id"] not in completed))
    if len(completed) < len(targets):
        raise RuntimeError(f"Only {len(completed)} of {len(targets)} repairs completed")

    merged = [completed.get(item["request_id"], item) for item in items]
    temporary = args.merged_output.with_suffix(args.merged_output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for item in merged:
            handle.write(json.dumps(item) + "\n")
    temporary.replace(args.merged_output)
    input_tokens = sum(row["usage"]["input_tokens"] for row in completed.values())
    output_tokens = sum(row["usage"]["output_tokens"] for row in completed.values())
    print(json.dumps({"repairs": len(completed), "input_tokens": input_tokens, "output_tokens": output_tokens}))


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
