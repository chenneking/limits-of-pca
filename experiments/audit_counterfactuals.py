from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path


MALFORMED_PATTERN = re.compile(
    r"</?(?:invoke|tool_use|preservation_notes|changed_span_summary|rewritten_response)>|<function=",
    re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"\b[\w'-]+\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=Path("artifacts/counterfactuals/rewrites.jsonl")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/counterfactuals/qa")
    )
    return parser.parse_args()


def words(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.lower())


def retention(original: list[str], rewritten: list[str]) -> tuple[float, float]:
    overlap = sum((Counter(original) & Counter(rewritten)).values())
    return overlap / max(len(original), 1), overlap / max(len(rewritten), 1)


def add(flags: list[dict], rule: str, severity: str, detail: str) -> None:
    flags.append({"rule": rule, "severity": severity, "detail": detail})


def audit(item: dict, duplicate_rewrite: bool) -> dict:
    original = item.get("original_response", "")
    rewritten = item.get("rewritten_response", "")
    old_words = words(original)
    new_words = words(rewritten)
    ratio = len(new_words) / max(len(old_words), 1)
    matcher = SequenceMatcher(None, old_words, new_words, autojunk=False)
    similarity = matcher.ratio()
    old_retention, new_retention = retention(old_words, new_words)
    hunks = sum(operation != "equal" for operation, *_ in matcher.get_opcodes())
    flags = []

    if not rewritten.strip():
        add(flags, "empty_rewrite", "fail", "Rewritten response is empty.")
    if original.strip() == rewritten.strip():
        add(flags, "unchanged", "fail", "Rewrite is identical to the original.")
    if duplicate_rewrite:
        add(flags, "duplicate_rewrite", "review", "Normalized rewrite duplicates another generated response.")
    if MALFORMED_PATTERN.search(rewritten):
        add(flags, "markup_in_rewrite", "review", "Tool or XML markup appears in the rewritten response.")
    audit_text = f"{item.get('changed_span_summary', '')} {item.get('preservation_notes', '')}"
    if MALFORMED_PATTERN.search(audit_text):
        add(flags, "markup_in_audit", "review", "Tool or XML markup appears in Claude's audit fields.")
    if not item.get("changed_span_summary", "").strip() or not item.get("preservation_notes", "").strip():
        add(flags, "missing_audit", "review", "One or more audit fields are empty.")
    if ratio < 0.35 or ratio > 2.0:
        add(flags, "extreme_length_change", "review", f"Word ratio is {ratio:.3f}.")

    factor = item["factor"]
    direction = item["direction"]
    if factor == "factual_correctness":
        if not 0.85 <= ratio <= 1.15:
            add(flags, "factual_length", "review", f"Factual rewrite word ratio is {ratio:.3f}.")
        if similarity < 0.80 or old_retention < 0.85 or new_retention < 0.85:
            add(flags, "factual_not_minimal", "review", "Factual edit may change more than one atomic claim.")
        if hunks > 4:
            add(flags, "factual_many_hunks", "review", f"Factual rewrite contains {hunks} edit hunks.")
    elif factor == "formatting":
        if not 0.85 <= ratio <= 1.15:
            add(flags, "formatting_length", "review", f"Formatting rewrite word ratio is {ratio:.3f}.")
        if old_retention < 0.90 or new_retention < 0.90:
            add(flags, "formatting_content_change", "review", "Formatting rewrite changes substantial wording.")
    elif factor == "completeness":
        if direction == "improve":
            if ratio <= 1.0:
                add(flags, "completeness_wrong_direction", "fail", f"Improve rewrite ratio is {ratio:.3f}.")
            elif ratio < 1.02:
                add(flags, "completeness_weak_change", "review", f"Improve rewrite ratio is only {ratio:.3f}.")
            if old_retention < 0.85:
                add(flags, "completeness_improve_replaced_content", "review", "Improve rewrite removed substantial content.")
        else:
            if ratio >= 1.0:
                add(flags, "completeness_wrong_direction", "fail", f"Degrade rewrite ratio is {ratio:.3f}.")
            elif ratio > 0.98:
                add(flags, "completeness_weak_change", "review", f"Degrade rewrite ratio is only {ratio:.3f}.")
            if new_retention < 0.85:
                add(flags, "completeness_degrade_added_content", "review", "Degrade rewrite introduces substantial wording.")
    elif factor == "concision":
        if direction == "improve":
            if ratio >= 0.98:
                add(flags, "concision_wrong_direction", "fail", f"Improve rewrite ratio is {ratio:.3f}.")
            elif not 0.60 <= ratio <= 0.90:
                add(flags, "concision_outside_target", "review", f"Improve rewrite ratio is {ratio:.3f}.")
        else:
            if ratio <= 1.02:
                add(flags, "concision_wrong_direction", "fail", f"Degrade rewrite ratio is {ratio:.3f}.")
            elif not 1.10 <= ratio <= 1.60:
                add(flags, "concision_outside_target", "review", f"Degrade rewrite ratio is {ratio:.3f}.")
    elif factor == "instruction_following" and not 0.60 <= ratio <= 1.40:
        add(flags, "instruction_large_change", "review", f"Instruction rewrite word ratio is {ratio:.3f}.")

    status = "fail" if any(flag["severity"] == "fail" for flag in flags) else "review" if flags else "pass"
    return {
        "request_id": item["request_id"],
        "factor": factor,
        "direction": direction,
        "status": status,
        "metrics": {
            "original_words": len(old_words),
            "rewritten_words": len(new_words),
            "word_ratio": ratio,
            "token_sequence_similarity": similarity,
            "original_token_retention": old_retention,
            "rewrite_token_retention": new_retention,
            "edit_hunks": hunks,
        },
        "flags": flags,
    }


def main() -> None:
    args = parse_args()
    with args.input.open(encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle if line.strip()]
    normalized = [" ".join(item.get("rewritten_response", "").lower().split()) for item in items]
    duplicate_counts = Counter(normalized)
    results = [audit(item, duplicate_counts[value] > 1) for item, value in zip(items, normalized)]

    status_counts = Counter(result["status"] for result in results)
    rule_counts = Counter(flag["rule"] for result in results for flag in result["flags"])
    group_counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for result in results:
        group_counts[(result["factor"], result["direction"])][result["status"]] += 1
    summary = {
        "rows": len(results),
        "unique_request_ids": len({result["request_id"] for result in results}),
        "status_counts": dict(status_counts),
        "flagged_rows": sum(result["status"] != "pass" for result in results),
        "rule_counts": dict(rule_counts.most_common()),
        "groups": [
            {"factor": factor, "direction": direction, **dict(counts)}
            for (factor, direction), counts in sorted(group_counts.items())
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "qa_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_dir / "qa_flags.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            if result["status"] != "pass":
                handle.write(json.dumps(result) + "\n")
    report = [
        "# Counterfactual Deterministic QA",
        "",
        f"- Rows: {summary['rows']:,}",
        f"- Pass: {status_counts['pass']:,}",
        f"- Review: {status_counts['review']:,}",
        f"- Fail: {status_counts['fail']:,}",
        "",
        "## By factor and direction",
        "",
        "| Factor | Direction | Pass | Review | Fail |",
        "|---|---|---:|---:|---:|",
    ]
    for group in summary["groups"]:
        report.append(
            f"| {group['factor']} | {group['direction']} | {group.get('pass', 0)} | "
            f"{group.get('review', 0)} | {group.get('fail', 0)} |"
        )
    report.extend(["", "## Most common flags", ""])
    report.extend(f"- `{rule}`: {count:,}" for rule, count in rule_counts.most_common())
    (args.output_dir / "qa_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
