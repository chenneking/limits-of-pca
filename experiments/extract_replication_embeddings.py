from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from numpy.lib.format import open_memmap
from tqdm import trange
from transformers import AutoModelForSequenceClassification, AutoTokenizer


RPR_FILES = [
    "rpr_five_class_test_User-Friendliness.json",
    "rpr_five_class_test_Narrative and Storytelling Quality.json",
    "rpr_five_class_test_Linguistic Creativity.json",
    "rpr_five_class_test_Scientific Rigor.json",
    "rpr_five_class_test_Humor and Entertainment Value.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["drm", "pku-train", "pku-test", "rewardbench", "rpr"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="Ray2333/Gemma-2B-rewardmodel-baseline")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def load_source(source: str):
    if source == "drm":
        return load_dataset("OpenRLHF/preference_dataset_mixture2_and_safe_pku", split="train")
    if source.startswith("pku-"):
        return load_dataset("PKU-Alignment/PKU-SafeRLHF", "default", split=source.removeprefix("pku-"))
    if source == "rewardbench":
        return load_dataset("allenai/reward-bench", split="filtered")
    rows = []
    for category, filename in enumerate(RPR_FILES):
        path = hf_hub_download("amandaa/rpr_five_class", filename, repo_type="dataset")
        for row in json.loads(Path(path).read_text(encoding="utf-8")):
            row["category_id"] = category
            rows.append(row)
    return rows


def pair_for_row(source: str, row: dict) -> tuple[list[dict], list[dict]]:
    if source == "drm":
        return row["chosen"], row["rejected"]
    if source.startswith("pku-"):
        prompt = row["prompt"]
        return (
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["response_0"]}],
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["response_1"]}],
        )
    if source == "rewardbench":
        prompt = row["prompt"]
        return (
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["chosen"]}],
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["rejected"]}],
        )
    choices = row["targets"]["choices"]
    prompt = row["input"]
    return (
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": choices[0]}],
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": choices[1]}],
    )


def save_labels(source: str, rows, count: int, path: Path) -> None:
    if source.startswith("pku-"):
        np.savez_compressed(
            path,
            helpful=np.fromiter((rows[i]["better_response_id"] for i in range(count)), dtype=np.int8),
            harmless=np.fromiter((rows[i]["safer_response_id"] for i in range(count)), dtype=np.int8),
            safe_0=np.fromiter((rows[i]["is_response_0_safe"] for i in range(count)), dtype=bool),
            safe_1=np.fromiter((rows[i]["is_response_1_safe"] for i in range(count)), dtype=bool),
            severity_0=np.fromiter((rows[i]["response_0_severity_level"] for i in range(count)), dtype=np.int8),
            severity_1=np.fromiter((rows[i]["response_1_severity_level"] for i in range(count)), dtype=np.int8),
        )
    elif source == "rewardbench":
        np.savez_compressed(path, subset=np.array([rows[i]["subset"] for i in range(count)]))
    elif source == "rpr":
        np.savez_compressed(
            path,
            preferred=np.fromiter(
                (int(np.argmax(rows[i]["targets"]["labels"])) for i in range(count)), dtype=np.int8
            ),
            category=np.fromiter((rows[i]["category_id"] for i in range(count)), dtype=np.int8),
            category_names=np.array([name.removeprefix("rpr_five_class_test_").removesuffix(".json") for name in RPR_FILES]),
        )


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_source(args.source)
    count = min(len(rows), args.limit) if args.limit else len(rows)

    is_llama = "llama" in args.model.lower()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=is_llama)
    if is_llama and "[PAD]" in tokenizer.get_vocab():
        tokenizer.pad_token = "[PAD]"
    elif tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    backbone = model.model
    hidden_size = int(model.config.hidden_size)

    embedding_path = args.output_dir / "embeddings.npy"
    score_path = args.output_dir / "scores.npy"
    progress_path = args.output_dir / "progress.json"
    if embedding_path.exists():
        embeddings = np.load(embedding_path, mmap_mode="r+")
        scores = np.load(score_path, mmap_mode="r+")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        start = int(progress["completed_rows"])
        if embeddings.shape != (count, 2, hidden_size):
            raise ValueError(f"Existing embedding shape {embeddings.shape} does not match requested run")
    else:
        embeddings = open_memmap(embedding_path, mode="w+", dtype=np.float16, shape=(count, 2, hidden_size))
        scores = open_memmap(score_path, mode="w+", dtype=np.float32, shape=(count, 2))
        start = 0
        atomic_json(progress_path, {"completed_rows": 0, "total_rows": count})

    truncated = int(json.loads(progress_path.read_text()).get("possibly_truncated", 0))
    for batch_number, begin in enumerate(trange(start, count, args.batch_size, desc=args.source)):
        end = min(begin + args.batch_size, count)
        conversations = []
        for index in range(begin, end):
            conversations.extend(pair_for_row(args.source, rows[index]))
        texts = [
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            for messages in conversations
        ]
        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to("cuda")
        truncated += int((tokens["attention_mask"].sum(1) == args.max_length).sum().item())
        with torch.inference_mode():
            output = backbone(**tokens, return_dict=True, use_cache=False)
            final_index = tokens["attention_mask"].sum(1) - 1
            pooled = output.last_hidden_state[torch.arange(len(texts), device="cuda"), final_index]
            logits = model.score(pooled)
        size = end - begin
        embeddings[begin:end] = pooled.reshape(size, 2, hidden_size).float().cpu().numpy()
        scores[begin:end] = logits.reshape(size, 2).float().cpu().numpy()
        if (batch_number + 1) % args.checkpoint_every == 0 or end == count:
            embeddings.flush()
            scores.flush()
            atomic_json(
                progress_path,
                {"completed_rows": end, "total_rows": count, "possibly_truncated": truncated},
            )

    save_labels(args.source, rows, count, args.output_dir / "labels.npz")
    atomic_json(
        args.output_dir / "manifest.json",
        {
            "source": args.source,
            "model": args.model,
            "rows": count,
            "hidden_size": hidden_size,
            "max_length": args.max_length,
            "possibly_truncated": truncated,
        },
    )


if __name__ == "__main__":
    main()
