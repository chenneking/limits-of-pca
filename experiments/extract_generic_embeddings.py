from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import trange
from transformers import AutoModel, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/preference.jsonl.gz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--kind", choices=["causal", "sentence"], required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def paths(output: Path) -> tuple[Path, Path]:
    return output.with_suffix(".working.npy"), output.with_suffix(".progress.json")


def open_checkpoint(output: Path, shape: tuple[int, ...]) -> tuple[np.memmap, int, int]:
    working, progress_path = paths(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if working.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if tuple(progress["shape"]) != shape:
            raise ValueError("Checkpoint shape does not match requested extraction")
        return (
            np.lib.format.open_memmap(working, mode="r+"),
            int(progress["completed_rows"]),
            int(progress.get("possibly_truncated", 0)),
        )
    array = np.lib.format.open_memmap(working, mode="w+", dtype=np.float16, shape=shape)
    progress_path.write_text(
        json.dumps({"shape": shape, "completed_rows": 0, "possibly_truncated": 0}, indent=2),
        encoding="utf-8",
    )
    return array, 0, 0


def update_progress(output: Path, shape: tuple[int, ...], completed: int, truncated: int) -> None:
    _, progress_path = paths(output)
    progress_path.write_text(
        json.dumps(
            {"shape": shape, "completed_rows": completed, "possibly_truncated": truncated},
            indent=2,
        ),
        encoding="utf-8",
    )


def format_text(tokenizer, prompt: str, response: str) -> str:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def extract_causal(args: argparse.Namespace, rows: list[dict]) -> tuple[np.ndarray, int]:
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device)
    model.eval()
    hidden_size = int(model.config.hidden_size)
    shape = (len(rows), 2, hidden_size)
    embeddings, completed, truncated = open_checkpoint(args.output, shape)
    for start in trange(completed, len(rows), args.batch_size, desc="generic LM embeddings"):
        batch = rows[start : start + args.batch_size]
        texts = [
            format_text(tokenizer, row["prompt"], response)
            for row in batch
            for response in [row["response_1"], row["response_2"]]
        ]
        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(args.device)
        truncated += int((tokens["attention_mask"].sum(dim=1) == args.max_length).sum().item())
        with torch.inference_mode():
            output = model(**tokens, return_dict=True)
            final_index = tokens["attention_mask"].sum(dim=1) - 1
            pooled = output.last_hidden_state[
                torch.arange(len(texts), device=args.device), final_index
            ]
        size = len(batch)
        embeddings[start : start + size] = (
            pooled.reshape(size, 2, hidden_size).float().cpu().numpy()
        )
        embeddings.flush()
        update_progress(args.output, shape, start + size, truncated)
    return np.asarray(embeddings), truncated


def extract_sentence(args: argparse.Namespace, rows: list[dict]) -> tuple[np.ndarray, int]:
    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = args.max_length
    dimension = int(model.get_sentence_embedding_dimension())
    shape = (len(rows), 2, dimension)
    embeddings, completed, _ = open_checkpoint(args.output, shape)
    for start in trange(completed, len(rows), args.batch_size, desc="sentence embeddings"):
        batch = rows[start : start + args.batch_size]
        texts = [
            f"Prompt: {row['prompt']}\nResponse: {response}"
            for row in batch
            for response in [row["response_1"], row["response_2"]]
        ]
        encoded = model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        size = len(batch)
        embeddings[start : start + size] = encoded.reshape(size, 2, dimension)
        embeddings.flush()
        update_progress(args.output, shape, start + size, 0)
    return np.asarray(embeddings), 0


def main() -> None:
    args = parse_args()
    rows = load_rows(args.data)
    if args.output.exists():
        print(f"already complete: {args.output}")
        return
    if args.kind == "causal":
        embeddings, truncated = extract_causal(args, rows)
    else:
        embeddings, truncated = extract_sentence(args, rows)
    np.savez_compressed(
        args.output,
        embeddings=embeddings,
        model=np.array(args.model),
        kind=np.array(args.kind),
        max_length=np.array(args.max_length),
        possibly_truncated=np.array(truncated),
    )
    working, progress = paths(args.output)
    working.unlink()
    progress.unlink()
    print(f"saved {embeddings.shape} to {args.output}; possibly truncated: {truncated}")


if __name__ == "__main__":
    main()
