from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import trange
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/preference.jsonl.gz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rm_embeddings.npz"))
    parser.add_argument("--model", default="weqweasdas/RM-Gemma-2B")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input-format", choices=["chat", "pair"], default="chat")
    parser.add_argument("--strip-bos", action="store_true")
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main() -> None:
    args = parse_args()
    rows = load_rows(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if "llama" in args.model.lower() and "[PAD]" in tokenizer.get_vocab():
        tokenizer.pad_token = "[PAD]"
    elif tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(args.device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    hidden_size = int(model.config.hidden_size)
    embeddings = np.empty((len(rows), 2, hidden_size), dtype=np.float16)
    scores = np.empty((len(rows), 2), dtype=np.float32)
    possibly_truncated = 0

    for start in trange(0, len(rows), args.batch_size, desc="RM embeddings"):
        batch = rows[start : start + args.batch_size]
        prompts = []
        responses = []
        texts = []
        for row in batch:
            for response in [row["response_1"], row["response_2"]]:
                if args.input_format == "chat":
                    messages = [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": response},
                    ]
                    formatted = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False
                    )
                    if args.strip_bos and tokenizer.bos_token:
                        formatted = formatted.replace(tokenizer.bos_token, "", 1)
                    texts.append(formatted)
                else:
                    prompts.append(row["prompt"])
                    responses.append(response)
        tokenize_args = {
            "padding": True,
            "truncation": True,
            "max_length": args.max_length,
            "return_tensors": "pt",
        }
        if args.input_format == "chat":
            tokens = tokenizer(texts, **tokenize_args).to(args.device)
        else:
            tokens = tokenizer(prompts, responses, **tokenize_args).to(args.device)
        possibly_truncated += int((tokens["attention_mask"].sum(dim=1) == args.max_length).sum().item())
        with torch.inference_mode():
            output = model(**tokens, output_hidden_states=True, return_dict=True)
            last_hidden = output.hidden_states[-1]
            if args.input_format == "pair" and hasattr(model, "pooler"):
                pooled = model.pooler(last_hidden)
            else:
                final_index = tokens["attention_mask"].sum(dim=1) - 1
                pooled = last_hidden[torch.arange(len(texts), device=args.device), final_index]
        size = len(batch)
        embeddings[start : start + size] = pooled.reshape(size, 2, hidden_size).float().cpu().numpy()
        scores[start : start + size] = output.logits.reshape(size, 2).float().cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        embeddings=embeddings,
        scores=scores,
        model=np.array(args.model),
        max_length=np.array(args.max_length),
        possibly_truncated=np.array(possibly_truncated),
    )
    print(f"saved {embeddings.shape} to {args.output}; possibly truncated: {possibly_truncated}/{len(rows) * 2}")


if __name__ == "__main__":
    main()
