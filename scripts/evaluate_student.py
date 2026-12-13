#!/usr/bin/env python3
"""
Evaluate a base MLX model or a LoRA-adapted MLX model on:
  - csqa : CommonsenseQA validation split (in-domain)
  - arc  : AI2 ARC-Challenge test split (out-of-distribution transfer)

Automatically saves:
  1. One summary row appended to results/summary.csv
  2. Full per-question predictions to results/preds_<tag>_<dataset>.jsonl

Usage:
  # "Before" exam (base 0.5B model, quick 300-question pilot):
  python scripts/evaluate_student.py \
    --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
    --tag qwen25_0.5b_base \
    --datasets csqa arc \
    --limit 300

  # "After" exam (with a trained LoRA adapter):
  python scripts/evaluate_student.py \
    --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
    --adapter-path adapters/qwen25_0.5b_verified_250_s42 \
    --tag qwen25_0.5b_verified_250 \
    --datasets csqa arc \
    --limit 300
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from generate_teacher_cot import SYSTEM_PROMPT, parse_answer_letter

NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


def normalize_label(lbl: str) -> str:
    lbl = lbl.strip().upper()
    return NUM_TO_LETTER.get(lbl, lbl)


def load_eval_items(dataset_name: str, limit: int, seed: int) -> list:
    items = []
    if dataset_name == "csqa":
        ds = load_dataset("tau/commonsense_qa", split="validation")
        if limit > 0 and limit < len(ds):
            ds = ds.shuffle(seed=seed).select(range(limit))
        for ex in ds:
            labels = [normalize_label(l) for l in ex["choices"]["label"]]
            texts = ex["choices"]["text"]
            options = "\n".join(f"({lbl}) {txt}" for lbl, txt in zip(labels, texts))
            prompt = (
                f"Question: {ex['question']}\n\n"
                f"Options:\n{options}\n\n"
                "Reason step by step and end with 'Final Answer: <LETTER>'."
            )
            items.append(
                {
                    "id": ex["id"],
                    "question": ex["question"],
                    "gold": normalize_label(ex["answerKey"]),
                    "user_prompt": prompt,
                }
            )
    elif dataset_name == "arc":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        if limit > 0 and limit < len(ds):
            ds = ds.shuffle(seed=seed).select(range(limit))
        for ex in ds:
            labels = [normalize_label(l) for l in ex["choices"]["label"]]
            texts = ex["choices"]["text"]
            options = "\n".join(f"({lbl}) {txt}" for lbl, txt in zip(labels, texts))
            prompt = (
                f"Question: {ex['question']}\n\n"
                f"Options:\n{options}\n\n"
                "Reason step by step and end with 'Final Answer: <LETTER>'."
            )
            items.append(
                {
                    "id": ex["id"],
                    "question": ex["question"],
                    "gold": normalize_label(ex["answerKey"]),
                    "user_prompt": prompt,
                }
            )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return items


def append_summary_csv(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "tag",
        "model",
        "adapter_path",
        "dataset",
        "n_eval",
        "accuracy_pct",
        "strict_format_pct",
        "parse_fail_pct",
        "avg_tokens",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Evaluate MLX base or LoRA-adapted student models.")
    parser.add_argument("--model", type=str, required=True, help="Base MLX model repo or local path.")
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--tag", type=str, required=True, help="Short run name for logging (e.g. qwen25_0.5b_base).")
    parser.add_argument("--datasets", type=str, nargs="+", default=["csqa", "arc"], choices=["csqa", "arc"])
    parser.add_argument("--limit", type=int, default=300, help="Questions per dataset (0 = full split).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    print(f"Loading model: {args.model} | adapter: {args.adapter_path or 'NONE (base)'}")
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)
    sampler = make_sampler(temp=0.0)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = results_dir / "summary.csv"

    for ds_name in args.datasets:
        items = load_eval_items(ds_name, limit=args.limit, seed=args.seed)
        preds_path = results_dir / f"preds_{args.tag}_{ds_name}.jsonl"

        n_correct = n_strict = n_parse_fail = total_tokens = 0

        with preds_path.open("w", encoding="utf-8") as fout:
            pbar = tqdm(range(0, len(items), args.chunk_size), desc=f"Eval {args.tag} [{ds_name}]")
            for start in pbar:
                chunk = items[start : start + args.chunk_size]
                encoded_prompts = []
                for ex in chunk:
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": ex["user_prompt"]},
                    ]
                    prompt_str = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    encoded_prompts.append(tokenizer.encode(prompt_str, add_special_tokens=False))

                resp = batch_generate(
                    model,
                    tokenizer,
                    prompts=encoded_prompts,
                    max_tokens=args.max_tokens,
                    sampler=sampler,
                    completion_batch_size=args.chunk_size,
                    prefill_batch_size=min(8, args.chunk_size),
                    verbose=False,
                )

                for ex, text in zip(chunk, resp.texts):
                    cleaned = text.strip()
                    pred, strict_ok = parse_answer_letter(cleaned)
                    is_correct = pred == ex["gold"]
                    tok_len = len(tokenizer.encode(cleaned, add_special_tokens=False))

                    n_correct += int(is_correct)
                    n_strict += int(strict_ok)
                    n_parse_fail += int(pred is None)
                    total_tokens += tok_len

                    fout.write(
                        json.dumps(
                            {
                                "id": ex["id"],
                                "gold": ex["gold"],
                                "pred": pred,
                                "is_correct": is_correct,
                                "strict_format_ok": strict_ok,
                                "response_tokens": tok_len,
                                "response": cleaned,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                mx.clear_cache()

        n = len(items)
        summary_row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "tag": args.tag,
            "model": args.model,
            "adapter_path": args.adapter_path or "base",
            "dataset": ds_name,
            "n_eval": n,
            "accuracy_pct": round(100.0 * n_correct / n, 2),
            "strict_format_pct": round(100.0 * n_strict / n, 2),
            "parse_fail_pct": round(100.0 * n_parse_fail / n, 2),
            "avg_tokens": round(total_tokens / n, 1),
        }
        append_summary_csv(summary_csv, summary_row)
        print(
            f"  [{ds_name.upper()}] Acc: {summary_row['accuracy_pct']:.2f}% | "
            f"Strict format: {summary_row['strict_format_pct']:.1f}% | "
            f"Parse fail: {summary_row['parse_fail_pct']:.1f}% | "
            f"Avg tokens: {summary_row['avg_tokens']:.1f} -> saved to {summary_csv}"
        )


if __name__ == "__main__":
    main()
