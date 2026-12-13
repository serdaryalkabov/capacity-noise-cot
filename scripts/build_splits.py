#!/usr/bin/env python3
"""
Build MLX-LM chat JSONL splits (train.jsonl + valid.jsonl) from the teacher CoT pool
across the 3 data regimes:
  1. unfiltered       - random sample from all teacher outputs (includes noisy/wrong traces)
  2. verified         - random sample from answer-verified + strict-format teacher traces
  3. verified_concise - shortest N answer-verified + strict-format teacher traces

Usage:
  # Pilot splits (after generating 600 teacher rows):
  python scripts/build_splits.py --budgets 250

  # Full scaling grid (after generating 5,000+ teacher rows):
  python scripts/build_splits.py --budgets 250 1000 2500 5000
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

from generate_teacher_cot import SYSTEM_PROMPT, format_csqa_user_prompt


def to_mlx_chat_row(user_prompt: str, assistant_text: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text},
        ]
    }


def write_jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build MLX-ready filtered distillation splits.")
    parser.add_argument("--teacher-file", type=str, default="data/raw/csqa_teacher_qwen7b.jsonl")
    parser.add_argument("--out-dir", type=str, default="data/splits")
    parser.add_argument("--budgets", type=int, nargs="+", default=[250])
    parser.add_argument("--valid-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    teacher_path = Path(args.teacher_file)
    if not teacher_path.exists():
        raise FileNotFoundError(
            f"Teacher file not found: {teacher_path}. Run generate_teacher_cot.py first."
        )

    rows = []
    with teacher_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    verified_rows = [r for r in rows if r.get("is_correct") and r.get("format_ok")]
    print(
        f"Loaded {len(rows)} teacher rows | "
        f"Verified + strict format: {len(verified_rows)} "
        f"({100.0 * len(verified_rows) / max(len(rows), 1):.1f}%)"
    )

    # Fixed validation JSONL from CommonsenseQA validation split (for MLX val loss tracking)
    val_ds = load_dataset("tau/commonsense_qa", split="validation").shuffle(seed=args.seed)
    val_ds = val_ds.select(range(min(args.valid_size, len(val_ds))))
    valid_chat_rows = [
        to_mlx_chat_row(
            format_csqa_user_prompt(ex),
            f"Final Answer: {ex['answerKey'].strip().upper()}",
        )
        for ex in val_ds
    ]

    out_base = Path(args.out_dir)

    for n in args.budgets:
        rng = random.Random(args.seed)

        # 1. Unfiltered
        if len(rows) >= n:
            sample = rng.sample(rows, n)
            split_dir = out_base / f"unfiltered_{n}"
            write_jsonl(
                split_dir / "train.jsonl",
                [to_mlx_chat_row(r["user_prompt"], r["teacher_response"]) for r in sample],
            )
            write_jsonl(split_dir / "valid.jsonl", valid_chat_rows)
            acc = 100.0 * sum(int(r["is_correct"]) for r in sample) / n
            avg_tok = sum(r["response_tokens"] for r in sample) / n
            print(f"  [OK] {split_dir} (teacher acc={acc:.1f}%, avg_tok={avg_tok:.1f})")
        else:
            print(f"  [SKIP] unfiltered_{n}: need {n} rows, have {len(rows)}")

        # 2. Answer-verified (random sample)
        if len(verified_rows) >= n:
            sample = rng.sample(verified_rows, n)
            split_dir = out_base / f"verified_{n}"
            write_jsonl(
                split_dir / "train.jsonl",
                [to_mlx_chat_row(r["user_prompt"], r["teacher_response"]) for r in sample],
            )
            write_jsonl(split_dir / "valid.jsonl", valid_chat_rows)
            avg_tok = sum(r["response_tokens"] for r in sample) / n
            print(f"  [OK] {split_dir} (teacher acc=100.0%, avg_tok={avg_tok:.1f})")

            # 3. Verified + Concise (shortest N verified rationales)
            concise = sorted(
                verified_rows, key=lambda r: (r["response_tokens"], r["response_chars"])
            )[:n]
            rng.shuffle(concise)
            split_dir = out_base / f"verified_concise_{n}"
            write_jsonl(
                split_dir / "train.jsonl",
                [to_mlx_chat_row(r["user_prompt"], r["teacher_response"]) for r in concise],
            )
            write_jsonl(split_dir / "valid.jsonl", valid_chat_rows)
            avg_tok_c = sum(r["response_tokens"] for r in concise) / n
            print(f"  [OK] {split_dir} (teacher acc=100.0%, avg_tok={avg_tok_c:.1f})")
        else:
            print(
                f"  [SKIP] verified_{n} & verified_concise_{n}: "
                f"need {n} verified rows, have {len(verified_rows)}"
            )


if __name__ == "__main__":
    main()
