#!/usr/bin/env python3
"""
Generate teacher Chain-of-Thought (CoT) rationales for CommonsenseQA locally on Apple Silicon
using mlx-lm continuous batching, with automatic chunked checkpointing and resume support.

Usage:
  # Quick pilot (600 examples):
  python scripts/generate_teacher_cot.py --limit 600

  # Extend the exact same file to 5,000 examples later (skips already-generated IDs):
  python scripts/generate_teacher_cot.py --limit 5000
"""

import argparse
import json
import re
from pathlib import Path
from typing import Optional, Tuple

from datasets import load_dataset
from tqdm import tqdm

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. Answer the multiple-choice question by "
    "reasoning briefly in 2-4 sentences, then end with a single line in the exact format: "
    "Final Answer: <LETTER>"
)


def format_csqa_user_prompt(example: dict) -> str:
    labels = example["choices"]["label"]
    texts = example["choices"]["text"]
    options = "\n".join(f"({lbl}) {txt}" for lbl, txt in zip(labels, texts))
    return (
        f"Question: {example['question']}\n\n"
        f"Options:\n{options}\n\n"
        "Reason step by step and end with 'Final Answer: <LETTER>'."
    )


def parse_answer_letter(text: str) -> Tuple[Optional[str], bool]:
    """Returns (predicted_letter, strict_format_ok)."""
    strict = re.findall(r"Final\s+Answer\s*:\s*\(?([A-E])\)?", text, flags=re.IGNORECASE)
    if strict:
        return strict[-1].upper(), True

    fallback = re.findall(
        r"\b(?:answer|option)\s*(?:is|:)?\s*\(?([A-E])\)?\b", text, flags=re.IGNORECASE
    )
    if fallback:
        return fallback[-1].upper(), False

    return None, False


def load_existing_ids(output_path: Path) -> set:
    if not output_path.exists():
        return set()
    done = set()
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def main():
    parser = argparse.ArgumentParser(description="Generate local teacher CoT rationales with mlx-lm.")
    parser.add_argument("--model", type=str, default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    parser.add_argument("--output", type=str, default="data/raw/csqa_teacher_qwen7b.jsonl")
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--temp", type=float, default=0.0)
    args = parser.parse_args()

    # Import MLX lazily so --help works even without Metal
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading tau/commonsense_qa (train split)...")
    ds = load_dataset("tau/commonsense_qa", split="train").shuffle(seed=args.seed)
    ds = ds.select(range(min(args.limit, len(ds))))

    done_ids = load_existing_ids(output_path)
    pending = [ex for ex in ds if ex["id"] not in done_ids]
    print(f"Target: {len(ds)} | Done: {len(done_ids)} | Remaining: {len(pending)}")
    if not pending:
        print("Nothing left to generate. Done!")
        return

    print(f"Loading teacher model: {args.model}")
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=args.temp)

    total_written = total_correct = total_format_ok = 0

    with output_path.open("a", encoding="utf-8") as fout:
        pbar = tqdm(range(0, len(pending), args.chunk_size), desc="Teacher CoT")
        for start in pbar:
            chunk = pending[start : start + args.chunk_size]
            user_prompts, encoded_prompts = [], []

            for ex in chunk:
                user_prompt = format_csqa_user_prompt(ex)
                user_prompts.append(user_prompt)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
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

            for ex, user_prompt, text in zip(chunk, user_prompts, resp.texts):
                cleaned = text.strip()
                pred, format_ok = parse_answer_letter(cleaned)
                gold = ex["answerKey"].strip().upper()
                is_correct = pred == gold
                tok_len = len(tokenizer.encode(cleaned, add_special_tokens=False))

                row = {
                    "id": ex["id"],
                    "question": ex["question"],
                    "choices": ex["choices"],
                    "gold": gold,
                    "user_prompt": user_prompt,
                    "teacher_model": args.model,
                    "teacher_response": cleaned,
                    "teacher_pred": pred,
                    "format_ok": format_ok,
                    "is_correct": is_correct,
                    "response_tokens": tok_len,
                    "response_chars": len(cleaned),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                total_written += 1
                total_correct += int(is_correct)
                total_format_ok += int(format_ok)

            fout.flush()
            mx.clear_cache()
            pbar.set_postfix(
                acc=f"{100.0 * total_correct / total_written:.1f}%",
                fmt=f"{100.0 * total_format_ok / total_written:.1f}%",
                tps=f"{resp.stats.generation_tps:.0f}",
            )

    print(
        f"\nWrote {total_written} rows -> {output_path} "
        f"(Teacher acc: {100.0 * total_correct / total_written:.1f}%, "
        f"strict format: {100.0 * total_format_ok / total_written:.1f}%)."
    )


if __name__ == "__main__":
    main()
