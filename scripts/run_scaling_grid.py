#!/usr/bin/env python3
"""
Resumable runner for the SLM distillation scaling grid (sizes x regimes x budgets).
Generates YAML configs automatically, skips any run already logged in results/summary.csv,
trains with mlx_lm.lora (2 epochs by default so every budget sees the same number of passes),
and evaluates on CSQA + ARC-Challenge.

Usage:
  # Fast quality-vs-quantity crossover check (unfiltered at N=1000 and N=2500 vs existing verified_250):
  python scripts/run_scaling_grid.py \
    --sizes 0.5b 1.5b 3b \
    --regimes unfiltered \
    --budgets 1000 2500

  # Full scaling grid (all 3 regimes at N=1000 and N=2500):
  python scripts/run_scaling_grid.py \
    --sizes 0.5b 1.5b 3b \
    --regimes unfiltered verified verified_concise \
    --budgets 1000 2500
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

MODEL_MAP = {
    "0.5b": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "1.5b": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "3b": "mlx-community/Qwen2.5-3B-Instruct-4bit",
}


def load_completed_tags(summary_csv: Path, datasets: list) -> set:
    if not summary_csv.exists():
        return set()
    by_tag = {}
    with summary_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_tag.setdefault(row["tag"], set()).add(row["dataset"])
    required = set(datasets)
    return {tag for tag, ds_set in by_tag.items() if required.issubset(ds_set)}


def make_config(model_repo: str, split_dir: str, adapter_dir: str, iters: int, seed: int) -> dict:
    return {
        "model": model_repo,
        "train": True,
        "fine_tune_type": "lora",
        "data": split_dir,
        "adapter_path": adapter_dir,
        "seed": seed,
        "num_layers": 16,
        "batch_size": 2,
        "iters": iters,
        "val_batches": 25,
        "learning_rate": 1e-5,
        "max_seq_length": 512,
        "grad_checkpoint": True,
        "steps_per_report": 50,
        "steps_per_eval": max(50, iters // 5),
        "save_every": max(100, iters // 2),
        "lora_parameters": {
            "rank": 8,
            "scale": 16.0,
            "dropout": 0.05,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Run resumable SLM distillation scaling experiments.")
    parser.add_argument("--sizes", nargs="+", default=["0.5b", "1.5b", "3b"], choices=list(MODEL_MAP.keys()))
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["unfiltered"],
        choices=["unfiltered", "verified", "verified_concise"],
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=[1000, 2500])
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per run (batch_size=2 -> iters = N * epochs / 2).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-limit", type=int, default=300, help="Eval questions per benchmark (0 = full split).")
    parser.add_argument("--datasets", nargs="+", default=["csqa", "arc"], choices=["csqa", "arc"])
    args = parser.parse_args()

    configs_dir = Path("configs")
    configs_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = Path("results/summary.csv")

    completed_tags = load_completed_tags(summary_csv, args.datasets)

    jobs = []
    for size in args.sizes:
        for budget in args.budgets:
            for regime in args.regimes:
                split_name = f"{regime}_{budget}"
                tag = f"qwen25_{size}_{split_name}" if args.seed == 42 else f"qwen25_{size}_{split_name}_s{args.seed}"
                if tag in completed_tags:
                    print(f"[SKIP] {tag} already evaluated in {summary_csv}")
                    continue
                split_path = Path("data/splits") / split_name
                if not (split_path / "train.jsonl").exists():
                    print(f"[MISSING] {split_path}/train.jsonl not found — run build_splits.py first.")
                    continue
                jobs.append((size, regime, budget, split_name, tag))

    print(f"\nQueued {len(jobs)} experiment(s).")
    for idx, (size, regime, budget, split_name, tag) in enumerate(jobs, 1):
        model_repo = MODEL_MAP[size]
        iters = max(1, (budget * args.epochs) // 2)  # batch_size = 2
        adapter_dir = f"adapters/{tag}_s{args.seed}" if args.seed == 42 else f"adapters/{tag}"
        cfg_path = configs_dir / f"grid_{tag}.yaml"

        cfg = make_config(
            model_repo=model_repo,
            split_dir=f"data/splits/{split_name}",
            adapter_dir=adapter_dir,
            iters=iters,
            seed=args.seed,
        )
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        print(f"\n[{idx}/{len(jobs)}] === Training {tag} ({iters} iters, {args.epochs} epochs) ===")
        subprocess.run(["mlx_lm.lora", "--config", str(cfg_path)], check=True)

        print(f"[{idx}/{len(jobs)}] === Evaluating {tag} ===")
        eval_cmd = [
            sys.executable,
            "scripts/evaluate_student.py",
            "--model",
            model_repo,
            "--adapter-path",
            adapter_dir,
            "--tag",
            tag,
            "--datasets",
            *args.datasets,
            "--limit",
            str(args.eval_limit),
        ]
        subprocess.run(eval_cmd, check=True)

    print("\nAll queued scaling runs finished! Check results/summary.csv.")


if __name__ == "__main__":
    main()
