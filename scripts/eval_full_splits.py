#!/usr/bin/env python3
"""
Re-evaluate all already-trained adapters (and base models) from results/summary.csv
on the FULL CommonsenseQA validation split (1,221 questions) and FULL ARC-Challenge
test split (1,172 questions) — zero retraining required.

Saves clean paper-grade outputs to:
  - results/full/summary_full.csv
  - results/full/preds_<tag>_<dataset>.jsonl

100% resumable: skips any (tag, dataset) already logged in results/full/summary_full.csv.

Usage:
  # Evaluate all 24 checkpoints on full CSQA + ARC splits:
  python scripts/eval_full_splits.py

  # Or evaluate only the headline checkpoints first (N=250 + N=2500):
  python scripts/eval_full_splits.py --only-headline
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

HEADLINE_SUFFIXES = (
    "_unfiltered_250",
    "_verified_250",
    "_verified_concise_250",
    "_unfiltered_2500",
    "_verified_2500",
)


def load_unique_runs(pilot_csv: Path) -> list:
    if not pilot_csv.exists():
        raise FileNotFoundError(f"Pilot summary not found: {pilot_csv}")
    seen = set()
    runs = []
    with pilot_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = row["tag"]
            if tag in seen:
                continue
            seen.add(tag)
            runs.append(
                {
                    "tag": tag,
                    "model": row["model"],
                    "adapter_path": row["adapter_path"],
                }
            )
    return runs


def load_done_pairs(full_csv: Path) -> set:
    if not full_csv.exists():
        return set()
    done = set()
    with full_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done.add((row["tag"], row["dataset"]))
    return done


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved adapters on full CSQA & ARC splits.")
    parser.add_argument("--pilot-csv", type=str, default="results/summary.csv")
    parser.add_argument("--results-dir", type=str, default="results/full")
    parser.add_argument("--datasets", nargs="+", default=["csqa", "arc"], choices=["csqa", "arc"])
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument(
        "--only-headline",
        action="store_true",
        help="Evaluate only the headline N=250 and N=2500 checkpoints first.",
    )
    args = parser.parse_args()

    runs = load_unique_runs(Path(args.pilot_csv))
    if args.only_headline:
        runs = [r for r in runs if r["tag"].endswith(HEADLINE_SUFFIXES)]

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # evaluate_student.py writes to <results-dir>/summary.csv
    full_csv = out_dir / "summary.csv"
    done_pairs = load_done_pairs(full_csv)

    pending_jobs = []
    for r in runs:
        missing_ds = [ds for ds in args.datasets if (r["tag"], ds) not in done_pairs]
        if not missing_ds:
            print(f"[SKIP] {r['tag']} already evaluated on {args.datasets}")
            continue
        if r["adapter_path"] != "base" and not Path(r["adapter_path"]).exists():
            print(f"[MISSING] Adapter not found for {r['tag']}: {r['adapter_path']}")
            continue
        pending_jobs.append((r, missing_ds))

    print(f"\nQueued {len(pending_jobs)} full-split evaluation job(s) -> {full_csv}")
    for idx, (r, missing_ds) in enumerate(pending_jobs, 1):
        print(f"\n[{idx}/{len(pending_jobs)}] === Full Eval: {r['tag']} ({missing_ds}) ===")
        cmd = [
            sys.executable,
            "scripts/evaluate_student.py",
            "--model",
            r["model"],
            "--tag",
            r["tag"],
            "--datasets",
            *missing_ds,
            "--limit",
            "0",
            "--chunk-size",
            str(args.chunk_size),
            "--results-dir",
            str(out_dir),
        ]
        if r["adapter_path"] != "base":
            cmd.extend(["--adapter-path", r["adapter_path"]])
        subprocess.run(cmd, check=True)

    print(f"\nFull-split evaluation complete! Paper-grade table saved in {full_csv}.")


if __name__ == "__main__":
    main()
