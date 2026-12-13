# Capacity-Dependent Noise Sensitivity in Chain-of-Thought Distillation for Small Language Models

**Author:** Serdar Yalkabov  
**Paper:** [paper/paper.pdf](paper/paper.pdf) | [paper/draft.md](paper/draft.md)

This repository contains the code, configs, evaluation outputs, figures, and paper source for a controlled 24-checkpoint scaling study on synthetic Chain-of-Thought (CoT) distillation for small language models (`Qwen2.5-0.5B`, `1.5B`, and `3B`), run entirely locally on a single 16 GB Apple Silicon MacBook using `mlx-lm` 4-bit QLoRA (\$0 API cost).

---

## Key Findings

Distilling from a local 4-bit `Qwen2.5-7B-Instruct` teacher (~18.9% natural error/format noise on CommonsenseQA) and evaluating on full official **CommonsenseQA** (`n = 1,221`, in-domain) and **ARC-Challenge** (`n = 1,172`, out-of-distribution) splits with exact two-sided McNemar tests:

1. **Capacity-Dependent Noise Sensitivity:** At `N = 250`, removing wrong teacher traces yields large, highly significant in-domain gains below `3B` (**+4.67 pp** at `0.5B`, `p = 0.0016`; **+4.91 pp** at `1.5B`, `p = 0.00015`), but a negligible **+0.41 pp** (`p = 0.74`) at `3B`.
2. **Quality Beats 10x Quantity at `1.5B` and `3B`:** With 10x fewer examples and 10x fewer gradient steps, `verified_concise_250` beats `unfiltered_2500` on CommonsenseQA for both `1.5B` (`71.17%` vs. `69.53%`) and `3B` (`75.35%` vs. `73.63%`), matches or beats it on OOD ARC-Challenge, and cuts generated token length by **14–24%**.
3. **Only `0.5B` Still Relies on Raw In-Domain Volume:** Unlike `1.5B` and `3B`, `0.5B` continues climbing with more raw in-domain data (`46.85%` → `54.30%`).
4. **OOD Transfer Needs Clean Data at Every Scale:** Even when `3B` shrugs off teacher noise in-domain, answer verification consistently boosts OOD ARC-Challenge accuracy across all three sizes (`+2.56 pp` at `3B` `N = 250`, `p = 0.017`; `verified_2500` achieves the top ARC score for every student).

![Low-Budget Verification Gains](results/figures/fig1_low_budget_verification.png)

---

## Main Results (Full Official Splits)

### In-Domain: CommonsenseQA (`n = 1,221`, Accuracy %)

| Student | Base | `unfilt_250` | `ver_250` | `concise_250` | `unfilt_1000` | `ver_1000` | `unfilt_2500` | `ver_2500` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.5B** | 17.04 | 46.85 | 51.52 | 51.27 | 51.35 | 52.99 | **54.30** | 53.56 |
| **1.5B** | 64.37 | 65.60 | 70.52 | **71.17** | 67.40 | 71.09 | 69.53 | 70.68 |
| **3B** | 37.84 | 73.87 | 74.28 | **75.35** | 73.55 | 74.53 | 73.63 | 74.53 |

### Out-of-Distribution: ARC-Challenge (`n = 1,172`, Accuracy %)

| Student | Base | `unfilt_250` | `ver_250` | `concise_250` | `unfilt_1000` | `ver_1000` | `unfilt_2500` | `ver_2500` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.5B** | 11.86 | 43.52 | 44.45 | 44.80 | 43.26 | 44.88 | 43.94 | **45.65** |
| **1.5B** | 67.15 | 66.89 | 69.62 | 70.65 | 70.39 | 69.80 | 69.37 | **71.33** |
| **3B** | 36.60 | 77.47 | 80.03 | 78.07 | 76.79 | 78.58 | 78.07 | **80.20** |

---

## Repository Structure

```text
capacity-noise-cot/
├── paper/
│   ├── paper.pdf                   # Compiled 7-page paper PDF
│   └── draft.md                    # Full paper Markdown source
├── scripts/
│   ├── generate_teacher_cot.py     # Generate 3,200 CoT traces from Qwen2.5-7B-4bit
│   ├── build_splits.py             # Build unfiltered, verified, and verified_concise splits
│   ├── run_scaling_grid.py         # Run 4-bit QLoRA training across 0.5B / 1.5B / 3B
│   ├── evaluate_student.py         # Evaluate a single checkpoint on CSQA & ARC-Challenge
│   ├── eval_full_splits.py         # Evaluate all 24 checkpoints on full official splits
│   ├── plot_figures.py             # Generate Figures 1–3 (PDF + 300 DPI PNG)
│   └── build_paper_pdf.py          # Compile paper/paper.pdf via ReportLab
├── configs/                        # Generated mlx-lm LoRA YAML configs
├── results/
│   ├── full/summary.csv            # Full-split metrics for all 24 checkpoints
│   └── figures/                    # Publication figures (PDF + PNG)
├── EXPERIMENT_LOG.md               # Detailed experiment log & decisions
└── requirements.txt
```

---

## Reproduction

### 1. Environment Setup (Apple Silicon / macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Full Pipeline

```bash
# 1) Generate 3,200 teacher CoT rationales (Qwen2.5-7B-Instruct-4bit)
python scripts/generate_teacher_cot.py

# 2) Build fixed-seed splits (N = 250, 1000, 2500)
python scripts/build_splits.py

# 3) Train all 21 4-bit QLoRA student adapters (2 epochs, seed 42)
python scripts/run_scaling_grid.py

# 4) Evaluate all 24 checkpoints on full CSQA (1,221) & ARC-Challenge (1,172)
python scripts/eval_full_splits.py

# 5) Regenerate publication figures and paper PDF
python scripts/plot_figures.py
python scripts/build_paper_pdf.py
```

---

## Citation

```bibtex
@misc{yalkabov2026capacity,
  title={Capacity-Dependent Noise Sensitivity in Chain-of-Thought Distillation for Small Language Models},
  author={Serdar Yalkabov},
  year={2026},
  howpublished={\url{https://github.com/<your-username>/capacity-noise-cot}}
}
```
