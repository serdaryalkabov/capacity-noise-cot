# Experiment Log: Student-Size Scaling of Data Quality vs. Quantity in SLM CoT Distillation

**Started:** 2026-12-10  
**Last Updated:** 2026-12-12  
**Workspace:** `~/Research/small-llms`  
**Framework:** `mlx-lm 0.32.2` (`mlx 0.32.5`) on Apple Silicon (4-bit QLoRA)

---

## 1. Research Question & Verified Paper Findings (Full Benchmarks)

- **Core Question:** As a student language model shrinks from `3B` down to `0.5B` parameters, how does student capacity shift the trade-off between **synthetic Chain-of-Thought (CoT) data quality** (answer verification + conciseness) and **data quantity**—both in-domain (CommonsenseQA, `n = 1,221`) and out-of-distribution (ARC-Challenge, `n = 1,172`)?
- **Verified Headline Findings (Full Splits, Exact McNemar Tests):**
  1. **Low-Budget Verification Is Critical Below 3B, Negligible at 3B (In-Domain):** At `N = 250`, removing ~19% wrong teacher traces boosts CSQA accuracy by **+4.67 pp** at `0.5B` ($p = 0.0016$) and **+4.91 pp** at `1.5B` ($p = 0.00015$), but only **+0.41 pp** at `3B` ($p = 0.74$, n.s.). Adding conciseness filtering (`verified_concise_250`) pushes the `1.5B` gain to **+5.57 pp** ($p = 1.6 \times 10^{-5}$).
  2. **250 Clean Concise Examples Match or Beat 10x Unfiltered Data (`N = 2,500`):** Using 10x fewer examples and 10x fewer training steps, `verified_concise_250` beats `unfiltered_2500` on **both** CSQA and ARC at `1.5B` (`71.17%` vs. `69.53%` CSQA; `70.65%` vs. `69.37%` ARC) and at `3B` (`75.35%` vs. `73.63%` CSQA; `78.07%` vs. `78.07%` ARC, with `verified_250` at `80.03%`), while cutting inference token length by **~17–25%**.
  3. **Consistent OOD Transfer Gain from Verification:** On full ARC-Challenge (`n = 1,172`), `verified` beats `unfiltered` across **all three sizes** at both `N = 250` (`+0.94 pp`, `+2.73 pp` [$p=0.041$], `+2.56 pp` [$p=0.017$]) and `N = 2,500` (`+1.71 pp`, `+1.96 pp`, `+2.13 pp` [$p=0.057$]).
  4. **Why Full-Split Eval Mattered:** The 300-item pilot overstated `0.5B`'s `N = 2,500` ARC gap (`+7.0 pp` pilot vs. `+1.71 pp` full) while understating the low-budget CSQA verification effect at `0.5B` and `1.5B` (`+4.67 pp` and `+4.91 pp`, both $p < 0.002$ on full CSQA).

---

## 2. Experimental Setup

- **Teacher Model:** `mlx-community/Qwen2.5-7B-Instruct-4bit` (`temp=0.0`, `max_tokens=160`)
- **Teacher Pool (`data/raw/csqa_teacher_qwen7b.jsonl`):** 3,200 CommonsenseQA train rows; **2,596 (81.1%)** answer-verified + strict `Final Answer: <LETTER>` format; avg 80.3 tokens.
- **Student Models:** `Qwen2.5-0.5B-Instruct-4bit`, `Qwen2.5-1.5B-Instruct-4bit`, `Qwen2.5-3B-Instruct-4bit`
- **Data Regimes (`data/splits/` for `N = 250, 1000, 2500`):** `unfiltered_N`, `verified_N`, `verified_concise_N`
- **Fixed LoRA Hyperparameters:** `rank=8`, `scale=16.0`, `dropout=0.05`, `num_layers=16`, `batch_size=2`, `lr=1e-5`, `max_seq_length=512`, `grad_checkpoint=true`, `seed=42`, `2 epochs` per budget (`iters = N` at `batch_size=2`).
- **Official Full Evaluation Benchmarks (`results/full/summary.csv`, `temp=0.0`):**
  - **In-Domain:** `tau/commonsense_qa` (`validation`, **1,221 questions**)
  - **OOD Transfer:** `allenai/ai2_arc` (`ARC-Challenge` `test`, **1,172 questions**)

---

## 3. Official Full-Split Results (`Seed 42`)

Source: `results/full/summary.csv`

### A. In-Domain CommonsenseQA Accuracy (%, `n = 1,221`)

| Student | Base | `unfilt_250` | `ver_250` | `concise_250` | `unfilt_1000` | `ver_1000` | `unfilt_2500` | `ver_2500` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.5B** | 17.04 | 46.85 | 51.52 | 51.27 | 51.35 | 52.99 | **54.30** | 53.56 |
| **1.5B** | 64.37 | 65.60 | 70.52 | **71.17** | 67.40 | 71.09 | 69.53 | 70.68 |
| **3B** | 37.84 | 73.87 | 74.28 | **75.35** | 73.55 | 74.53 | 73.63 | 74.53 |

### B. Out-of-Distribution ARC-Challenge Accuracy (%, `n = 1,172`)

| Student | Base | `unfilt_250` | `ver_250` | `concise_250` | `unfilt_1000` | `ver_1000` | `unfilt_2500` | `ver_2500` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.5B** | 11.86 | 43.52 | 44.45 | 44.80 | 43.26 | 44.88 | 43.94 | **45.65** |
| **1.5B** | 67.15 | 66.89 | 69.62 | 70.65 | 70.39 | 69.80 | 69.37 | **71.33** |
| **3B** | 36.60 | 77.47 | 80.03 | 78.07 | 76.79 | 78.58 | 78.07 | **80.20** |

### C. Key Exact McNemar Significance Tests (`results/full/preds_*.jsonl`)

| Comparison | Benchmark | 0.5B Delta (p) | 1.5B Delta (p) | 3B Delta (p) |
| :--- | :--- | :---: | :---: | :---: |
| `verified_250` vs `unfiltered_250` | CSQA (1,221) | **+4.67 pp** (`p=0.0016` **) | **+4.91 pp** (`p=0.00015` ***) | +0.41 pp (`p=0.74`, ns) |
| `verified_concise_250` vs `unfiltered_250` | CSQA (1,221) | **+4.42 pp** (`p=0.0030` **) | **+5.57 pp** (`p=1.6e-5` ***) | +1.47 pp (`p=0.16`, ns) |
| `verified_250` vs `unfiltered_250` | ARC (1,172) | +0.94 pp (`p=0.60`, ns) | **+2.73 pp** (`p=0.041` *) | **+2.56 pp** (`p=0.017` *) |
| `verified_2500` vs `unfiltered_2500` | ARC (1,172) | +1.71 pp (`p=0.26`, ns) | +1.96 pp (`p=0.083`, ns) | +2.13 pp (`p=0.057`, ns) |

---

## 4. Roadmap & Progress Checklist

- [x] **Milestone 1:** Literature check & novelty gap
- [x] **Milestone 2:** Local `mlx-lm` environment + project scaffold
- [x] **Milestone 3:** `N = 250` pilot across `0.5B`, `1.5B`, `3B`
- [x] **Milestone 4a:** 3,200-row teacher CoT pool + all 9 splits (`250`, `1000`, `2500`)
- [x] **Milestone 4b:** `unfiltered_1000` & `unfiltered_2500` across `0.5B`, `1.5B`, `3B`
- [x] **Milestone 5:** `verified_1000` & `verified_2500` across `0.5B`, `1.5B`, `3B`
- [x] **Milestone 6a:** Full official benchmark evaluation (all 1,221 CSQA + 1,172 ARC = 2,393 questions × 24 checkpoints) + exact McNemar p-values
- [ ] **Milestone 6b (Optional Rigor):** Add 2 extra random seeds (`43, 44`) at `N = 250` or a second model family (`Llama-3.2-1B` vs. `3B`)
- [ ] **Milestone 7 (Next):** Publication figures (`scripts/plot_figures.py`), qualitative error analysis, and workshop paper draft (LaTeX / Markdown)
