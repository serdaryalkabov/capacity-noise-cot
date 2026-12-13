#!/usr/bin/env python3
"""Generate publication-ready PDF and PNG figures from full-split results.

Reads:
  - results/full/summary.csv
  - results/full/preds_*.jsonl (for exact two-sided McNemar p-values)

Writes to results/figures/:
  - fig1_low_budget_verification.{pdf,png}
  - fig2_scaling_quality_vs_quantity.{pdf,png}
  - fig3_efficiency_pareto.{pdf,png}
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent.parent
SUMMARY_CSV = ROOT / "results" / "full" / "summary.csv"
PREDS_DIR = ROOT / "results" / "full"
OUT_DIR = ROOT / "results" / "figures"

# Colorblind-safe Okabe-Ito inspired palette
C_UNFILT = "#D55E00"   # vermilion
C_VER = "#0072B2"      # steel blue
C_CONCISE = "#009E73"  # bluish green
C_GRAY = "#6B7280"

SIZES = ["0.5b", "1.5b", "3b"]
SIZE_LABELS = {"0.5b": "0.5B", "1.5b": "1.5B", "3b": "3B"}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def load_summary() -> Dict[Tuple[str, str], dict]:
    """Return mapping (tag, dataset) -> row dict with numeric metrics."""
    data: Dict[Tuple[str, str], dict] = {}
    with SUMMARY_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data[(row["tag"], row["dataset"])] = {
                "accuracy": float(row["accuracy_pct"]),
                "strict_format": float(row["strict_format_pct"]),
                "parse_fail": float(row["parse_fail_pct"]),
                "avg_tokens": float(row["avg_tokens"]),
                "n_eval": int(row["n_eval"]),
            }
    return data


def exact_mcnemar_p(tag_a: str, tag_b: str, dataset: str) -> float:
    """Exact two-sided binomial McNemar test on paired JSONL predictions."""
    path_a = PREDS_DIR / f"preds_{tag_a}_{dataset}.jsonl"
    path_b = PREDS_DIR / f"preds_{tag_b}_{dataset}.jsonl"

    def load_correct(path: Path) -> list[bool]:
        out = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                out.append(bool(rec["is_correct"]))
        return out

    ca = load_correct(path_a)
    cb = load_correct(path_b)
    assert len(ca) == len(cb), f"Length mismatch: {path_a} vs {path_b}"

    b = sum(1 for a, x in zip(ca, cb) if a and not x)
    c = sum(1 for a, x in zip(ca, cb) if not a and x)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def p_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig1_low_budget_verification(data: Dict[Tuple[str, str], dict]) -> None:
    """Figure 1: N=250 verification & conciseness gains over Unfiltered 250."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    datasets = [
        ("csqa", "In-Domain: CommonsenseQA (n = 1,221)"),
        ("arc", "Out-of-Distribution: ARC-Challenge (n = 1,172)"),
    ]

    x = [0, 1, 2]
    width = 0.34

    for ax, (ds, title) in zip(axes, datasets):
        ver_deltas, ver_stars = [], []
        con_deltas, con_stars = [], []

        for sz in SIZES:
            t_unf = f"qwen25_{sz}_unfiltered_250"
            t_ver = f"qwen25_{sz}_verified_250"
            t_con = f"qwen25_{sz}_verified_concise_250"

            base_acc = data[(t_unf, ds)]["accuracy"]
            ver_deltas.append(data[(t_ver, ds)]["accuracy"] - base_acc)
            con_deltas.append(data[(t_con, ds)]["accuracy"] - base_acc)

            ver_stars.append(p_to_stars(exact_mcnemar_p(t_unf, t_ver, ds)))
            con_stars.append(p_to_stars(exact_mcnemar_p(t_unf, t_con, ds)))

        b1 = ax.bar(
            [i - width / 2 for i in x],
            ver_deltas,
            width=width,
            color=C_VER,
            edgecolor="white",
            linewidth=0.6,
            label="Verified 250 vs. Unfiltered 250",
            zorder=3,
        )
        b2 = ax.bar(
            [i + width / 2 for i in x],
            con_deltas,
            width=width,
            color=C_CONCISE,
            edgecolor="white",
            linewidth=0.6,
            label="Verified Concise 250 vs. Unfiltered 250",
            zorder=3,
        )

        for bars, deltas, stars in ((b1, ver_deltas, ver_stars), (b2, con_deltas, con_stars)):
            for bar, d, st in zip(bars, deltas, stars):
                cx = bar.get_x() + bar.get_width() / 2
                y_pos = max(d, 0) + 0.18
                star_txt = f"\n{st}" if st != "ns" else "\nns"
                weight = "bold" if st != "ns" else "normal"
                color = "#111827" if st != "ns" else C_GRAY
                ax.text(
                    cx,
                    y_pos,
                    f"+{d:.2f}{star_txt}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight=weight,
                    color=color,
                    linespacing=1.05,
                )

        ax.axhline(0, color="#374151", linewidth=0.9, zorder=2)
        ax.grid(axis="y", zorder=0)
        ax.set_title(title, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Qwen2.5-{SIZE_LABELS[s]}" for s in SIZES])
        ax.set_ylim(0, 7.2)

    axes[0].set_ylabel("Accuracy Gain over Unfiltered 250 (pp)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        -0.04,
        "Exact two-sided McNemar test on full official splits: * p < 0.05, ** p < 0.01, *** p < 0.001, ns: not significant.",
        ha="center",
        fontsize=8.5,
        color="#4B5563",
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    save_fig(fig, "fig1_low_budget_verification")


def plot_fig2_scaling(data: Dict[Tuple[str, str], dict]) -> None:
    """Figure 2: 2x3 scaling curves across N = 250, 1000, 2500."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8), sharex=True)
    budgets = [250, 1000, 2500]
    x_pos = [0, 1, 2]
    row_specs = [
        ("csqa", "CommonsenseQA\nAccuracy (%)"),
        ("arc", "ARC-Challenge (OOD)\nAccuracy (%)"),
    ]
    label_bbox = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)

    for r, (ds, ylabel) in enumerate(row_specs):
        for c, sz in enumerate(SIZES):
            ax = axes[r, c]
            unf_vals = [data[(f"qwen25_{sz}_unfiltered_{n}", ds)]["accuracy"] for n in budgets]
            ver_vals = [data[(f"qwen25_{sz}_verified_{n}", ds)]["accuracy"] for n in budgets]
            con_250 = data[(f"qwen25_{sz}_verified_concise_250", ds)]["accuracy"]

            ax.plot(
                x_pos,
                unf_vals,
                color=C_UNFILT,
                linestyle="--",
                marker="s",
                markersize=5.8,
                linewidth=2.0,
                label="Unfiltered",
                zorder=3,
            )
            ax.plot(
                x_pos,
                ver_vals,
                color=C_VER,
                linestyle="-",
                marker="o",
                markersize=6.0,
                linewidth=2.2,
                label="Verified",
                zorder=4,
            )
            ax.axhline(
                con_250,
                color=C_CONCISE,
                linestyle=":",
                linewidth=1.3,
                alpha=0.85,
                zorder=2,
            )
            ax.scatter(
                [0],
                [con_250],
                color=C_CONCISE,
                marker="*",
                s=160,
                edgecolors="white",
                linewidths=0.6,
                label="Verified Concise (N=250)",
                zorder=5,
            )

            all_y = unf_vals + ver_vals + [con_250]
            ymin, ymax = min(all_y), max(all_y)
            span = max(ymax - ymin, 4.0)
            ax.set_ylim(ymin - 0.30 * span, ymax + 0.30 * span)

            ax.annotate(
                f"{con_250:.1f}%",
                xy=(0, con_250),
                xytext=(8, 8 if con_250 >= ver_vals[0] else -16),
                textcoords="offset points",
                fontsize=8.3,
                fontweight="bold",
                color=C_CONCISE,
                bbox=label_bbox,
                zorder=6,
            )
            u_end, v_end = unf_vals[-1], ver_vals[-1]
            u_off = -16 if u_end < v_end else 8
            v_off = 8 if v_end >= u_end else -16
            ax.annotate(
                f"{u_end:.1f}%",
                xy=(2, u_end),
                xytext=(-2, u_off),
                textcoords="offset points",
                ha="right",
                fontsize=8.2,
                color=C_UNFILT,
                bbox=label_bbox,
                zorder=6,
            )
            ax.annotate(
                f"{v_end:.1f}%",
                xy=(2, v_end),
                xytext=(-2, v_off),
                textcoords="offset points",
                ha="right",
                fontsize=8.2,
                fontweight="bold",
                color=C_VER,
                bbox=label_bbox,
                zorder=6,
            )

            ax.grid(True, zorder=0)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(["250", "1,000", "2,500"])
            ax.set_xlim(-0.22, 2.22)

            if r == 0:
                ax.set_title(f"Student: Qwen2.5-{SIZE_LABELS[sz]}", pad=8)
            if r == 1:
                ax.set_xlabel("Training Examples (N, 2 epochs)")
            if c == 0:
                ax.set_ylabel(ylabel)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig2_scaling_quality_vs_quantity")


def plot_fig3_efficiency_pareto(data: Dict[Tuple[str, str], dict]) -> None:
    """Figure 3: Accuracy vs. Average Generated Tokens (N=250 regimes + N=2500 refs)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    datasets = [
        ("csqa", "In-Domain: CommonsenseQA (n = 1,221)"),
        ("arc", "Out-of-Distribution: ARC-Challenge (n = 1,172)"),
    ]
    size_markers = {"0.5b": "o", "1.5b": "s", "3b": "^"}
    label_bbox = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)

    for ax, (ds, title) in zip(axes, datasets):
        for sz in SIZES:
            m = size_markers[sz]
            p_unf = data[(f"qwen25_{sz}_unfiltered_250", ds)]
            p_ver = data[(f"qwen25_{sz}_verified_250", ds)]
            p_con = data[(f"qwen25_{sz}_verified_concise_250", ds)]
            p_u25 = data[(f"qwen25_{sz}_unfiltered_2500", ds)]

            ax.annotate(
                "",
                xy=(p_con["avg_tokens"], p_con["accuracy"]),
                xytext=(p_unf["avg_tokens"], p_unf["accuracy"]),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#9CA3AF",
                    lw=1.3,
                    shrinkA=6,
                    shrinkB=7,
                    connectionstyle="arc3,rad=-0.06",
                ),
                zorder=2,
            )

            ax.scatter(
                p_u25["avg_tokens"],
                p_u25["accuracy"],
                facecolors="white",
                edgecolors=C_UNFILT,
                marker=m,
                s=62,
                linewidths=1.4,
                zorder=3,
            )
            ax.scatter(
                p_unf["avg_tokens"],
                p_unf["accuracy"],
                color=C_UNFILT,
                marker=m,
                s=66,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
            ax.scatter(
                p_ver["avg_tokens"],
                p_ver["accuracy"],
                color=C_VER,
                marker=m,
                s=68,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
            ax.scatter(
                p_con["avg_tokens"],
                p_con["accuracy"],
                color=C_CONCISE,
                marker=m,
                s=82,
                edgecolors="white",
                linewidths=0.7,
                zorder=5,
            )

            tok_drop = (1.0 - p_con["avg_tokens"] / p_unf["avg_tokens"]) * 100
            ax.annotate(
                f"{SIZE_LABELS[sz]} (-{tok_drop:.0f}% tok)",
                xy=(p_con["avg_tokens"], p_con["accuracy"]),
                xytext=(-4, 9),
                textcoords="offset points",
                ha="left",
                fontsize=8.3,
                fontweight="bold",
                color="#111827",
                bbox=label_bbox,
                zorder=6,
            )

        ax.grid(True, zorder=0)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Average Generated Tokens (lower = faster)")
        ax.set_ylabel("Accuracy (%)")
        if ds == "csqa":
            ax.set_xlim(52, 86)
            ax.set_ylim(43, 84)
        else:
            ax.set_xlim(64, 98)
            ax.set_ylim(40, 87)

        ax.text(
            0.03,
            0.95,
            "← Faster & More Accurate",
            transform=ax.transAxes,
            fontsize=8.3,
            color="#047857",
            fontweight="bold",
            va="top",
        )

    regime_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_UNFILT, markersize=7.5, label="Unfiltered 250"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_VER, markersize=7.5, label="Verified 250"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CONCISE, markersize=8.0, label="Verified Concise 250"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_UNFILT, markeredgewidth=1.4, markersize=7.5, label="Unfiltered 2,500 (ref)"),
    ]
    size_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#374151", markersize=7, label="0.5B"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#374151", markersize=7, label="1.5B"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#374151", markersize=7.5, label="3B"),
    ]
    fig.legend(
        handles=regime_handles + size_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=4,
        frameon=False,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save_fig(fig, "fig3_efficiency_pareto")


def main() -> None:
    configure_style()
    data = load_summary()
    plot_fig1_low_budget_verification(data)
    plot_fig2_scaling(data)
    plot_fig3_efficiency_pareto(data)
    print(f"Saved 3 publication figures (PDF + PNG) to {OUT_DIR}")


if __name__ == "__main__":
    main()
