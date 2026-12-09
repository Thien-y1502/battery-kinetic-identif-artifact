"""Standalone V2 figure script for 36_J57_Battery_Kinetic_Identif/fig3."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import q1_figure_kit as qk

EXP_DIR = PAPER_DIR / "experiments" / "results"
FIG_DIR = PAPER_DIR / "figures_studio"
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"

NOM_CSV = EXP_DIR / "frozen_nominal_metrics.csv"
OOD_CSV = EXP_DIR / "frozen_ood_pooled.csv"
GRID_CSV = EXP_DIR / "frozen_grid_25.csv"
TRUTH_CSV = EXP_DIR / "frozen_ood_by_truth.csv"


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_fig3(ood_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(preset["width_2col"], 3.15), gridspec_kw={"wspace": 0.28, "width_ratios": [1.0, 1.22]}
    )

    labels = ["Nonlinear\n(V, T)", "Local-linear\n(V, T)", "Voltage\nridge"]
    colors = [qk.OI["blue"], qk.OI["orange"], qk.OI["green"]]
    pooled = [float(r["pooled_rmse"]) for r in ood_rows]
    p0 = [float(r["rmse_p0"]) for r in ood_rows]
    p1 = [float(r["rmse_p1"]) for r in ood_rows]

    xa = np.arange(len(labels), dtype=float)
    bars_a = ax_a.bar(xa, pooled, width=0.52, color=colors, edgecolor="white", linewidth=0.9)
    for rect, col in zip(bars_a, colors):
        h = rect.get_height()
        ax_a.text(rect.get_x() + rect.get_width() / 2, h + 0.009, f"{h:.4f}", ha="center", va="bottom", fontsize=8.6, color=col, fontweight="bold")

    qk.add_clean_lateral_callout(
        ax_a,
        xy=(0.5, 0.222),
        xytext=(0.5, 0.355),
        text="Near parity: $0.1845$ vs. $0.1838$\n(no nonlinear advantage)",
        color=qk.OI["black"],
        side="left",
        ha="center",
        shrinkB=6.0,
        fontsize=8.5,
        bold=False,
    )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(labels, fontsize=8.9)
    ax_a.set_ylabel("Pooled parameter RMSE (40 OOD)", fontsize=9.5)
    ax_a.set_ylim(0, 0.415)
    ax_a.set_title("(a) Pooled Out-of-Distribution RMSE", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    # Panel (b): Coordinatewise decomposition
    xb = np.arange(2, dtype=float)
    w = 0.24
    leg_labels = ["Nonlinear (V, T)", "Local-linear (V, T)", "Voltage ridge"]
    for idx, (lbl, col) in enumerate(zip(leg_labels, colors)):
        vals = [p0[idx], p1[idx]]
        off = (idx - 1) * w
        bars = ax_b.bar(xb + off, vals, width=w, color=col, edgecolor="white", linewidth=0.8, label=lbl)
        for rect in bars:
            h = rect.get_height()
            ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([r"$\mathrm{RMSE}(p_0)$", r"$\mathrm{RMSE}(p_1)$"], fontsize=9.2)
    ax_b.set_ylabel("Coordinatewise OOD RMSE", fontsize=9.5)
    ax_b.set_ylim(0, 0.52)
    ax_b.set_title("(b) Error Attribution Across $p_0$ and $p_1$", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="")
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    fig.set_size_inches(preset["width_2col"], 3.35)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.18)
    qk.place_top_legend(fig, ncol=3, y=0.895, fontsize=9.0, top_margin=0.80)
    qk.export_figure(
        fig,
        FIG_DIR / "fig3",
        "fig3",
        overleaf_pdf=OVERLEAF_DIR / "fig3.pdf",
        source_csvs=[OOD_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Pooled and coordinatewise out-of-distribution parameter errors across 40 matched truth/seed cases.",
    )
    plt.close(fig)

if __name__ == "__main__":
    build_fig3(load_csv(OOD_CSV))
