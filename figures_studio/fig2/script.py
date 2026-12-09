"""Standalone V2 figure script for 36_J57_Battery_Kinetic_Identif/fig2."""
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


def build_fig2(nom_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(preset["width_2col"], 3.15), gridspec_kw={"wspace": 0.28, "width_ratios": [1.22, 1.0]}
    )

    methods = [r["method"] for r in nom_rows]
    colors = [qk.OI["blue"], qk.OI["orange"], qk.OI["green"]]
    p0_v = [float(r["p0_rmse"]) for r in nom_rows]
    p1_v = [float(r["p1_rmse"]) for r in nom_rows]
    hold_v = [float(r["holdout_rmse"]) for r in nom_rows]

    x = np.arange(2, dtype=float)
    w = 0.24
    for idx, (m_name, col) in enumerate(zip(methods, colors)):
        vals = [p0_v[idx], p1_v[idx]]
        off = (idx - 1) * w
        bars = ax_a.bar(x + off, vals, width=w, color=col, edgecolor="white", linewidth=0.8, label=m_name)
        for rect in bars:
            h = rect.get_height()
            ax_a.text(rect.get_x() + rect.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([r"Amplitude $p_0$", r"Gradient $p_1$"], fontsize=9.2)
    ax_a.set_ylabel("Nominal parameter RMSE (20 seeds)", fontsize=9.5)
    ax_a.set_ylim(0, 0.295)
    ax_a.set_title("(a) Coefficient Recovery Under Prior Ridge Bias", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    xb = np.arange(len(methods), dtype=float)
    bars_b = ax_b.bar(xb, hold_v, width=0.52, color=colors, edgecolor="white", linewidth=0.9)
    for rect, col in zip(bars_b, colors):
        h = rect.get_height()
        ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.00045, f"{h:.4f}", ha="center", va="bottom", fontsize=8.7, color=col, fontweight="bold")

    qk.ortho_callout(
        ax_b,
        "Lower holdout error yet\nhigher $p_1$ parameter error",
        xy=(0.0, hold_v[0] + 0.0020),
        xytext=(0.78, 0.0205),
        color=qk.OI["blue"],
        mode="hv",
        fontsize=8.5,
        bold=False,
    )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["Nonlinear\n(V, T)", "Local linear\n(V, T)", "Voltage\nridge"], fontsize=8.9)
    ax_b.set_ylabel(r"Held-out concentration RMSE", fontsize=9.5)
    ax_b.set_ylim(0, 0.0235)
    ax_b.set_title("(b) State Prediction vs. Parameter Recovery", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="")
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    fig.set_size_inches(preset["width_2col"], 3.35)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.18)
    qk.place_top_legend(fig, ncol=3, y=0.895, fontsize=9.0, top_margin=0.80)
    qk.export_figure(
        fig,
        FIG_DIR / "fig2",
        "fig2",
        overleaf_pdf=OVERLEAF_DIR / "fig2.pdf",
        source_csvs=[NOM_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Nominal reconstruction errors across 20 noise seeds for p0, p1, and held-out concentration.",
    )
    plt.close(fig)

if __name__ == "__main__":
    build_fig2(load_csv(NOM_CSV))
