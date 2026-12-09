"""Standalone V2 figure script for 36_J57_Battery_Kinetic_Identif/fig6."""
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


def build_fig6(truth_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.25), gridspec_kw={"wspace": 0.28})

    settings = [0, 1, 2, 3]
    methods = [
        ("Nonlinear V-T", "Nonlinear (V, T)", qk.OI["blue"], "o", "-"),
        ("Local-linear V-T", "Local-linear (V, T)", qk.OI["orange"], "s", "--"),
        ("Voltage ridge", "Voltage ridge", qk.OI["green"], "^", ":"),
    ]
    by_tm = {(int(r["truth_setting"]), r["method"]): r for r in truth_rows}

    xa = np.arange(len(settings), dtype=float)
    w = 0.22
    step = 0.27
    for idx, (m_key, label, col, _mkr, _ls) in enumerate(methods):
        vals = [float(by_tm[(s, m_key)]["pooled_rmse"]) for s in settings]
        off = (idx - 1) * step
        bars = ax_a.bar(xa + off, vals, width=w, color=col, edgecolor="white", linewidth=0.8, label=label)
        for j_s, rect in enumerate(bars):
            h = rect.get_height()
            cx = rect.get_x() + rect.get_width() / 2
            if idx == 0 and j_s in (0, 1):
                y_lbl = h + 0.044
                ax_a.plot([cx, cx], [h + 0.004, y_lbl - 0.003], color=col, linewidth=0.85, alpha=0.85)
            elif idx == 0 and j_s == 3:
                y_lbl = h + 0.018
            else:
                y_lbl = h + 0.007
            ax_a.text(cx, y_lbl, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([f"Setting {s}\n(n = 10)" for s in settings], fontsize=8.8)
    ax_a.set_ylabel("Pooled parameter RMSE", fontsize=9.5)
    ax_a.set_ylim(0, 0.455)
    ax_a.set_title("(a) Pooled Error by Held-Out Truth Setting", fontsize=10.0, pad=7)
    qk.style_axes(ax_a, grid="")
    ax_a.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    # Panel (b): Coordinate breakdown across truth settings
    for m_key, label, col, mkr, ls in methods:
        p1_vals = [float(by_tm[(s, m_key)]["rmse_p1"]) for s in settings]
        p0_vals = [float(by_tm[(s, m_key)]["rmse_p0"]) for s in settings]
        ax_b.plot(xa, p1_vals, color=col, linestyle=ls, marker=mkr, markersize=5.8, linewidth=1.6, label=f"{label}: $p_1$")
        ax_b.plot(xa, p0_vals, color=col, linestyle=ls, marker=mkr, markersize=4.6, markerfacecolor="white", linewidth=1.05, alpha=0.88)

    ax_b.text(1.5, 0.118, "Open markers: $\\mathrm{RMSE}(p_0)$  |  Solid: $\\mathrm{RMSE}(p_1)$",
              ha="center", va="center", fontsize=8.5, color=qk.OI["black"],
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))

    ax_b.set_xticks(xa)
    ax_b.set_xticklabels([f"Setting {s}" for s in settings], fontsize=9.0)
    ax_b.set_ylabel(r"Coordinatewise parameter RMSE", fontsize=9.5)
    ax_b.set_ylim(0, 0.65)
    ax_b.set_title(r"(b) $p_1$ Dominance Across Truth Settings", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    fig.set_size_inches(preset["width_2col"], 3.40)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.18)
    qk.place_top_legend(fig, handles=handles_a, labels=labels_a, ncol=3, y=0.895, fontsize=9.0, top_margin=0.80)
    qk.export_figure(
        fig,
        FIG_DIR / "fig6",
        "fig6",
        overleaf_pdf=OVERLEAF_DIR / "fig6.pdf",
        source_csvs=[TRUTH_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Disaggregated OOD parameter recovery across the 4 held-out truth settings (10 noise seeds each).",
    )
    plt.close(fig)

if __name__ == "__main__":
    build_fig6(load_csv(TRUTH_CSV))
