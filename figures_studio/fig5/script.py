"""Standalone V2 figure script for 36_J57_Battery_Kinetic_Identif/fig5."""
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


def build_fig5(grid_rows: List[Dict[str, str]]) -> None:
    preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(preset["width_2col"], 3.25), gridspec_kw={"wspace": 0.30, "width_ratios": [1.18, 1.0]}
    )

    p0_vals = sorted({float(r["p0"]) for r in grid_rows})
    p1_vals = sorted({float(r["p1"]) for r in grid_rows})
    mat = np.zeros((len(p1_vals), len(p0_vals)), dtype=float)
    by_coord = {(float(r["p0"]), float(r["p1"])): r for r in grid_rows}
    for iy, yv in enumerate(p1_vals):
        for ix, xv in enumerate(p0_vals):
            mat[iy, ix] = float(by_coord[(xv, yv)]["sigma_min"])

    im = ax_a.imshow(mat * 1e3, origin="lower", cmap="viridis", aspect="auto", vmin=0.2, vmax=4.2)
    cbar = fig.colorbar(im, ax=ax_a, pad=0.03)
    cbar.set_label(r"$\sigma_{\min}(S) \times 10^3$", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.5)

    for iy, yv in enumerate(p1_vals):
        for ix, xv in enumerate(p0_vals):
            val = mat[iy, ix] * 1e3
            txt_col = "white" if val < 2.6 else qk.OI["black"]
            ax_a.text(ix, iy, f"{val:.2f}", ha="center", va="center", fontsize=8.5, color=txt_col, fontweight="bold")

    ax_a.set_xticks(range(len(p0_vals)))
    ax_a.set_xticklabels([f"{v:.2f}" for v in p0_vals], fontsize=8.8)
    ax_a.set_yticks(range(len(p1_vals)))
    ax_a.set_yticklabels([f"{v:.2f}" for v in p1_vals], fontsize=8.8)
    ax_a.set_xlabel(r"Kinetic amplitude $p_0$", fontsize=9.5)
    ax_a.set_ylabel(r"Spatial gradient $p_1$", fontsize=9.5)
    ax_a.set_title(r"(a) Two-Channel Rank-2 $\sigma_{\min}(S)$ Grid ($n = 25$)", fontsize=10.0, pad=7)

    # Panel (b): Branch admissibility range [min c, max c] vs p1 across p0 slices
    slice_colors = [qk.OI["blue"], qk.OI["sky"], qk.OI["green"], qk.OI["orange"], qk.OI["vermilion"]]
    slice_markers = ["o", "s", "^", "D", "v"]
    for xv, col, mkr in zip(p0_vals, slice_colors, slice_markers):
        max_cs = [float(by_coord[(xv, yv)]["max_c"]) for yv in p1_vals]
        ax_b.plot(p1_vals, max_cs, color=col, marker=mkr, markersize=5.2, linewidth=1.35, label=f"$p_0={xv:.2f}$")

    ax_b.axhline(1.288, color=qk.OI["slate"], linestyle=":", linewidth=1.1, label=r"$\min_x c = 1.288$")
    ax_b.text(0.10, 1.305, r"All states satisfy $c(x) < (\gamma\lambda)^{-1} = 50$", ha="center", va="bottom", fontsize=8.5, color=qk.OI["black"])

    ax_b.set_xlabel(r"Spatial gradient $p_1$", fontsize=9.5)
    ax_b.set_ylabel(r"Peak slab concentration $\max_x c$", fontsize=9.5)
    ax_b.set_xticks(p1_vals)
    ax_b.set_xticklabels([f"{v:.2f}" for v in p1_vals], fontsize=8.6)
    ax_b.set_ylim(1.22, 2.25)
    ax_b.set_title("(b) Branch Concentration Admissibility", fontsize=10.0, pad=7)
    qk.style_axes(ax_b, grid="major")

    fig.set_size_inches(preset["width_2col"], 3.50)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.17)
    qk.place_top_legend(fig, ncol=3, y=0.865, fontsize=9.0, top_margin=0.76)
    qk.export_figure(
        fig,
        FIG_DIR / "fig5",
        "fig5",
        overleaf_pdf=OVERLEAF_DIR / "fig5.pdf",
        source_csvs=[GRID_CSV],
        preset="ieee_journal",
        dpi=600,
        notes="Complete 25-point sensitivity grid sigma_min(S) and branch-admissible concentration excursion below c < 50.",
    )
    plt.close(fig)

if __name__ == "__main__":
    build_fig5(load_csv(GRID_CSV))
