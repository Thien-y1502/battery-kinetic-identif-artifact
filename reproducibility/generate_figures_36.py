from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import q1_figure_kit as qk  # noqa: E402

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

    qk.ortho_callout(
        ax_a,
        "Near parity: 0.1845 vs 0.1838\n(no nonlinear advantage)",
        xy=(0.5, 0.184),
        xytext=(0.75, 0.345),
        color=qk.OI["ink"] if "ink" in qk.OI else qk.OI["black"],
        mode="vh",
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
    ax_b.set_ylim(0, 0.46)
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


def main() -> None:
    build_fig2(load_csv(NOM_CSV))
    build_fig3(load_csv(OOD_CSV))
    build_fig5(load_csv(GRID_CSV))
    build_fig6(load_csv(TRUTH_CSV))
    print("Generated fig2, fig3, fig5, fig6 for 36_J57 cleanly.")


if __name__ == "__main__":
    main()
