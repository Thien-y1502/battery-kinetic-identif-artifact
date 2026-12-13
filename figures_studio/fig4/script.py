#!/usr/bin/env python3
"""Graphic-Rich Vector Figure 4 for 36_J57_Battery_Kinetic_Identif (near-1:1 IEEE 7.00 in canvas, >=8.2 pt, exact Prop 2 / Thm 2 & Prop 4)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
OOD_CSV = PAPER_DIR / "experiments" / "results" / "frozen_ood_pooled.csv"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig4.pdf"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
    }
)

C_INK = "#0F172A"
C_SLATE = "#334155"
C_BG = "#F8FAFC"
C_BLUE = "#0072B2"
C_BLUE_BG = "#EFF6FB"
C_TEAL = "#009E73"
C_TEAL_BG = "#EEF8F4"
C_ORANGE = "#D55E00"
C_ORANGE_BG = "#FDF2EB"
C_GOLD = "#B45309"
C_GOLD_BG = "#FEF3C7"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.15, r=0.07, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_INK, lw=1.35, ls="-", arrow=True, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        arr = FancyArrowPatch(
            pts[-2], pts[-1], arrowstyle="-|>,head_length=5.0,head_width=2.9",
            color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, mutation_scale=1.0, zorder=zorder + 0.2,
        )
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not OOD_CSV.exists():
        raise FileNotFoundError(f"Missing OOD pooled CSV: {OOD_CSV}")
    df_ood = pd.read_csv(OOD_CSV)
    ridge_row = df_ood[df_ood["method"] == "Voltage ridge"]
    nonlin_row = df_ood[df_ood["method"] == "Nonlinear V-T"]
    if len(ridge_row) != 1 or len(nonlin_row) != 1:
        raise ValueError("Expected single Voltage ridge and Nonlinear V-T rows in frozen_ood_pooled.csv")
    ridge_rmse = float(ridge_row["pooled_rmse"].iloc[0])
    nonlin_rmse = float(nonlin_row["pooled_rmse"].iloc[0])

    # Near-1:1 IEEE double-column canvas (7.00 x 4.20 in) -> scale ~ 0.98 => 8.4-9.5 pt printed!
    fig = plt.figure(figsize=(7.00, 4.20))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 7.00)
    ax.set_ylim(0, 4.20)
    ax.axis("off")

    # =========================================================================
    # TOP ROW: Underdetermined Regime (Proposition 2 — Scalar Voltage Only)
    # =========================================================================
    rbox(ax, 0.06, 2.34, 6.88, 1.78, fc=C_ORANGE_BG, ec=C_ORANGE, lw=1.2, ls="--", r=0.09, zorder=1)
    ax.text(3.50, 3.96, "Underdetermined Regime (Proposition 2): Scalar Voltage Cannot Invert Two Field Parameters",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_ORANGE)

    # Top-Left: Scalar Voltage G_V(p)
    rbox(ax, 0.16, 2.48, 1.84, 1.32, fc="white", ec=C_BLUE, lw=1.15, r=0.07, zorder=3)
    ax.text(1.08, 3.60, r"Scalar Voltage $G_V(p)$", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_INK, zorder=5)
    ax.text(1.08, 3.24, r"$D_p G_V \in \mathbb{R}^{1\times 2}$", ha="center", va="center", fontsize=9.2, color=C_BLUE, fontweight="bold", zorder=5)
    ax.text(1.08, 2.91, r"Single gradient $g^\top$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(1.08, 2.64, "1 scalar eq., 2 unknowns", ha="center", va="center", fontsize=8.4, color=C_SLATE, zorder=5)

    # Top-Center: Geometric Level-Set Contour Null-Space Plot
    rbox(ax, 2.22, 2.48, 2.60, 1.32, fc="white", ec=C_ORANGE, lw=1.2, r=0.07, zorder=3)
    ax.text(3.52, 3.60, r"Rank Obstruction ($\mathrm{rank}\leq 1$): Null Space", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_ORANGE, zorder=5)
    cx0, cy0, cw, ch = 2.32, 2.57, 1.24, 0.88
    rbox(ax, cx0, cy0, cw, ch, fc=C_BG, ec="#94A3B8", lw=0.85, r=0.04, zorder=4)
    tt = np.linspace(0, 1, 40)
    for offs in (-0.23, 0.0, 0.23):
        yy = cy0 + 0.44 + offs - 0.21 * (tt - 0.5) + 0.05 * (tt - 0.5) ** 2
        ax.plot(cx0 + 0.07 + (cw - 0.14) * tt, yy, color=C_BLUE, lw=1.5 if offs == 0 else 1.0, ls="-" if offs == 0 else ":", zorder=5)
    p_mid = (cx0 + cw * 0.46, cy0 + 0.44)
    ax.add_patch(Circle(p_mid, 0.042, fc=C_ORANGE, ec="white", lw=0.6, zorder=6))
    ax.add_patch(FancyArrowPatch(p_mid, (p_mid[0] + 0.34, p_mid[1] - 0.10), arrowstyle="-|>,head_length=4.8,head_width=2.8", mutation_scale=1.0, color=C_ORANGE, lw=1.6, zorder=6))
    ax.text(p_mid[0] - 0.14, p_mid[1] - 0.21, r"$g^\top\delta p=0$", fontsize=8.4, fontweight="bold", color=C_ORANGE,
            bbox=dict(fc=C_BG, ec="none", pad=0.5), zorder=6)
    ax.text(4.19, 3.24, r"Any $(p_0,p_1)$ on", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(4.19, 2.98, r"$V(p)=V_*$ gives", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(4.19, 2.71, "identical voltage", ha="center", va="center", fontsize=8.6, color=C_ORANGE, fontweight="bold", zorder=5)

    # Top-Right: Voltage-Only Ridge Prior Bias
    rbox(ax, 5.04, 2.48, 1.80, 1.32, fc="white", ec=C_GOLD, lw=1.15, r=0.07, zorder=3)
    ax.text(5.94, 3.60, "Voltage-Only Ridge", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_GOLD, zorder=5)
    ax.text(5.94, 3.24, r"Penalty $\lambda_{\mathrm{reg}} I$ picks", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(5.94, 2.95, "prior-biased point", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(5.94, 2.65, rf"OOD RMSE = ${ridge_rmse:.4f}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_ORANGE, zorder=5)

    ortho_arrow(ax, [(2.00, 3.14), (2.22, 3.14)], color=C_INK, lw=1.35)
    ortho_arrow(ax, [(4.82, 3.14), (5.04, 3.14)], color=C_INK, lw=1.35)

    # =========================================================================
    # BOTTOM ROW: Certified Regime (Theorem 2 & Proposition 4 — Rank 2)
    # =========================================================================
    rbox(ax, 0.06, 0.08, 6.88, 1.88, fc=C_TEAL_BG, ec=C_TEAL, lw=1.25, ls="--", r=0.09, zorder=1)
    ax.text(3.50, 0.24, r"Certified Regime (Theorem 2 & Proposition 4): Transverse Thermal Gradient Yields Local Rank Two for Fixed Bias",
            ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_TEAL)

    # Bottom-Left: Paired Access G_2(p) & Schur Complement
    rbox(ax, 0.16, 0.44, 1.84, 1.38, fc="white", ec=C_BLUE, lw=1.15, r=0.07, zorder=3)
    ax.text(1.08, 1.62, r"Paired Access $G_2(p)$", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_INK, zorder=5)
    ax.text(1.08, 1.30, r"Terminal $V$ & interior $\theta$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(1.08, 0.96, r"$D_p G_2 = \mathcal{H}_p - \mathcal{H}_u\mathcal{F}_u^{-1}\mathcal{F}_p$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_BLUE, zorder=5)
    ax.text(1.08, 0.63, r"Rows: $g^\top$ ($V$), $h^\top$ ($\theta$)", ha="center", va="center", fontsize=8.5, color=C_SLATE, zorder=5)

    # Bottom-Center: Transverse Contour Intersection Plot (Rank 2)
    rbox(ax, 2.22, 0.44, 2.60, 1.38, fc="white", ec=C_TEAL, lw=1.25, r=0.07, zorder=3)
    ax.text(3.52, 1.62, r"Local Invertibility ($\mathrm{rank}=2$): Transverse", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL, zorder=5)
    tx0, ty0, tw, th = 2.32, 0.54, 1.24, 0.92
    rbox(ax, tx0, ty0, tw, th, fc=C_BG, ec="#94A3B8", lw=0.85, r=0.04, zorder=4)
    v_y = ty0 + 0.46 - 0.30 * (tt - 0.5)
    t_y = ty0 + 0.46 + 0.32 * (tt - 0.5)
    ax.plot(tx0 + 0.08 + (tw - 0.16) * tt, v_y, color=C_BLUE, lw=1.7, zorder=5)
    ax.plot(tx0 + 0.08 + (tw - 0.16) * tt, t_y, color=C_TEAL, lw=1.7, zorder=5)
    ix, iy = tx0 + tw * 0.50, ty0 + 0.46
    ax.add_patch(Circle((ix, iy), 0.048, fc=C_TEAL, ec="white", lw=0.7, zorder=6))
    ax.text(tx0 + 0.10, ty0 + 0.69, r"$V=V_*$", fontsize=8.4, color=C_BLUE, fontweight="bold", zorder=6)
    ax.text(tx0 + 0.10, ty0 + 0.14, r"$\theta=\theta_*$", fontsize=8.4, color=C_TEAL, fontweight="bold", zorder=6)
    ax.text(4.19, 1.28, r"$\det S = g_0 h_1 - g_1 h_0 \neq 0$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(4.19, 0.97, r"Lipschitz $(s_* - \delta)^{-1}$", ha="center", va="center", fontsize=8.5, color=C_INK, zorder=5)
    ax.text(4.19, 0.65, rf"OOD RMSE = ${nonlin_rmse:.4f}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL, zorder=5)

    # Bottom-Right: Access Boundary (Calibration Bias)
    rbox(ax, 5.04, 0.44, 1.80, 1.38, fc="white", ec=C_GOLD, lw=1.15, r=0.07, zorder=3)
    ax.text(5.94, 1.62, r"Access Boundary ($\widetilde{G}$)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_GOLD, zorder=5)
    ax.text(5.94, 1.26, r"Unknown offset bias $b$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(5.94, 0.96, "restores rank loss unless", ha="center", va="center", fontsize=8.5, color=C_INK, zorder=5)
    ax.text(5.94, 0.65, r"calibrated ($\sigma_{\min}^{-1}$ noise)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_GOLD, zorder=5)

    # Orthogonal connectors
    ortho_arrow(ax, [(1.08, 2.48), (1.08, 1.82)], color=C_TEAL, lw=1.45)
    ax.text(1.18, 2.15, r"Add transverse $h^\top$", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_TEAL,
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)
    ortho_arrow(ax, [(2.00, 1.13), (2.22, 1.13)], color=C_INK, lw=1.35)
    ortho_arrow(ax, [(4.82, 1.13), (5.04, 1.13)], color=C_INK, lw=1.35)

    pdf_p = HERE / "fig4.pdf"
    svg_p = HERE / "fig4.svg"
    png_p = HERE / "fig4.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    OVERLEAF_PDF.write_bytes(pdf_p.read_bytes())

    prov = {
        "stem": "fig4",
        "renderer": "Matplotlib_STIX_Vector_Script",
        "style_version": "V5_IEEE_Near1to1_7in_8ptPlus_ExactProp2Prop4",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "source_script": "script.py",
        "source_csvs": [{"path": str(OOD_CSV.relative_to(PAPER_DIR)), "sha256": sha256_file(OOD_CSV)}],
        "outputs": {
            "pdf": {"file": pdf_p.name, "sha256": sha256_file(pdf_p)},
            "svg": {"file": svg_p.name, "sha256": sha256_file(svg_p)},
            "png": {"file": png_p.name, "sha256": sha256_file(png_p)},
        },
    }
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 36_J57 fig4 (V5 near-1:1 7in, exact Prop 2 & Prop 4) cleanly.")


if __name__ == "__main__":
    main()
