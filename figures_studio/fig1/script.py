#!/usr/bin/env python3
"""Graphic-Rich Vector Figure 1 for 36_J57_Battery_Kinetic_Identif (near-1:1 IEEE 7.05 in canvas, >=8.2 pt)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
GRID_CSV = PAPER_DIR / "experiments" / "results" / "frozen_grid_25.csv"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig1.pdf"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.2,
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


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.15, r=0.07, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha,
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


def draw_shield_check(ax, cx, cy, s=0.22, fc=C_TEAL_BG, ec=C_TEAL, zorder=6):
    pts = [
        (cx, cy + s * 0.92), (cx + s * 0.78, cy + s * 0.56), (cx + s * 0.72, cy - s * 0.12),
        (cx, cy - s * 0.90), (cx - s * 0.72, cy - s * 0.12), (cx - s * 0.78, cy + s * 0.56),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.2, zorder=zorder))
    ax.plot(
        [cx - s * 0.28, cx - s * 0.05, cx + s * 0.34],
        [cy - s * 0.02, cy - s * 0.24, cy + s * 0.24],
        color=ec, lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=zorder + 0.2,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not GRID_CSV.exists():
        raise FileNotFoundError(f"Missing grid CSV: {GRID_CSV}")
    df = pd.read_csv(GRID_CSV)
    for col in ["p0", "p1", "sigma_min"]:
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Invalid column '{col}' in {GRID_CSV}")

    # Near-1:1 IEEE double-column canvas (7.00 x 4.25 in) -> scale ~ 0.98 => 8.4-9.8 pt printed!
    fig = plt.figure(figsize=(7.00, 4.25))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 7.00)
    ax.set_ylim(0, 4.25)
    ax.axis("off")

    # =========================================================================
    # TOP STRIP: Physical Battery Cell -> BVP -> Two-Channel Access -> Certificate
    # =========================================================================
    rbox(ax, 0.06, 2.08, 6.88, 2.10, fc=C_BG, ec=C_BLUE, lw=1.2, ls="--", r=0.09, zorder=1)
    ax.text(3.50, 4.02, "Coupled Concentration–Thermal Certificate Pipeline (25-Point Grid & 40-Case OOD)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_BLUE)

    # Box 1: Cell & Kinetics
    rbox(ax, 0.14, 2.20, 1.62, 1.66, fc="white", ec=C_BLUE, lw=1.15, r=0.07, zorder=3)
    ax.text(0.95, 3.72, "1. Cell & Kinetics", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=5)
    bx0, by0, bw, bh = 0.28, 2.86, 1.38, 0.66
    ax.add_patch(Rectangle((bx0, by0), bw * 0.34, bh, fc="#DBEAFE", ec=C_BLUE, lw=1.0, zorder=4))
    ax.add_patch(Rectangle((bx0 + bw * 0.34, by0), bw * 0.26, bh, fc="#F1F5F9", ec=C_SLATE, lw=0.85, ls="--", zorder=4))
    ax.add_patch(Rectangle((bx0 + bw * 0.60, by0), bw * 0.40, bh, fc="#DCFCE7", ec=C_TEAL, lw=1.0, zorder=4))
    ax.text(bx0 + bw * 0.17, by0 + bh * 0.72, "An.", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_BLUE, zorder=5)
    ax.text(bx0 + bw * 0.47, by0 + bh * 0.72, "Sep", ha="center", va="center", fontsize=8.2, color=C_SLATE, zorder=5)
    ax.text(bx0 + bw * 0.80, by0 + bh * 0.72, "Cath.", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_TEAL, zorder=5)
    px_s = bx0 + bw * 0.47
    ax.add_patch(Circle((px_s, by0 + bh * 0.38), 0.045, fc=C_ORANGE, ec="white", lw=0.7, zorder=6))
    ax.text(px_s, by0 + bh * 0.14, r"$\theta(x_s)$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_ORANGE, zorder=6)
    ax.text(bx0 - 0.02, by0 + bh * 0.28, r"$V$", ha="right", va="center", fontsize=8.5, fontweight="bold", color=C_BLUE, zorder=6)
    ax.text(0.95, 2.61, r"Field $p=(p_0,p_1)^\top$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(0.95, 2.36, r"$\beta=\mathrm{e}^{p_0+p_1(2x-1)}$", ha="center", va="center", fontsize=8.6, color=C_BLUE, fontweight="bold", zorder=5)

    # Box 2: Coupled Nonlinear BVP
    rbox(ax, 1.92, 2.20, 1.54, 1.66, fc="white", ec=C_BLUE, lw=1.15, r=0.07, zorder=3)
    ax.text(2.69, 3.72, "2. Nonlinear BVP", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=5)
    cx0, cy0, cw, ch = 2.02, 2.82, 1.34, 0.72
    rbox(ax, cx0, cy0, cw, ch, fc=C_BG, ec="#94A3B8", lw=0.85, r=0.04, zorder=4)
    xx = np.linspace(0, 1, 50)
    c_prof = cy0 + 0.11 + 0.46 * (1.0 - 0.55 * np.sin(0.5 * np.pi * xx))
    t_prof = cy0 + 0.12 + 0.42 * np.sin(0.82 * np.pi * xx)
    ax.plot(cx0 + 0.06 + (cw - 0.12) * xx, c_prof, color=C_BLUE, lw=1.6, zorder=5)
    ax.plot(cx0 + 0.06 + (cw - 0.12) * xx, t_prof, color=C_ORANGE, lw=1.5, ls="--", zorder=5)
    ax.text(cx0 + cw * 0.24, cy0 + 0.55, r"$c(x)$", fontsize=8.5, fontweight="bold", color=C_BLUE, zorder=6)
    ax.text(cx0 + cw * 0.65, cy0 + 0.55, r"$\theta(x)$", fontsize=8.5, fontweight="bold", color=C_ORANGE, zorder=6)
    ax.text(2.69, 2.60, r"Collocation $[0,1]$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(2.69, 2.36, r"$c>0$, res. $\mathcal{F},\mathcal{B}$", ha="center", va="center", fontsize=8.5, color=C_SLATE, zorder=5)

    # Box 3: Two-Channel Access
    rbox(ax, 3.62, 2.20, 1.62, 1.66, fc="white", ec=C_BLUE, lw=1.15, r=0.07, zorder=3)
    ax.text(4.43, 3.72, "3. Two-Channel Map", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=5)
    rbox(ax, 3.71, 2.86, 1.44, 0.68, fc=C_BLUE_BG, ec=C_BLUE, lw=0.95, r=0.05, zorder=4)
    ax.text(4.43, 3.33, r"$G_2=[V,\,\theta(x_s)]^\top$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_BLUE, zorder=5)
    ax.text(4.43, 3.04, r"$S = D_p G_2 \in \mathbb{R}^{2\times 2}$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(4.43, 2.61, r"Terminal $V$ + $\theta(x_s)$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(4.43, 2.36, "Breaks 1D null space", ha="center", va="center", fontsize=8.5, color=C_SLATE, zorder=5)

    # Box 4: Branch Certificate
    rbox(ax, 5.40, 2.20, 1.46, 1.66, fc="white", ec=C_TEAL, lw=1.2, r=0.07, zorder=3)
    ax.text(6.13, 3.72, "4. Certificate", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL, zorder=5)
    draw_shield_check(ax, 6.13, 3.22, s=0.25, fc=C_TEAL_BG, ec=C_TEAL, zorder=5)
    ax.text(6.13, 2.68, r"$\mathrm{rank}(S)=2$", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_INK, zorder=5)
    ax.text(6.13, 2.38, r"$\sigma_{\min}>0,\ c<(\gamma\lambda)^{-1}$", ha="center", va="center", fontsize=8.4, color=C_SLATE, zorder=5)

    ortho_arrow(ax, [(1.76, 3.03), (1.92, 3.03)], color=C_INK, lw=1.35)
    ortho_arrow(ax, [(3.46, 3.03), (3.62, 3.03)], color=C_INK, lw=1.35)
    ortho_arrow(ax, [(5.24, 3.03), (5.40, 3.03)], color=C_INK, lw=1.35)

    # =========================================================================
    # BOTTOM STRIP: Shooting Check + Affine Invariant + Plotted Grid Sensitivity
    # =========================================================================
    rbox(ax, 0.10, 0.08, 1.88, 1.62, fc=C_TEAL_BG, ec=C_TEAL, lw=1.15, r=0.07, zorder=3)
    ax.text(1.04, 1.48, "Shooting Cross-Check", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(1.04, 1.12, "Max state discrepancy:", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(1.04, 0.76, r"$4.45 \times 10^{-10}$", ha="center", va="center", fontsize=10.6, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(1.04, 0.34, "Numerical check\n(not new data)", ha="center", va="center", fontsize=8.4, color=C_SLATE, zorder=5)

    rbox(ax, 2.14, 0.08, 2.02, 1.62, fc=C_GOLD_BG, ec=C_GOLD, lw=1.15, r=0.07, zorder=3)
    ax.text(3.15, 1.48, "Affine State Invariant", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_GOLD, zorder=5)
    ax.text(3.15, 1.08, r"$w = \theta + (\mathrm{Br}/\kappa)\,c$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_INK, zorder=5)
    ax.text(3.15, 0.72, r"$w'' = 0$ exact diagnostic", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(3.15, 0.34, r"Admissibility: $c < 50$", ha="center", va="center", fontsize=8.7, color=C_GOLD, fontweight="bold", zorder=5)

    # Right Inset Plot
    rbox(ax, 4.32, 0.08, 2.58, 1.62, fc="white", ec=C_BLUE, lw=1.15, r=0.07, zorder=3)
    ax_s = fig.add_axes([0.690, 0.112, 0.278, 0.228])
    ax_s.set_facecolor("white")
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.grid(True, linestyle=":", lw=0.6, alpha=0.45)

    for p0_val, col, ls, lbl in [
        (-0.4, C_BLUE, "-", r"$-0.4$"),
        (-0.2, C_TEAL, "--", r"$-0.2$"),
        (0.0, C_ORANGE, "-.", r"$0.0$"),
    ]:
        sub = df[np.isclose(df["p0"], p0_val)].sort_values("p1")
        if len(sub) != 5:
            raise ValueError(f"Expected 5 grid rows for p0={p0_val}, found {len(sub)}")
        ax_s.plot(sub["p1"], sub["sigma_min"] * 1e3, color=col, lw=1.6, ls=ls, marker="o", ms=3.5, label=lbl)

    ax_s.set_xlabel(r"Gradient $p_1$", fontsize=8.5, labelpad=1.5)
    ax_s.set_ylabel(r"$\sigma_{\min}\ [\times 10^{-3}]$", fontsize=8.5, labelpad=1.5)
    ax_s.set_title(r"25-Point Grid $\sigma_{\min}(S)$ ($p_0$)", fontsize=8.7, fontweight="bold", pad=3)
    ax_s.set_ylim(0.0, 5.45)
    ax_s.set_xticks([-0.4, 0.1, 0.6])
    ax_s.tick_params(labelsize=8.4)
    ax_s.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=True, edgecolor="#CBD5E1", handlelength=1.1, columnspacing=0.5, handletextpad=0.3, borderpad=0.18)

    # Orthogonal connectors between strips
    ortho_arrow(ax, [(1.04, 1.70), (1.04, 1.90), (2.69, 1.90), (2.69, 2.20)], color=C_TEAL, lw=1.35, ls="--")
    ax.text(1.86, 1.84, "Grid match", ha="center", va="bottom", fontsize=8.5, color=C_TEAL, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)
    ortho_arrow(ax, [(3.15, 1.70), (3.15, 1.90), (4.43, 1.90), (4.43, 2.20)], color=C_GOLD, lw=1.35)
    ax.text(3.79, 1.84, "Invariant", ha="center", va="bottom", fontsize=8.5, color=C_GOLD, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)
    ortho_arrow(ax, [(6.13, 1.70), (6.13, 2.20)], color=C_BLUE, lw=1.35)

    pdf_p = HERE / "fig1.pdf"
    svg_p = HERE / "fig1.svg"
    png_p = HERE / "fig1.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    OVERLEAF_PDF.write_bytes(pdf_p.read_bytes())

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_STIX_Vector_Script",
        "style_version": "V5_IEEE_Near1to1_7in_8ptPlus",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "source_script": "script.py",
        "source_csvs": [{"path": str(GRID_CSV.relative_to(PAPER_DIR)), "sha256": sha256_file(GRID_CSV)}],
        "outputs": {
            "pdf": {"file": pdf_p.name, "sha256": sha256_file(pdf_p)},
            "svg": {"file": svg_p.name, "sha256": sha256_file(svg_p)},
            "png": {"file": png_p.name, "sha256": sha256_file(png_p)},
        },
    }
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 36_J57 fig1 (V5 near-1:1 7in) cleanly.")


if __name__ == "__main__":
    main()
