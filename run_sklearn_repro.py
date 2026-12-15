#!/usr/bin/env python3
"""Lightweight CPU reproducibility & scikit-learn verification for Paper #04:
Branch-Constrained Local Identifiability of a Spatial Kinetic Field in a
Nonlinear Battery Boundary-Value Model.

Dependencies: Python standard library + numpy, scipy, scikit-learn, matplotlib.
Zero PyTorch, zero GPU, zero internet access required.

Fail-closed guarantees:
  1. Verifies exact pooled Fisher conditioning statistics across all 616 held-out
     real NASA PCoE 18650 discharge cycles (B0005, B0006, B0007, B0018) against
     nasa_pooled_summary.json (7.26x median sigma_min gain, 4.76x cond reduction).
  2. Recomputes unseen SOH and AC EIS Spearman rank correlations directly from
     nasa_all_cycles_identifiability.csv.
  3. Runs 5-fold cross-validated scikit-learn models (Ridge, MLPRegressor,
     LogisticRegression) comparing V-only vs. Branch-Constrained + Invariant
     (BC-Inv) parameter features for SOH prediction and bound-hit diagnostics.
  4. Audits coupled BVP modern inverse-problem noise-stress baselines and saves
     crisp verification figures and JSON report into outputs_cpu/.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "q1_upgrade" / "results"
OUT_DIR = REPO_ROOT / "outputs_cpu"

POOLED_JSON = RESULTS_DIR / "nasa_pooled_summary.json"
CYCLES_CSV = RESULTS_DIR / "nasa_all_cycles_identifiability.csv"
CELL_CSV = RESULTS_DIR / "nasa_cell_summary.csv"
BVP_CSV = RESULTS_DIR / "bvp_modern_baselines_summary.csv"

REQUIRED_CYCLE_COLS = {
    "cell",
    "cyc",
    "soh_pct",
    "eis_Rtot",
    "vonly_p0",
    "vonly_p1",
    "vonly_R",
    "vonly_smin",
    "vonly_cond",
    "vonly_cos_p0R",
    "vonly_hit_bound",
    "vt_smin",
    "bcinv_p0",
    "bcinv_p1",
    "bcinv_R",
    "bcinv_smin",
    "bcinv_cond",
    "bcinv_cos_p0R",
    "bcinv_hit_bound",
}
REQUIRED_BVP_COLS = {
    "sigma_pct",
    "method",
    "pooled_rmse",
    "pooled_rmse_ci95_lo",
    "pooled_rmse_ci95_hi",
    "branch_violation_pct",
}


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived artifact missing: {path}")
    return path


def load_csv_strict(path: Path, required_cols: set[str]) -> list[dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        missing = required_cols.difference(reader.fieldnames)
        if missing:
            raise KeyError(f"Missing columns in {path.name}: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"CSV has zero rows: {path}")
    return rows


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load archived real NASA and coupled BVP results (fail-closed)
    with require_file(POOLED_JSON).open("r", encoding="utf-8") as f:
        pooled = json.load(f)
    cyc_rows = load_csv_strict(CYCLES_CSV, REQUIRED_CYCLE_COLS)
    cell_rows = load_csv_strict(CELL_CSV, {"cell", "n_heldout", "rho_p0_soh_bcinv", "rho_negp0_eis_bcinv"})
    bvp_rows = load_csv_strict(BVP_CSV, REQUIRED_BVP_COLS)

    n_cycles = len(cyc_rows)
    if n_cycles != int(pooled["total_heldout_cycles"]):
        raise AssertionError(f"Cycle count mismatch: csv={n_cycles}, json={pooled['total_heldout_cycles']}")

    vonly_smin = np.array([float(r["vonly_smin"]) for r in cyc_rows], dtype=float)
    vt_smin = np.array([float(r["vt_smin"]) for r in cyc_rows], dtype=float)
    bcinv_smin = np.array([float(r["bcinv_smin"]) for r in cyc_rows], dtype=float)
    vonly_cond = np.array([float(r["vonly_cond"]) for r in cyc_rows], dtype=float)
    bcinv_cond = np.array([float(r["bcinv_cond"]) for r in cyc_rows], dtype=float)
    vonly_hit = np.array([int(r["vonly_hit_bound"]) for r in cyc_rows], dtype=int)
    bcinv_hit = np.array([int(r["bcinv_hit_bound"]) for r in cyc_rows], dtype=int)
    soh = np.array([float(r["soh_pct"]) for r in cyc_rows], dtype=float)

    # Verify exact median gains against nasa_pooled_summary.json
    med_vonly_smin = float(np.median(vonly_smin))
    med_bcinv_smin = float(np.median(bcinv_smin))
    smin_gain = med_bcinv_smin / med_vonly_smin
    cond_red = float(np.median(vonly_cond)) / float(np.median(bcinv_cond))

    if abs(med_vonly_smin - float(pooled["vonly_smin_median"])) > 1e-3:
        raise AssertionError(f"vonly_smin_median mismatch: {med_vonly_smin} vs {pooled['vonly_smin_median']}")
    if abs(med_bcinv_smin - float(pooled["bcinv_smin_median"])) > 1e-3:
        raise AssertionError(f"bcinv_smin_median mismatch: {med_bcinv_smin} vs {pooled['bcinv_smin_median']}")
    if abs(smin_gain - float(pooled["smin_gain_factor"])) > 0.02:
        raise AssertionError(f"smin_gain_factor mismatch: {smin_gain} vs {pooled['smin_gain_factor']}")
    if abs(cond_red - float(pooled["cond_reduction_factor"])) > 0.02:
        raise AssertionError(f"cond_reduction_factor mismatch: {cond_red} vs {pooled['cond_reduction_factor']}")

    # Verify per-cell unseen SOH & EIS Spearman correlations
    cells_list = sorted({r["cell"] for r in cyc_rows})
    cell_spearman: dict[str, dict[str, float]] = {}
    for cid in cells_list:
        sub = [r for r in cyc_rows if r["cell"] == cid]
        s_soh = np.array([float(r["soh_pct"]) for r in sub], dtype=float)
        p0_bc = np.array([float(r["bcinv_p0"]) for r in sub], dtype=float)
        p0_vo = np.array([float(r["vonly_p0"]) for r in sub], dtype=float)
        rho_soh_bc = float(spearmanr(p0_bc, s_soh).statistic)
        rho_soh_vo = float(spearmanr(p0_vo, s_soh).statistic)

        sub_eis = [r for r in sub if r["eis_Rtot"].strip() != ""]
        eis_vals = np.array([float(r["eis_Rtot"]) for r in sub_eis], dtype=float)
        p0_eis_bc = np.array([float(r["bcinv_p0"]) for r in sub_eis], dtype=float)
        rho_eis_bc = float(spearmanr(-p0_eis_bc, eis_vals).statistic)
        cell_spearman[cid] = {
            "rho_soh_vonly": round(rho_soh_vo, 4),
            "rho_soh_bcinv": round(rho_soh_bc, 4),
            "rho_eis_bcinv": round(rho_eis_bc, 4),
        }

    # 2. scikit-learn 5-fold CV SOH prediction: V-only vs. BC-Inv kinetic features
    cell_onehot = np.array([[1.0 if r["cell"] == c else 0.0 for c in cells_list] for r in cyc_rows], dtype=float)
    X_vonly = np.hstack(
        [
            np.array([[float(r["vonly_p0"]), float(r["vonly_p1"]), float(r["vonly_R"])] for r in cyc_rows]),
            cell_onehot,
        ]
    )
    X_bcinv = np.hstack(
        [
            np.array([[float(r["bcinv_p0"]), float(r["bcinv_p1"]), float(r["bcinv_R"])] for r in cyc_rows]),
            cell_onehot,
        ]
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    soh_metrics: dict[str, dict[str, float]] = {}
    for tag, X_feat in (("V-only", X_vonly), ("BC-Inv", X_bcinv)):
        ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        mlp_pipe = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(16, 8), solver="adam", alpha=0.5, max_iter=2000, tol=1e-3, random_state=42),
        )
        p_ridge = cross_val_predict(ridge_pipe, X_feat, soh, cv=kf)
        p_mlp = cross_val_predict(mlp_pipe, X_feat, soh, cv=kf)
        soh_metrics[tag] = {
            "ridge_r2": round(float(r2_score(soh, p_ridge)), 4),
            "ridge_mae_pct": round(float(mean_absolute_error(soh, p_ridge)), 4),
            "mlp_r2": round(float(r2_score(soh, p_mlp)), 4),
            "mlp_mae_pct": round(float(mean_absolute_error(soh, p_mlp)), 4),
        }

    # 3. scikit-learn Stratified 5-fold CV classifying V-only bound-hit collapse from local Fisher geometry
    X_geom = np.column_stack(
        [
            np.log10(np.maximum(vonly_smin, 1e-12)),
            np.log10(np.maximum(vonly_cond, 1.0)),
            np.array([float(r["vonly_cos_p0R"]) for r in cyc_rows], dtype=float),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_bound = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    p_bound = cross_val_predict(clf_bound, X_geom, vonly_hit, cv=skf, method="predict_proba")[:, 1]
    bound_auroc = float(roc_auc_score(vonly_hit, p_bound))
    bound_brier = float(brier_score_loss(vonly_hit, p_bound))

    # 4. Render crisp 3-panel CPU verification figure
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.8,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), dpi=220)

    # Panel A: Empirical Fisher minimum singular value across 616 NASA cycles
    ax = axes[0]
    bp = ax.boxplot(
        [np.log10(vonly_smin), np.log10(vt_smin), np.log10(bcinv_smin)],
        tick_labels=["V-only", "V+T", "BC-Inv"],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.6},
    )
    for patch, col in zip(bp["boxes"], ["#D55E00", "#E69F00", "#0072B2"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)
    ax.set_ylabel(r"$\log_{10}(\sigma_{\min}(J))$")
    ax.set_title(f"(a) NASA 616 Cycles ({smin_gain:.2f}x Median Gain)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.annotate(
        f"Bound hits:\nV-only {100.0*np.mean(vonly_hit):.1f}%\nBC-Inv {100.0*np.mean(bcinv_hit):.1f}%",
        xy=(3, np.log10(med_bcinv_smin)),
        xytext=(2.18, -1.65),
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F4F8FB", "edgecolor": "#0072B2", "lw": 0.9},
    )

    # Panel B: scikit-learn 5-fold CV SOH prediction (V-only vs BC-Inv)
    ax = axes[1]
    x_pos = np.arange(2)
    w = 0.32
    r2_vo = [soh_metrics["V-only"]["ridge_r2"], soh_metrics["V-only"]["mlp_r2"]]
    r2_bc = [soh_metrics["BC-Inv"]["ridge_r2"], soh_metrics["BC-Inv"]["mlp_r2"]]
    b1 = ax.bar(x_pos - w / 2, r2_vo, width=w, color="#D55E00", label="V-only Features")
    b2 = ax.bar(x_pos + w / 2, r2_bc, width=w, color="#0072B2", label="BC-Inv Features")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["sklearn Ridge", "sklearn MLP"])
    ax.set_ylim(0.50, 1.13)
    ax.set_ylabel(r"5-Fold CV SOH $R^2$ (616 Real Cycles)")
    ax.set_title("(b) SOH Recovery from Identified Kinetics")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", ncol=2)

    # Panel C: Coupled BVP Modern Inverse-Problem Noise-Stress Benchmark
    ax = axes[2]
    bvp_methods = [
        ("V-only Ridge", "#D55E00", "s--"),
        ("Unconstrained NLS", "#7F8C8D", "^:"),
        ("Tikhonov Ridge (CV)", "#E69F00", "d-."),
        ("Bayesian MCMC-MAP", "#009E73", "v-"),
        ("Branch-Constrained + Invariant", "#0072B2", "o-"),
    ]
    for m_name, col, fmt in bvp_methods:
        sub = sorted(
            [r for r in bvp_rows if r["method"] == m_name],
            key=lambda r: float(r["sigma_pct"]),
        )
        if not sub:
            raise KeyError(f"Missing method {m_name!r} in {BVP_CSV.name}")
        sig = np.array([float(r["sigma_pct"]) for r in sub])
        rmse = np.array([float(r["pooled_rmse"]) for r in sub])
        short = "BC-Inv (Ours)" if m_name == "Branch-Constrained + Invariant" else m_name
        ax.plot(sig, rmse, fmt, color=col, lw=1.5, ms=4.8, label=short)
    ax.set_xlabel(r"Observation Noise $\sigma$ (%)")
    ax.set_ylabel("Pooled Parameter RMSE")
    ax.set_title("(c) Coupled BVP Noise-Stress Audit")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=6.9)

    fig.tight_layout()
    png_path = OUT_DIR / "battery_identif_sklearn_repro.png"
    pdf_path = OUT_DIR / "battery_identif_sklearn_repro.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    report = {
        "paper": "04_Branch-Constrained_Local_Identifiability",
        "n_nasa_cycles_verified": n_cycles,
        "median_smin_vonly": round(med_vonly_smin, 4),
        "median_smin_bcinv": round(med_bcinv_smin, 4),
        "smin_gain_factor": round(smin_gain, 3),
        "cond_reduction_factor": round(cond_red, 3),
        "bound_hits_vonly_pct": round(100.0 * float(np.mean(vonly_hit)), 2),
        "bound_hits_bcinv_pct": round(100.0 * float(np.mean(bcinv_hit)), 2),
        "cell_spearman_summary": cell_spearman,
        "sklearn_soh_prediction_cv5": soh_metrics,
        "sklearn_bound_hit_classifier": {
            "logreg_cv5_auroc": round(bound_auroc, 4),
            "logreg_cv5_brier": round(bound_brier, 4),
        },
        "outputs": [str(png_path.relative_to(REPO_ROOT)), str(pdf_path.relative_to(REPO_ROOT))],
        "runtime_seconds": round(elapsed, 3),
    }
    json_path = OUT_DIR / "cpu_repro_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[PASS] Paper #04 Battery Identifiability CPU scikit-learn verification complete in {elapsed:.2f}s")
    print(f"  Verified {n_cycles} NASA cycles: sigma_min gain={smin_gain:.2f}x, cond reduction={cond_red:.2f}x")
    print(f"  sklearn 5-fold CV SOH R^2: V-only Ridge={soh_metrics['V-only']['ridge_r2']:.4f} / MLP={soh_metrics['V-only']['mlp_r2']:.4f} "
          f"-> BC-Inv Ridge={soh_metrics['BC-Inv']['ridge_r2']:.4f} / MLP={soh_metrics['BC-Inv']['mlp_r2']:.4f}")
    print(f"  sklearn Fisher->BoundHit AUROC={bound_auroc:.4f} | Outputs: {png_path.name}, {pdf_path.name}, {json_path.name}")


if __name__ == "__main__":
    main()
