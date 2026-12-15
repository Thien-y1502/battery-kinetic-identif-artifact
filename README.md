# Branch-Constrained Local Identifiability of a Spatial Kinetic Field in a Nonlinear Battery Boundary-Value Model

**Public Reproducibility Code, Benchmark Data, Real NASA 18650 Aging Validation, and Publication Figure Artifact**

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

Verify the 616-cycle NASA PCoE Fisher conditioning gains (`7.26x` median $\sigma_{\min}$ gain, `4.76x` condition-number reduction), unseen SOH/EIS Spearman correlations, 5-fold cross-validated `scikit-learn` SOH recovery (`Ridge`, `MLPRegressor`) and bound-hit diagnostics (`LogisticRegression`), and coupled BVP noise-stress tables into `outputs_cpu/`:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

## Q1 Upgrade Artifact (`q1_upgrade/`)

The `q1_upgrade/` directory extends the original baseline artifact with two new empirical validation pillars and rebuilt full-width (`7.16 in`) 100% vector publication figures (`fig1.pdf`--`fig7.pdf`):

1. **Real NASA PCoE 18650 Lithium-Ion Battery Validation (`B0005`, `B0006`, `B0007`, `B0018` — 616 Held-Out Discharge Cycles):**
   - `q1_upgrade/code/download_nasa_battery_data.py` — Downloads the unmodified public NASA PCoE `.mat` cycling files and verifies cryptographic SHA-256 checksums (`q1_upgrade/results/nasa_dataset_provenance.json`).
   - `q1_upgrade/code/run_nasa_real_battery_identifiability.py` — Runs zero-leakage Cycles 1--5 thermal/OCV calibration, 616-cycle empirical Fisher singular-value and condition-number diagnostics (`7.26x` median $\sigma_{\min}$ gain, `4.76x` condition-number reduction), profile-likelihood ridge scanning (`B0005` Cycle 143), independent post-hoc unseen AC EIS validation ($\rho_S \in [0.735, 0.978]$) and SOH tracking ($\rho_S \in [0.970, 0.993]$), and non-circular real-cell noise-stress evaluation ($\sigma \in \{0.1\%, 0.5\%, 1.0\%, 2.0\%\}$, 120 paired trials/level).
2. **Modern Inverse-Problem Baselines & Noise-Stress Audit on the Coupled BVP:**
   - `q1_upgrade/code/run_bvp_modern_baselines.py` — Three-solver verification (20th-order Chebyshev pseudospectral Newton vs. SciPy `solve_bvp` collocation vs. DOP853 shooting; max state discrepancy `8.55e-13`, affine invariant residual `8.80e-13`) and paired Monte Carlo comparison of five estimators (`V-only Ridge`, `Unconstrained NLS`, `Tikhonov Ridge (CV)`, `Bayesian MCMC-MAP`, and `Branch-Constrained + Invariant`) across $\sigma \in \{0.1\%, 0.5\%, 1.0\%, 2.0\%\}$ (100 paired trials per noise level).
3. **Publication Vector Figure Studio & Integrity Manifest:**
   - `q1_upgrade/code/generate_all_figures.py` — Regenerates all seven 100% vector Type-42 STIX PDFs (`q1_upgrade/figures/fig1.pdf`--`fig7.pdf`, `imgs=0`).
   - `q1_upgrade/results/` — Complete verified CSV and JSON result tables for all baseline and upgraded benchmarks.
   - `q1_upgrade/SHA256SUMS.txt` — Cryptographic SHA-256 integrity manifest for every file under `q1_upgrade/`.

## Preserved Baseline Repository Structure (`v1.0.0`)

- `experiments/` — Original baseline 25-point sensitivity grid, 20-seed nominal, and 40-case OOD result tables.
- `reproducibility/` — Archived baseline figure generation scripts.
- `figures_studio/` — Archived baseline figure scripts and outputs.
- `requirements.txt` — Python dependencies (`numpy`, `scipy`, `pandas`, `matplotlib`, `pymupdf`).
- `SHA256SUMS.txt` — Cryptographic integrity manifest for baseline archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## Quick Reproduction (`q1_upgrade/`)

```bash
pip install -r requirements.txt
python q1_upgrade/code/download_nasa_battery_data.py
python q1_upgrade/code/run_nasa_real_battery_identifiability.py
python q1_upgrade/code/run_bvp_modern_baselines.py
python q1_upgrade/code/generate_all_figures.py
```

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, public-dataset provenance scripts, benchmark outputs, and figure-generation pipelines required to reproduce the manuscript results.
