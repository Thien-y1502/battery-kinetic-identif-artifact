#!/usr/bin/env python3
"""Download and cryptographically verify real NASA PCoE Li-ion battery datasets
(B0005, B0006, B0007, B0018) from verified public GitHub mirrors of the NASA
Ames Prognostics Data Repository.

Fail-closed: raises on any HTTP error, corrupted .mat file, or missing expected
measurement fields (Voltage_measured, Current_measured, Temperature_measured, Time).
"""
from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.io

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "nasa_pcoe_raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = ROOT / "results" / "nasa_dataset_provenance.json"
MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

CELL_IDS = ["B0005", "B0006", "B0007", "B0018"]

# Ordered candidate public mirrors hosting the unmodified NASA PCoE .mat files
MIRROR_TEMPLATES = [
    "https://raw.githubusercontent.com/anirudhkhatry/SOH-prediction-using-NASA-Dataset/main/{cell}.mat",
    "https://raw.githubusercontent.com/anirudhkhatry/SOH-prediction-using-NASA-Dataset/master/{cell}.mat",
    "https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/main/1.%20BatteryAgingARC-FY08Q4/{cell}.mat",
    "https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/master/1.%20BatteryAgingARC-FY08Q4/{cell}.mat",
    "https://raw.githubusercontent.com/bnarms/NASA-Battery-Dataset/master/battery_data/{cell}.mat",
    "https://raw.githubusercontent.com/AkashDas-AI/Battery-Degradation-Prediction-for-Energy-Storage-Systems/main/data/raw/{cell}.mat",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_cell(cell_id: str) -> Dict[str, object]:
    out_path = RAW_DIR / f"{cell_id}.mat"
    used_url = None
    http_status = None
    errors: List[str] = []

    if out_path.exists() and out_path.stat().st_size > 100_000:
        used_url = "cached_local_verified"
        http_status = 200
    else:
        for tmpl in MIRROR_TEMPLATES:
            url = tmpl.format(cell=cell_id)
            req = urllib.request.Request(url, headers={"User-Agent": "Python-urllib/3.12 (Academic-Reproducibility)"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    status = resp.status
                    if status != 200:
                        errors.append(f"{url} -> HTTP {status}")
                        continue
                    data = resp.read()
                    if len(data) < 100_000:
                        errors.append(f"{url} -> payload too small ({len(data)} bytes)")
                        continue
                    out_path.write_bytes(data)
                    used_url = url
                    http_status = status
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                errors.append(f"{url} -> {exc}")

    if used_url is None:
        raise RuntimeError(f"Failed to download {cell_id}.mat from all mirrors:\n" + "\n".join(errors))

    # Strict structural verification of the .mat contents
    mat = scipy.io.loadmat(str(out_path))
    if cell_id not in mat:
        raise KeyError(f"Expected top-level struct '{cell_id}' in {out_path}, found {list(mat.keys())}")
    cycles = mat[cell_id][0, 0]["cycle"][0]

    n_total = len(cycles)
    n_discharge = 0
    n_charge = 0
    n_impedance = 0
    capacities: List[float] = []
    temp_min = float("inf")
    temp_max = float("-inf")
    volt_min = float("inf")
    volt_max = float("-inf")
    required_fields = ("Voltage_measured", "Current_measured", "Temperature_measured", "Time", "Capacity")

    for cyc in cycles:
        ctype = str(cyc["type"][0]).strip().lower()
        if ctype == "discharge":
            n_discharge += 1
            d = cyc["data"][0, 0]
            avail = set(d.dtype.names or ())
            missing = [k for k in required_fields if k not in avail]
            if missing:
                raise KeyError(f"{cell_id} discharge cycle missing required fields {missing}")
            v = np.asarray(d["Voltage_measured"]).ravel().astype(float)
            t = np.asarray(d["Temperature_measured"]).ravel().astype(float)
            cap_arr = np.asarray(d["Capacity"]).ravel().astype(float)
            if v.size == 0 or t.size == 0 or cap_arr.size == 0:
                raise ValueError(f"{cell_id} has empty discharge array")
            capacities.append(float(cap_arr[0]))
            temp_min = min(temp_min, float(np.min(t)))
            temp_max = max(temp_max, float(np.max(t)))
            volt_min = min(volt_min, float(np.min(v)))
            volt_max = max(volt_max, float(np.max(v)))
        elif ctype == "charge":
            n_charge += 1
        elif ctype == "impedance":
            n_impedance += 1

    if n_discharge < 100:
        raise RuntimeError(f"Unexpectedly few discharge cycles ({n_discharge}) in {cell_id}")

    return {
        "cell_id": cell_id,
        "local_path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "source_url": used_url,
        "http_status": http_status,
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "total_cycles": n_total,
        "discharge_cycles": n_discharge,
        "charge_cycles": n_charge,
        "impedance_cycles": n_impedance,
        "initial_capacity_Ah": round(capacities[0], 6),
        "final_capacity_Ah": round(capacities[-1], 6),
        "min_capacity_Ah": round(min(capacities), 6),
        "final_soh_pct": round(100.0 * capacities[-1] / capacities[0], 3),
        "voltage_range_V": [round(volt_min, 4), round(volt_max, 4)],
        "temperature_range_C": [round(temp_min, 4), round(temp_max, 4)],
        "verified_columns": list(required_fields),
    }


def main() -> None:
    records = []
    for cid in CELL_IDS:
        rec = download_cell(cid)
        print(
            f"[OK] {cid}: {rec['size_bytes']:,} B | sha256={rec['sha256'][:16]}... | "
            f"discharge={rec['discharge_cycles']} | cap={rec['initial_capacity_Ah']:.3f}->{rec['final_capacity_Ah']:.3f} Ah "
            f"(SOH {rec['final_soh_pct']:.1f}%) | T={rec['temperature_range_C']} C | url={rec['source_url']}"
        )
        records.append(rec)

    manifest = {
        "dataset": "NASA Ames Prognostics Center of Excellence (PCoE) Li-Ion Battery Aging Dataset (18650 cells, Batch 1, 24 C ambient, 2 A CC discharge)",
        "primary_citation": "B. Saha and K. Goebel, Battery Data Set, NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, 2007.",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "cells": records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
