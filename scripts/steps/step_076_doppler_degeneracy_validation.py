#!/usr/bin/env python3
"""STEP 076: DOPPLER-DEGENERACY-STRATIFIED CANONICAL VALIDATION

Tests a geometry-independent artifact hypothesis in the reference-leg phase
closure evidence. Exact multiple-zero Doppler triplets are degenerate: two or
three cross-terms lie on the same central-Doppler axis and their measurement
windows/noise are not independent. They are therefore a pre-specified artifact
risk class, distinct from triplets with exactly one zero-Doppler reference leg.

This step keeps the canonical Step 003 phase aggregation fixed and reports all
geometry strata without selecting outcomes: no-zero/off-axis, exactly-one-zero
(combined and by zero leg), and multiple-zero/degenerate triplets. Strict
cross-epoch leg permutation is run for every stratum. The multiple-zero stratum
is diagnostic; it is neither hidden nor silently redefined away.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts/steps"))

from step_073_canonical_phase_holdout_validation import load_cache, shared_pixel_mask, build_epochs
from step_074_estimator_selection_stability import (
    canonical_phase_aggregate,
    permutation_audit,
    strict_pass,
    strong_pass,
)

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "step_076_doppler_degeneracy_validation.json"
RNG_SEED = 762026
DEFAULT_N_PERM = 500
MIN_TRIPLETS = 5


def summarize(epochs):
    agg = canonical_phase_aggregate(epochs, min_triplets=MIN_TRIPLETS)
    if agg is None:
        return None
    return {
        "psi_mean_rad": float(agg["psi_mean"]),
        "rbar": float(agg["rbar"]),
        "n_epochs": int(agg["n_epochs"]),
        "n_triplets_available": int(sum(len(e["legs"]) for e in epochs)),
        "distance_to_pi_rad": float(abs((abs(float(agg["psi_mean"])) - np.pi + np.pi) % (2 * np.pi) - np.pi)),
    }


def circdiff(a, b):
    return float(np.angle(np.exp(1j * (a - b))))


def main():
    t0 = time.perf_counter()
    n_perm = int(os.environ.get("STEP076_N_PERM", str(DEFAULT_N_PERM)))
    legs, snr, gd, coords, mjd_all, idx_all = load_cache()
    shared = shared_pixel_mask(coords)
    fD = coords[:, [1, 3, 5]].astype(float)
    zm = np.abs(fD) < 1e-6
    nz = np.sum(zm, axis=1)
    base = ~shared

    masks = {
        "offaxis_no_zero": base & (nz == 0),
        "single_zero_any": base & (nz == 1),
        "single_zero_fD01": base & (nz == 1) & zm[:, 0],
        "single_zero_fD12": base & (nz == 1) & zm[:, 1],
        "single_zero_fD02": base & (nz == 1) & zm[:, 2],
        "multi_zero_degenerate": base & (nz > 1),
    }

    rows = {}
    seed = RNG_SEED
    for name, mask in masks.items():
        epochs = build_epochs(legs, snr, gd, mjd_all, idx_all, mask)
        real = summarize(epochs)
        if real is None:
            rows[name] = {"status": "insufficient_epochs"}
            continue
        perm = permutation_audit(epochs, real["rbar"], n_perm=n_perm, seed=seed, min_triplets=MIN_TRIPLETS)
        row = {"status": "completed", "real": real, "permutation": perm}
        row["strict_pass"] = strict_pass({"status": "completed", "permutation": perm})
        row["strong_pass"] = strong_pass({"status": "completed", "permutation": perm})
        rows[name] = row
        seed += 10000

    combined = rows["single_zero_any"].get("real", {}).get("psi_mean_rad")
    for name, row in rows.items():
        if row.get("status") == "completed" and combined is not None:
            row["direction_difference_from_single_zero_rad"] = circdiff(row["real"]["psi_mean_rad"], combined)
            row["abs_direction_difference_from_single_zero_rad"] = abs(row["direction_difference_from_single_zero_rad"])

    single_types = [
        rows[k]
        for k in ("single_zero_fD01", "single_zero_fD12", "single_zero_fD02")
        if rows.get(k, {}).get("status") == "completed"
    ]
    max_single_type_diff = max(
        (r["abs_direction_difference_from_single_zero_rad"] for r in single_types),
        default=float("nan"),
    )
    multi_shift = rows["multi_zero_degenerate"].get("abs_direction_difference_from_single_zero_rad", float("nan"))

    gates = {
        "single_zero_combined_strong": strong_pass(rows["single_zero_any"]),
        "all_single_zero_leg_types_strict": all(strict_pass(r) for r in single_types),
        "single_zero_directions_within_90deg": bool(max_single_type_diff <= np.pi / 2.0),
        "multi_zero_degeneracy_quantified": bool(rows["multi_zero_degenerate"]["status"] == "completed"),
        "offaxis_power_diagnostic_quantified": bool(rows["offaxis_no_zero"]["status"] == "completed"),
        "multi_zero_direction_shifted_or_weak": bool(
            (not strict_pass(rows["multi_zero_degenerate"])) or multi_shift > np.pi / 4.0
        ),
    }
    n_pass = int(sum(gates.values()))

    out = {
        "step": 76,
        "title": "Doppler-degeneracy-stratified canonical phase validation",
        "rng_seed": RNG_SEED,
        "n_perm_per_configuration": n_perm,
        "artifact_control": {
            "shared_pixel_triplets_excluded": int(np.sum(shared)),
            "zero_doppler_definition": "exact cached grid equality, |fD| < 1e-6 mHz",
            "artifact_hypothesis": "multiple exact-zero cross-term legs are degenerate central-Doppler measurements with non-independent windows/noise",
        },
        "geometry_rows": rows,
        "degeneracy_summary": {
            "single_zero_psi_mean_rad": rows["single_zero_any"]["real"]["psi_mean_rad"],
            "single_zero_rbar": rows["single_zero_any"]["real"]["rbar"],
            "single_zero_distance_to_pi_rad": rows["single_zero_any"]["real"]["distance_to_pi_rad"],
            "multi_zero_psi_mean_rad": rows["multi_zero_degenerate"]["real"]["psi_mean_rad"],
            "multi_zero_rbar": rows["multi_zero_degenerate"]["real"]["rbar"],
            "multi_zero_direction_shift_from_single_zero_rad": multi_shift,
            "offaxis_psi_mean_rad": rows["offaxis_no_zero"]["real"]["psi_mean_rad"],
            "offaxis_rbar": rows["offaxis_no_zero"]["real"]["rbar"],
        },
        "validation_gates": gates,
        "n_validation_gates_passed": n_pass,
        "n_validation_gates_total": len(gates),
        "doppler_degeneracy_validation_supported": bool(n_pass == len(gates)),
        "runtime_seconds": float(time.perf_counter() - t0),
        "interpretation": (
            "Geometry-resolved validation of the reference-leg association. A strong exactly-one-zero "
            "stratum with a shifted or weak multiple-zero degenerate stratum supports the use of "
            "multiplicity-aware artifact control. This does not by itself prove exact pi quantization, "
            "physical origin, or independent replication."
        ),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "output": str(OUT),
        "validation_gates": gates,
        "doppler_degeneracy_validation_supported": out["doppler_degeneracy_validation_supported"],
        "degeneracy_summary": out["degeneracy_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
