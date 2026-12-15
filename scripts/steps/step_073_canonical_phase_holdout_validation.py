#!/usr/bin/env python3
"""STEP 073: CANONICAL PHASE-WEIGHTED TEMPORAL HOLDOUT VALIDATION

Corrects a weighting mismatch in the artifact-excluded closure validation.

Step 003 defines the primary phase statistic as SNR^2-weighted within each
epoch and uniform across independent epochs. The delay-dispersion weighting is
explicitly a secondary diagnostic. Step 070's artifact-excluded permutation
used that secondary delay-dispersion weighting, making the artifact-excluded
phase result look weaker than the canonical statistic justified by the
measurement model.

This step reruns the strict cross-epoch leg-permutation control using the
canonical phase aggregation, then applies a mechanically frozen temporal
calibration/holdout split. The split is chronological and uses no phase
outcomes. It is a retrospective internal holdout, not literal preregistration.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts/steps"))

from step_003_closure_delays_final import circular_mean_and_rbar
from step_055_leg_permutation_null import MIN_TRIPLETS_EPOCH, _permute_legs
from scripts.utils.parallel_workers import configure_blas_thread_env, worker_count

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "step_073_canonical_phase_holdout_validation.json"
RNG_SEED = 302437
FULL_N_PERM = 2000
SPLIT_N_PERM = 1000
HIGH_SNR_N_PERM = 500


def canonical_phase_aggregate(epoch_list):
    """Step 003 primary phase aggregation.

    Within an epoch, closure phases are SNR^2-weighted. Across epochs with at
    least MIN_TRIPLETS_EPOCH triplets, every epoch receives uniform weight.
    """
    psi_epoch = []
    for e in epoch_list:
        legs = e["legs"]
        snr = e["snr"]
        if len(legs) < MIN_TRIPLETS_EPOCH:
            continue
        psi = (legs[:, 0] + legs[:, 1] - legs[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        w = np.square(np.maximum(np.asarray(snr, dtype=float), 1e-6))
        ep_mean, _ = circular_mean_and_rbar(psi, w)
        psi_epoch.append(ep_mean)
    if not psi_epoch:
        return None
    psi_epoch = np.asarray(psi_epoch, dtype=float)
    weights = np.ones(len(psi_epoch), dtype=float)
    mean, rbar = circular_mean_and_rbar(psi_epoch, weights)
    return {
        "psi_mean": float(mean),
        "rbar": float(np.clip(rbar, 0.0, 1.0)),
        "n_epochs": int(len(psi_epoch)),
        "epoch_psi": psi_epoch,
    }


def summarize_real(epochs):
    agg = canonical_phase_aggregate(epochs)
    if agg is None:
        return None
    return {
        "psi_mean_rad": float(agg["psi_mean"]),
        "rbar": float(agg["rbar"]),
        "n_epochs": int(agg["n_epochs"]),
        "n_triplets": int(sum(len(e["legs"]) for e in epochs)),
    }


def _perm_worker(task):
    seed, nrep, epochs = task
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nrep):
        agg = canonical_phase_aggregate(_permute_legs(epochs, rng, "xepoch"))
        if agg is not None:
            vals.append(float(agg["rbar"]))
    return vals


def permutation_audit(epochs, real_rbar, n_perm, seed):
    configure_blas_thread_env()
    nworkers = max(1, min(worker_count(role="cpu_bound", reserve=2), n_perm))
    base = n_perm // nworkers
    extra = n_perm % nworkers
    tasks = [
        (seed + 1009 * w, base + (1 if w < extra else 0), epochs)
        for w in range(nworkers)
        if base + (1 if w < extra else 0) > 0
    ]
    t0 = time.perf_counter()
    if len(tasks) == 1:
        vals = _perm_worker(tasks[0])
    else:
        vals = []
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for part in ex.map(_perm_worker, tasks):
                vals.extend(part)
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    n_ge = int(np.sum(vals >= real_rbar))
    mu = float(np.mean(vals)) if len(vals) else 0.0
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {
        "n_perm": int(len(vals)),
        "null_rbar_mean": mu,
        "null_rbar_std": sd,
        "null_rbar_max": float(np.max(vals)) if len(vals) else None,
        "n_ge_real": n_ge,
        "p_ge_real_empirical": float((n_ge + 1) / (len(vals) + 1)) if len(vals) else 1.0,
        "z_parametric": float((real_rbar - mu) / sd) if sd > 0 else 0.0,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def circular_difference(a, b):
    return float(np.angle(np.exp(1j * (a - b))))


def load_cache():
    cache = RESULTS / "step_055_leg_phases_cache.npz"
    if not cache.exists():
        raise FileNotFoundError(f"required cache missing: {cache}")
    z = np.load(cache, allow_pickle=False)
    return z["legs"], z["snr"], z["geo_delta"], z["coords"], z["mjd"], z["idx"]


def shared_pixel_mask(coords):
    fD = coords[:, [1, 3, 5]].astype(float)
    tau = coords[:, [0, 2, 4]].astype(float)
    return (
        ((np.abs(tau[:, 0] - tau[:, 2]) < 1e-9) & (np.abs(fD[:, 0] - fD[:, 2]) < 1e-9))
        | ((np.abs(tau[:, 0] - tau[:, 1]) < 1e-9) & (np.abs(fD[:, 0] - fD[:, 1]) < 1e-9))
        | ((np.abs(tau[:, 1] - tau[:, 2]) < 1e-9) & (np.abs(fD[:, 1] - fD[:, 2]) < 1e-9))
    )


def build_epochs(legs, snr, gd, mjd_all, idx_all, mask):
    epochs = []
    for k, (i, j) in enumerate(idx_all):
        m = mask[i:j]
        if np.any(m):
            epochs.append(
                {
                    "legs": legs[i:j][m],
                    "snr": snr[i:j][m],
                    "geo_delta": gd[i:j][m],
                    "mjd": float(mjd_all[k]),
                }
            )
    return sorted(epochs, key=lambda e: e["mjd"])


def audit_subset(name, epochs, n_perm, seed):
    real = summarize_real(epochs)
    if real is None:
        return {"status": "insufficient_epochs"}
    perm = permutation_audit(epochs, real["rbar"], n_perm=n_perm, seed=seed)
    return {
        "status": "completed",
        "real": real,
        "permutation": perm,
    }


def main():
    t0 = time.perf_counter()
    legs, snr, gd, coords, mjd_all, idx_all = load_cache()
    shared = shared_pixel_mask(coords)
    primary_mask = ~shared

    step070_path = RESULTS / "step_070_topological_holonomy_synthesis.json"
    if step070_path.exists():
        s070 = json.loads(step070_path.read_text())
        snr_q75 = float(s070.get("artifact_excluded_subset_permutations", {}).get("mask_accounting", {}).get("snr_q75", np.quantile(snr, 0.75)))
    else:
        snr_q75 = float(np.quantile(snr, 0.75))

    epochs_primary = build_epochs(legs, snr, gd, mjd_all, idx_all, primary_mask)
    epochs_high = build_epochs(legs, snr, gd, mjd_all, idx_all, primary_mask & (snr >= snr_q75))

    qualifying = [e for e in epochs_primary if len(e["legs"]) >= MIN_TRIPLETS_EPOCH]

    # Chronological median-MJD 50/50 split (no phase outcomes used).
    median_mjd = float(np.median([e["mjd"] for e in qualifying]))
    calibration = [e for e in qualifying if e["mjd"] <= median_mjd]
    holdout = [e for e in qualifying if e["mjd"] > median_mjd]

    results = {
        "full_artifact_excluded_canonical": audit_subset(
            "full_artifact_excluded_canonical", epochs_primary, FULL_N_PERM, RNG_SEED
        ),
        "temporal_calibration_first_half": audit_subset(
            "temporal_calibration_first_half", calibration, SPLIT_N_PERM, RNG_SEED + 10000
        ),
        "temporal_holdout_second_half": audit_subset(
            "temporal_holdout_second_half", holdout, SPLIT_N_PERM, RNG_SEED + 20000
        ),
        "high_snr_frozen_threshold_sensitivity": audit_subset(
            "high_snr_frozen_threshold_sensitivity", epochs_high, HIGH_SNR_N_PERM, RNG_SEED + 30000
        ),
    }

    cal_real = results["temporal_calibration_first_half"]["real"]
    hold_real = results["temporal_holdout_second_half"]["real"]
    dpsi = circular_difference(hold_real["psi_mean_rad"], cal_real["psi_mean_rad"])

    gates = {
        "full_canonical_permutation_strong": bool(
            results["full_artifact_excluded_canonical"]["permutation"]["p_ge_real_empirical"] <= 0.001
            and results["full_artifact_excluded_canonical"]["permutation"]["z_parametric"] >= 4.0
        ),
        "calibration_temporal_permutation_present": bool(
            results["temporal_calibration_first_half"]["permutation"]["p_ge_real_empirical"] <= 0.05
            and results["temporal_calibration_first_half"]["permutation"]["z_parametric"] >= 2.0
        ),
        "holdout_temporal_permutation_strong": bool(
            results["temporal_holdout_second_half"]["permutation"]["p_ge_real_empirical"] <= 0.01
            and results["temporal_holdout_second_half"]["permutation"]["z_parametric"] >= 2.5
        ),
        "direction_consistent_within_90deg": bool(abs(dpsi) <= np.pi / 2.0),
        "high_snr_sensitivity_strong": bool(
            results["high_snr_frozen_threshold_sensitivity"]["permutation"]["p_ge_real_empirical"] <= 0.01
            and results["high_snr_frozen_threshold_sensitivity"]["permutation"]["z_parametric"] >= 3.0
        ),
    }
    n_pass = int(sum(gates.values()))

    out = {
        "step": 73,
        "title": "Canonical phase-weighted temporal holdout validation",
        "rng_seed": RNG_SEED,
        "primary_weighting": "triplet_snr_squared_within_epoch_uniform_across_epochs",
        "weighting_correction": {
            "step_003_canonical_rule": "SNR^2 within epoch; uniform across independent epochs",
            "step_070_artifact_excluded_rule": "delay-dispersion inverse-variance across epochs (secondary diagnostic, not the canonical phase weighting)",
            "why_it_matters": "delay-domain geometric scatter is not the phase-angle measurement error model and must not define the primary circular phase evidence",
        },
        "artifact_control": {
            "primary_mask": "exclude any triplet with two legs snapped to the same tau/fD pixel",
            "n_triplets_total": int(len(legs)),
            "n_shared_pixel_excluded": int(np.sum(shared)),
            "frozen_high_snr_threshold": snr_q75,
        },
        "temporal_split": {
            "method": "Chronological 50/50 split at median MJD of qualifying epochs; no phase outcomes used",
            "median_mjd": median_mjd,
            "calibration_n_epochs": len(calibration),
            "holdout_n_epochs": len(holdout),
            "calibration_mjd_range": [float(calibration[0]["mjd"]), float(calibration[-1]["mjd"])],
            "holdout_mjd_range": [float(holdout[0]["mjd"]), float(holdout[-1]["mjd"])],
            "holdout_minus_calibration_mean_rad": dpsi,
            "abs_direction_difference_rad": float(abs(dpsi)),
        },
        "results": results,
        "validation_gates": gates,
        "n_validation_gates_passed": n_pass,
        "n_validation_gates_total": len(gates),
        "temporal_holdout_supported": bool(n_pass == len(gates)),
        "runtime_seconds": float(time.perf_counter() - t0),
        "interpretation": "A mechanically frozen internal temporal holdout using the canonical phase statistic. It strengthens validation against weighting artifacts and outcome-specific subset selection, but it is retrospective and single-sightline; it is not literal preregistration or independent-archive replication.",
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "validation_gates": gates,
        "temporal_holdout_supported": out["temporal_holdout_supported"],
        "full": results["full_artifact_excluded_canonical"],
        "calibration": results["temporal_calibration_first_half"],
        "holdout": results["temporal_holdout_second_half"],
    }, indent=2))


if __name__ == "__main__":
    main()
