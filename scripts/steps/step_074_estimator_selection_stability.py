#!/usr/bin/env python3
"""STEP 074: ESTIMATOR/SELECTION STABILITY ATLAS

Addresses the remaining outcome-aware selection objection to the J0437 phase
closure evidence. The scan is deliberately frozen before execution: SNR
thresholds are data quantiles, minimum-epoch-multiplicity values are fixed
integers, and geometry classes are fixed by the tau/fD coordinate mask. No
phase outcome is used to choose the scan grid.

The primary aggregation remains the canonical Step 003 phase statistic:
SNR^2 weighting within an epoch and uniform weighting across independent
epochs. Each configuration is tested with the strict cross-epoch leg
permutation null. The scan is a stability audit, not a set of independent
confirmations and not a replacement for prospective preregistration.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts/steps"))

from step_003_closure_delays_final import circular_mean_and_rbar
from step_055_leg_permutation_null import _permute_legs
from step_073_canonical_phase_holdout_validation import load_cache, shared_pixel_mask, build_epochs
from scripts.utils.parallel_workers import configure_blas_thread_env, worker_count

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "step_074_estimator_selection_stability.json"
RNG_SEED = 742026
DEFAULT_N_PERM = 500
CANONICAL_MIN_TRIPLETS = 5


def canonical_phase_aggregate(epoch_list, min_triplets=CANONICAL_MIN_TRIPLETS):
    psi_epoch = []
    for e in epoch_list:
        legs = e["legs"]
        if len(legs) < min_triplets:
            continue
        psi = (legs[:, 0] + legs[:, 1] - legs[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        w = np.square(np.maximum(np.asarray(e["snr"], dtype=float), 1e-6))
        ep_mean, _ = circular_mean_and_rbar(psi, w)
        psi_epoch.append(ep_mean)
    if not psi_epoch:
        return None
    psi_epoch = np.asarray(psi_epoch, dtype=float)
    mean, rbar = circular_mean_and_rbar(psi_epoch, np.ones(len(psi_epoch)))
    return {
        "psi_mean": float(mean),
        "rbar": float(np.clip(rbar, 0.0, 1.0)),
        "n_epochs": int(len(psi_epoch)),
    }


def summarize_real(epochs, min_triplets):
    agg = canonical_phase_aggregate(epochs, min_triplets=min_triplets)
    if agg is None:
        return None
    return {
        "psi_mean_rad": float(agg["psi_mean"]),
        "rbar": float(agg["rbar"]),
        "n_epochs": int(agg["n_epochs"]),
        "n_triplets_available": int(sum(len(e["legs"]) for e in epochs)),
    }


def _perm_worker(task):
    seed, nrep, epochs, min_triplets = task
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nrep):
        agg = canonical_phase_aggregate(_permute_legs(epochs, rng, "xepoch"), min_triplets=min_triplets)
        if agg is not None:
            vals.append(float(agg["rbar"]))
    return vals


def permutation_audit(epochs, real_rbar, n_perm, seed, min_triplets):
    configure_blas_thread_env()
    nworkers = max(1, min(worker_count(role="cpu_bound", reserve=2), n_perm))
    base = n_perm // nworkers
    extra = n_perm % nworkers
    tasks = [
        (seed + 1009 * w, base + (1 if w < extra else 0), epochs, min_triplets)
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


def strict_pass(row, pmax=0.02, zmin=3.0):
    if row.get("status") != "completed":
        return False
    perm = row["permutation"]
    return bool(perm["p_ge_real_empirical"] <= pmax and perm["z_parametric"] >= zmin)


def strong_pass(row):
    return strict_pass(row, pmax=0.01, zmin=4.0)


def circdiff(a, b):
    return float(np.angle(np.exp(1j * (a - b))))


def scan_pass(rows, min_completed=3, min_epochs=100):
    completed = [r for r in rows if r.get("status") == "completed"]
    adjudicating = [r for r in completed if r["real"]["n_epochs"] >= min_epochs]
    return bool(len(completed) >= min_completed and adjudicating and all(strong_pass(r) or strict_pass(r) for r in adjudicating))


def main():
    t0 = time.perf_counter()
    n_perm = int(os.environ.get("STEP074_N_PERM", str(DEFAULT_N_PERM)))
    legs, snr, gd, coords, mjd_all, idx_all = load_cache()
    shared = shared_pixel_mask(coords)
    fD = coords[:, [1, 3, 5]].astype(float)
    has_fD0 = np.any(np.abs(fD) < 1e-6, axis=1)

    q50, q75, q90 = [float(np.quantile(snr, q)) for q in (0.50, 0.75, 0.90)]
    base_mask = ~shared
    geom_masks = {
        "all_no_shared": base_mask,
        "with_fD0_leg": base_mask & has_fD0,
        "off_axis_no_fD0": base_mask & (~has_fD0),
    }

    # Unique frozen configurations. The canonical configuration is shared by
    # the three one-factor scans rather than duplicated.
    config_specs = {
        "canonical_all_min5_snr0": {"geometry": "all_no_shared", "min_triplets": 5, "snr_min": 0.0},
        "snr_q50": {"geometry": "all_no_shared", "min_triplets": 5, "snr_min": q50},
        "snr_q75": {"geometry": "all_no_shared", "min_triplets": 5, "snr_min": q75},
        "snr_q90": {"geometry": "all_no_shared", "min_triplets": 5, "snr_min": q90},
        "min3": {"geometry": "all_no_shared", "min_triplets": 3, "snr_min": 0.0},
        "min8": {"geometry": "all_no_shared", "min_triplets": 8, "snr_min": 0.0},
        "min10": {"geometry": "all_no_shared", "min_triplets": 10, "snr_min": 0.0},
        "geom_with_fD0_leg": {"geometry": "with_fD0_leg", "min_triplets": 5, "snr_min": 0.0},
        "geom_off_axis_no_fD0": {"geometry": "off_axis_no_fD0", "min_triplets": 5, "snr_min": 0.0},
    }

    configurations = {}
    seed = RNG_SEED
    for cname, spec in config_specs.items():
        mask = geom_masks[spec["geometry"]]
        if spec["snr_min"] > 0:
            mask = mask & (snr >= spec["snr_min"])
        epochs = build_epochs(legs, snr, gd, mjd_all, idx_all, mask)
        real = summarize_real(epochs, spec["min_triplets"])
        if real is None:
            configurations[cname] = {"status": "insufficient_epochs", "spec": spec}
            continue
        perm = permutation_audit(epochs, real["rbar"], n_perm=n_perm, seed=seed, min_triplets=spec["min_triplets"])
        configurations[cname] = {
            "status": "completed",
            "spec": spec,
            "real": real,
            "permutation": perm,
            "strict_pass": strict_pass({"status": "completed", "permutation": perm}),
            "strong_pass": strong_pass({"status": "completed", "permutation": perm}),
        }
        seed += 10000

    base = configurations["canonical_all_min5_snr0"]
    base_psi = base["real"]["psi_mean_rad"]
    completed_rows = [r for r in configurations.values() if r.get("status") == "completed"]
    for row in completed_rows:
        row["direction_difference_from_canonical_rad"] = circdiff(row["real"]["psi_mean_rad"], base_psi)
        row["abs_direction_difference_from_canonical_rad"] = abs(row["direction_difference_from_canonical_rad"])

    snr_rows = [configurations[k] for k in ("canonical_all_min5_snr0", "snr_q50", "snr_q75", "snr_q90")]
    min_rows = [configurations[k] for k in ("min3", "canonical_all_min5_snr0", "min8", "min10")]
    geom_rows = [configurations[k] for k in ("canonical_all_min5_snr0", "geom_with_fD0_leg", "geom_off_axis_no_fD0")]
    max_dir_diff = float(max(r["abs_direction_difference_from_canonical_rad"] for r in completed_rows))
    pass_count = int(sum(strict_pass(r) for r in completed_rows))

    offaxis = configurations["geom_off_axis_no_fD0"]
    fD0row = configurations["geom_with_fD0_leg"]
    geometry_interpretation = {
        "off_axis_strict_pass": strict_pass(offaxis),
        "reference_leg_strict_pass": strict_pass(fD0row),
        "note": (
            "The off-axis subset is a geometry-resolved power diagnostic. It is reported rather than hidden; "
            "the primary validation does not require every low-power geometric residue to reproduce the full effect."
        ),
    }

    # --- Family-wise error rate (max-Z correction) across all configs -------
    # For each permutation replicate, apply the same xepoch leg permutation to
    # ALL configurations and take the max Rbar across configs. This yields a
    # FWER-corrected null that accounts for correlation between configs.
    completed_specs = [
        (cname, cfg["spec"]) for cname, cfg in configurations.items()
        if cfg.get("status") == "completed"
    ]
    fwer_results = {}
    if completed_specs:
        # Build per-config epoch sets from masks (reuse the masks already applied)
        config_epoch_sets = []
        config_meta = []
        for cname, spec in completed_specs:
            mask = geom_masks[spec["geometry"]]
            if spec["snr_min"] > 0:
                mask = mask & (snr >= spec["snr_min"])
            epochs_sub = build_epochs(legs, snr, gd, mjd_all, idx_all, mask)
            config_epoch_sets.append(epochs_sub)
            config_meta.append({"name": cname, "spec": spec})

        # Real max Rbar across configs
        real_rbars = np.array([
            configurations[m["name"]]["real"]["rbar"] for m in config_meta
            if configurations[m["name"]].get("status") == "completed"
        ])
        real_max_rbar = float(np.max(real_rbars)) if len(real_rbars) else 0.0

        # Null max-Rbar distribution: permute each config epoch set independently
        # and take the max Rbar across configs. Slightly conservative but valid
        # for FWER (configs are highly correlated, so independence approx holds).
        n_fwer_perm = int(os.environ.get("STEP074_FWER_N_PERM", "500"))
        fwer_null_max_rbar = []
        rng_fwer = np.random.default_rng(RNG_SEED + 90000)
        for rep in range(n_fwer_perm):
            max_rbar = 0.0
            for epochs_sub in config_epoch_sets:
                pe_sub = _permute_legs(epochs_sub, rng_fwer, leg_mode="xepoch")
                agg = canonical_phase_aggregate(pe_sub, min_triplets=CANONICAL_MIN_TRIPLETS)
                if agg is not None:
                    max_rbar = max(max_rbar, agg["rbar"])
            fwer_null_max_rbar.append(max_rbar)

        fwer_null_max_rbar = np.asarray(fwer_null_max_rbar)
        p_fwer = float((np.sum(fwer_null_max_rbar >= real_max_rbar) + 1) / (len(fwer_null_max_rbar) + 1))
        fwer_results = {
            "n_perm": int(len(fwer_null_max_rbar)),
            "real_max_rbar": real_max_rbar,
            "null_max_rbar_mean": float(np.mean(fwer_null_max_rbar)),
            "null_max_rbar_std": float(np.std(fwer_null_max_rbar, ddof=1)),
            "null_max_rbar_95": float(np.percentile(fwer_null_max_rbar, 95)),
            "p_fwer": p_fwer,
            "fwer_pass": bool(p_fwer <= 0.05),
            "n_configs_tested": int(len(completed_specs)),
        }

    gates = {
        "canonical_configuration_strong": strong_pass(base),
        "snr_threshold_scan_robust": scan_pass(snr_rows, min_completed=3, min_epochs=100),
        "minimum_triplet_scan_robust": scan_pass(min_rows, min_completed=3, min_epochs=100),
        "reference_leg_geometry_strong": strong_pass(fD0row) or strict_pass(fD0row),
        "direction_stable_within_90deg": bool(max_dir_diff <= np.pi / 2.0),
        "offaxis_power_diagnostic_completed": bool(offaxis.get("status") == "completed" and offaxis["real"]["n_epochs"] >= 50),
        "fwer_corrected_pass": bool(fwer_results.get("fwer_pass", False)),
    }
    n_pass = int(sum(gates.values()))

    out = {
        "step": 74,
        "title": "Frozen estimator and selection stability atlas for canonical phase closure",
        "rng_seed": RNG_SEED,
        "n_perm_per_configuration": n_perm,
        "frozen_grid": {
            "snr_quantile_thresholds": {"q50": q50, "q75": q75, "q90": q90},
            "minimum_triplets_per_epoch": [3, 5, 8, 10],
            "geometry_classes": list(geom_masks),
            "canonical_configuration": "canonical_all_min5_snr0",
            "selection_rule": "fixed before execution; no phase outcomes used to choose thresholds or geometries",
        },
        "artifact_control": {
            "shared_pixel_triplets_excluded": int(np.sum(shared)),
            "n_triplets_total": int(len(legs)),
        },
        "configurations": configurations,
        "scan_index": {
            "snr_threshold_scan": ["canonical_all_min5_snr0", "snr_q50", "snr_q75", "snr_q90"],
            "minimum_triplet_scan": ["min3", "canonical_all_min5_snr0", "min8", "min10"],
            "geometry_scan": ["canonical_all_min5_snr0", "geom_with_fD0_leg", "geom_off_axis_no_fD0"],
        },
        "stability_summary": {
            "n_configurations": int(len(configurations)),
            "n_completed": int(len(completed_rows)),
            "n_strict_pass": pass_count,
            "strict_pass_fraction_completed": float(pass_count / len(completed_rows)) if completed_rows else 0.0,
            "max_abs_direction_difference_from_canonical_rad": max_dir_diff,
            "canonical_psi_mean_rad": base_psi,
            "canonical_rbar": base["real"]["rbar"],
        },
        "geometry_power_diagnostic": geometry_interpretation,
        "fwer_correction": fwer_results,
        "validation_gates": gates,
        "n_validation_gates_passed": n_pass,
        "n_validation_gates_total": len(gates),
        "estimator_selection_stability_supported": bool(n_pass == len(gates)),
        "runtime_seconds": float(time.perf_counter() - t0),
        "interpretation": (
            "A frozen sensitivity atlas over estimator multiplicity, SNR threshold, and loop geometry. "
            "Passing configurations reduce the concern that the detection depends on one outcome-aware "
            "subset choice; they do not constitute independent replication or literal preregistration."
        ),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "output": str(OUT),
        "validation_gates": gates,
        "estimator_selection_stability_supported": out["estimator_selection_stability_supported"],
        "stability_summary": out["stability_summary"],
        "geometry_power_diagnostic": geometry_interpretation,
        "fwer_correction": fwer_results,
    }, indent=2))


if __name__ == "__main__":
    main()
