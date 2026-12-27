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
STRESS_N_PERM = 500
STRATIFIED_N_PERM = 300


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


def build_epochs(legs, snr, gd, mjd_all, idx_all, mask, has_fD0_all=None):
    epochs = []
    for k, (i, j) in enumerate(idx_all):
        m = mask[i:j]
        if np.any(m):
            rec = {
                "legs": legs[i:j][m],
                "snr": snr[i:j][m],
                "geo_delta": gd[i:j][m],
                "mjd": float(mjd_all[k]),
            }
            if has_fD0_all is not None:
                rec["has_fD0"] = has_fD0_all[i:j][m]
            epochs.append(rec)
    return sorted(epochs, key=lambda e: e["mjd"])


def alternative_epoch_weighting_audit(epochs):
    """Evaluate alternative across-epoch weighting schemes on the canonical sample."""
    psi_ep, rbar_ep, n_ep = [], [], []
    for e in epochs:
        legs = e["legs"]
        snr = e["snr"]
        if len(legs) < MIN_TRIPLETS_EPOCH:
            continue
        psi = (legs[:, 0] + legs[:, 1] - legs[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        w = np.square(np.maximum(np.asarray(snr, dtype=float), 1e-6))
        m, rb = circular_mean_and_rbar(psi, w)
        psi_ep.append(m)
        rbar_ep.append(rb)
        n_ep.append(len(legs))
    psi_ep = np.asarray(psi_ep, dtype=float)
    rbar_ep = np.asarray(rbar_ep, dtype=float)
    n_ep = np.asarray(n_ep, dtype=float)
    schemes = {
        "uniform_canonical": np.ones_like(psi_ep),
        "within_epoch_rbar": rbar_ep,
        "n_triplet": n_ep,
        "sqrt_n_triplet": np.sqrt(n_ep),
    }
    out = {"n_epochs": int(len(psi_ep)), "schemes": {}}
    for name, w in schemes.items():
        m, rb = circular_mean_and_rbar(psi_ep, w)
        out["schemes"][name] = {
            "psi_mean_rad": float(m),
            "rbar": float(np.clip(rb, 0.0, 1.0)),
        }
    return out


def _permute_derangement(epoch_list, rng, col):
    """Global without-replacement cross-epoch derangement on leg `col`."""
    legs_by_epoch = [e["legs"] for e in epoch_list]
    lengths = [len(L) for L in legs_by_epoch]
    if not lengths or not sum(lengths) or 2 * max(lengths) > sum(lengths):
        raise ValueError("Cross-epoch derangement requires no epoch to contain more than half the rows")
    ep_ids = np.concatenate([np.full(n, k, dtype=np.int32) for k, n in enumerate(lengths)])
    all_col = np.concatenate([L[:, col] for L in legs_by_epoch])
    n_tot = len(all_col)
    perm = rng.permutation(n_tot)
    bad = np.where(ep_ids[perm] == ep_ids)[0]
    while len(bad) > 0:
        for i in bad:
            if ep_ids[perm[i]] != ep_ids[i]:
                continue
            ei = ep_ids[i]
            pi = ep_ids[perm[i]]
            while True:
                j = int(rng.integers(0, n_tot))
                if ep_ids[j] != ei and ep_ids[perm[j]] != ei and pi != ep_ids[j]:
                    perm[i], perm[j] = perm[j], perm[i]
                    break
        bad = np.where(ep_ids[perm] == ep_ids)[0]
    if np.any(ep_ids[perm] == ep_ids):
        raise RuntimeError("Derangement invariant violated")
    drawn = all_col[perm]
    out = []
    pos = 0
    for e, n in zip(epoch_list, lengths):
        legs = e["legs"].copy()
        legs[:, col] = drawn[pos:pos + n]
        pos += n
        out.append({"legs": legs, "snr": e["snr"], "geo_delta": e["geo_delta"]})
    return out


def _permute_uniform_donor_epoch(epoch_list, rng, col=0):
    """Uniform donor-epoch sampling: each other epoch k' != k has equal probability."""
    n_ep = len(epoch_list)
    if n_ep < 2:
        raise ValueError("uniform donor-epoch sampling requires >= 2 epochs")
    col_by_epoch = [e["legs"][:, col] for e in epoch_list]
    lengths = np.array([len(c) for c in col_by_epoch], dtype=np.int32)
    out = []
    for k, e in enumerate(epoch_list):
        legs = e["legs"].copy()
        n = len(legs)
        donors = rng.integers(0, n_ep - 1, size=n)
        donors = np.where(donors >= k, donors + 1, donors)
        vals = np.empty(n, dtype=float)
        for idx_i, d_ep in enumerate(donors):
            j = int(rng.integers(0, lengths[d_ep]))
            vals[idx_i] = col_by_epoch[d_ep][j]
        legs[:, col] = vals
        out.append({"legs": legs, "snr": e["snr"], "geo_delta": e["geo_delta"]})
    return out


def _build_joint_strata(epoch_list):
    """Assign each triplet to a joint (geo_delta quartile, SNR quartile, fD=0 ridge) stratum."""
    gd_all = np.concatenate([np.abs(e["geo_delta"]) for e in epoch_list])
    snr_all = np.concatenate([e["snr"] for e in epoch_list])
    fD0_all = np.concatenate([e["has_fD0"].astype(np.int32) for e in epoch_list])
    gd_q = np.quantile(gd_all, [0.25, 0.50, 0.75])
    snr_q = np.quantile(snr_all, [0.25, 0.50, 0.75])
    gd_bin = np.digitize(gd_all, gd_q, right=False)
    snr_bin = np.digitize(snr_all, snr_q, right=False)
    strata = (gd_bin * 8 + snr_bin * 2 + fD0_all).astype(np.int32)
    ep_ids = np.concatenate([np.full(len(e["legs"]), k, dtype=np.int32) for k, e in enumerate(epoch_list)])
    all_legs = np.concatenate([e["legs"] for e in epoch_list], axis=0)
    pools = {}
    n_single_epoch_strata = 0
    for s in np.unique(strata):
        idx_s = np.where(strata == s)[0]
        ep_s = ep_ids[idx_s]
        if len(np.unique(ep_s)) < 2:
            n_single_epoch_strata += 1
        pools[int(s)] = (idx_s, ep_s)
    return strata, ep_ids, all_legs, pools, {
        "n_strata_populated": int(len(pools)),
        "n_single_epoch_strata": int(n_single_epoch_strata),
        "geo_delta_quartiles": [float(x) for x in gd_q],
        "snr_quartiles": [float(x) for x in snr_q],
    }


def _permute_jointly_stratified(epoch_list, rng, col, strata, ep_ids, all_legs, pools):
    """Strict cross-epoch draw matched within (geo_delta quartile, SNR quartile, fD=0) stratum."""
    n_tot = len(all_legs)
    drawn = np.empty(n_tot, dtype=float)
    for s, (idx_s, ep_s) in pools.items():
        m = len(idx_s)
        if len(np.unique(ep_s)) < 2:
            # Fallback to global cross-epoch draw only if stratum has <2 epochs
            cand = rng.integers(0, n_tot, size=m)
            bad = ep_ids[cand] == ep_s
            while np.any(bad):
                cand[bad] = rng.integers(0, n_tot, size=int(bad.sum()))
                bad = ep_ids[cand] == ep_s
            drawn[idx_s] = all_legs[cand, col]
        else:
            pick = rng.integers(0, m, size=m)
            bad = ep_s[pick] == ep_s
            while np.any(bad):
                pick[bad] = rng.integers(0, m, size=int(bad.sum()))
                bad = ep_s[pick] == ep_s
            drawn[idx_s] = all_legs[idx_s[pick], col]
    out = []
    pos = 0
    for e in epoch_list:
        n = len(e["legs"])
        legs = e["legs"].copy()
        legs[:, col] = drawn[pos:pos + n]
        pos += n
        out.append({"legs": legs, "snr": e["snr"], "geo_delta": e["geo_delta"]})
    return out


def _stress_worker(task):
    kind, leg_label, seed, nrep, epochs = task
    rng = np.random.default_rng(seed)
    col = {"01": 0, "12": 1, "02": 2}[leg_label]
    vals = []
    if kind == "xepoch":
        mode = f"xepoch_{leg_label}"
        for _ in range(nrep):
            agg = canonical_phase_aggregate(_permute_legs(epochs, rng, mode))
            if agg is not None:
                vals.append(float(agg["rbar"]))
    elif kind == "derangement":
        for _ in range(nrep):
            agg = canonical_phase_aggregate(_permute_derangement(epochs, rng, col))
            if agg is not None:
                vals.append(float(agg["rbar"]))
    elif kind == "uniform_donor":
        for _ in range(nrep):
            agg = canonical_phase_aggregate(_permute_uniform_donor_epoch(epochs, rng, col))
            if agg is not None:
                vals.append(float(agg["rbar"]))
    elif kind == "stratified":
        strata, ep_ids, all_legs, pools, _ = _build_joint_strata(epochs)
        for _ in range(nrep):
            agg = canonical_phase_aggregate(
                _permute_jointly_stratified(epochs, rng, col, strata, ep_ids, all_legs, pools)
            )
            if agg is not None:
                vals.append(float(agg["rbar"]))
    else:
        raise ValueError(f"Unknown stress kind: {kind}")
    return vals


def run_stress_null(kind, leg_label, epochs, real_rbar, n_perm, seed):
    configure_blas_thread_env()
    nworkers = max(1, min(worker_count(role="cpu_bound", reserve=2), n_perm))
    base = n_perm // nworkers
    extra = n_perm % nworkers
    tasks = [
        (kind, leg_label, seed + 1009 * w, base + (1 if w < extra else 0), epochs)
        for w in range(nworkers)
        if base + (1 if w < extra else 0) > 0
    ]
    t0 = time.perf_counter()
    if len(tasks) == 1:
        vals = _stress_worker(tasks[0])
    else:
        vals = []
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for part in ex.map(_stress_worker, tasks):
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


def run_strict_null_stress_tests(epochs_primary, real_rbar):
    """Execute and archive all stricter null stress tests on the canonical artifact-excluded sample."""
    _, _, _, _, strata_meta = _build_joint_strata(epochs_primary)

    multi_leg = {}
    for idx_l, leg_label in enumerate(("01", "12", "02")):
        multi_leg[leg_label] = run_stress_null(
            "xepoch", leg_label, epochs_primary, real_rbar, STRESS_N_PERM, RNG_SEED + 100000 + idx_l * 10000
        )

    derangements = {}
    for idx_l, leg_label in enumerate(("01", "12", "02")):
        derangements[leg_label] = run_stress_null(
            "derangement", leg_label, epochs_primary, real_rbar, STRESS_N_PERM, RNG_SEED + 200000 + idx_l * 10000
        )

    uniform_donor = run_stress_null(
        "uniform_donor", "01", epochs_primary, real_rbar, STRESS_N_PERM, RNG_SEED + 300000
    )

    stratified = {}
    for idx_l, leg_label in enumerate(("01", "12", "02")):
        stratified[leg_label] = run_stress_null(
            "stratified", leg_label, epochs_primary, real_rbar, STRATIFIED_N_PERM, RNG_SEED + 400000 + idx_l * 10000
        )

    def _summary(d):
        zs = [v["z_parametric"] for v in d.values()]
        n_ge_tot = int(sum(v["n_ge_real"] for v in d.values()))
        return {
            "z_min": float(min(zs)),
            "z_max": float(max(zs)),
            "total_n_ge_real": n_ge_tot,
            "by_leg": d,
        }

    return {
        "multi_leg_xepoch_exclusion": _summary(multi_leg),
        "global_without_replacement_derangements": _summary(derangements),
        "uniform_donor_epoch_sampling": uniform_donor,
        "jointly_stratified_xepoch_permutations": {
            **_summary(stratified),
            "stratification": strata_meta,
        },
    }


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
    fD_legs = coords[:, [1, 3, 5]].astype(float)
    has_fD0_all = np.any(np.abs(fD_legs) < 1e-6, axis=1)

    step070_path = RESULTS / "step_070_topological_holonomy_synthesis.json"
    if step070_path.exists():
        s070 = json.loads(step070_path.read_text())
        snr_q75 = float(s070.get("artifact_excluded_subset_permutations", {}).get("mask_accounting", {}).get("snr_q75", np.quantile(snr, 0.75)))
    else:
        snr_q75 = float(np.quantile(snr, 0.75))

    epochs_primary = build_epochs(legs, snr, gd, mjd_all, idx_all, primary_mask, has_fD0_all=has_fD0_all)
    epochs_high = build_epochs(legs, snr, gd, mjd_all, idx_all, primary_mask & (snr >= snr_q75), has_fD0_all=has_fD0_all)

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

    full_real_rbar = results["full_artifact_excluded_canonical"]["real"]["rbar"]
    alt_weighting = alternative_epoch_weighting_audit(epochs_primary)
    stress_tests = run_strict_null_stress_tests(epochs_primary, full_real_rbar)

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
        "alternative_epoch_weighting": alt_weighting,
        "strict_null_stress_tests": stress_tests,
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
