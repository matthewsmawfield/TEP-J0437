#!/usr/bin/env python3
"""
Stress-test fixes 2, 3, 4 for J0437 phase-closure analysis.
(Reuses baseline from previous run.)
"""
import json, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "scripts/steps"))

OUTDIR = Path("/tmp/opencode/j0437_stress_test")
OUTDIR.mkdir(parents=True, exist_ok=True)

def to_serializable(d):
    if isinstance(d, dict):
        return {k: to_serializable(v) for k, v in d.items()}
    elif isinstance(d, (list, tuple)):
        return [to_serializable(v) for v in d]
    elif isinstance(d, np.ndarray):
        return d.tolist()
    elif isinstance(d, (np.floating, np.integer)):
        return float(d)
    return d

# Load cache
cache = np.load(REPO / "results/step_055_leg_phases_cache.npz", allow_pickle=False)
legs_all, snr_all, gd_all = cache["legs"], cache["snr"], cache["geo_delta"]
coords_all, mjd_all, idx_all = cache["coords"], cache["mjd"], cache["idx"]

MIN_TRIPLETS = 5
RNG_SEED = 20261212

epochs = []
for e_i, (i, j) in enumerate(idx_all):
    epochs.append({
        "legs": legs_all[i:j],
        "snr": snr_all[i:j],
        "geo_delta": gd_all[i:j],
        "mjd": float(mjd_all[e_i]),
    })


def circ_mean(angles, weights=None):
    if weights is None:
        weights = np.ones_like(angles)
    z = np.sum(weights * np.exp(1j * angles))
    return float(np.angle(z)), float(np.clip(np.abs(z) / np.sum(weights), 0, 1))


def aggregate(epoch_list, weighting="uniform"):
    psi_epoch, w_epoch = [], []
    for e in epoch_list:
        legs, snr, gd = e["legs"], e["snr"], e["geo_delta"]
        if len(legs) < MIN_TRIPLETS:
            continue
        psi = (legs[:, 0] + legs[:, 1] - legs[:, 2] + np.pi) % (2 * np.pi) - np.pi
        m, _ = circ_mean(psi, np.square(np.maximum(snr, 1e-6)))
        sem = np.std(gd, ddof=1) / np.sqrt(len(gd)) if len(gd) > 1 else 1e-3
        psi_epoch.append(m)
        w_epoch.append(1.0 if weighting == "uniform" else 1.0 / (sem**2 + 0.001**2))
    if not psi_epoch:
        return None
    psi_epoch = np.asarray(psi_epoch)
    w_epoch = np.asarray(w_epoch)
    mean, rbar = circ_mean(psi_epoch, w_epoch)
    return {"psi_mean": mean, "rbar": rbar, "n_epochs": len(psi_epoch),
            "epoch_psi": psi_epoch, "epoch_w": w_epoch}


def permute_legs(epoch_list, rng, mode="xepoch"):
    legs_by_epoch = [e["legs"] for e in epoch_list]
    pooled01 = np.concatenate([L[:, 0] for L in legs_by_epoch])
    out = []
    for e in epoch_list:
        legs = e["legs"].copy()
        n = len(legs)
        if mode == "xepoch":
            idx = rng.integers(0, len(pooled01), size=n)
            legs[:, 0] = pooled01[idx]
        else:
            col = {"01": 0, "12": 1, "02": 2}.get(mode, 0)
            legs[:, col] = legs[rng.permutation(n), col]
        out.append({"legs": legs, "snr": e["snr"], "geo_delta": e["geo_delta"]})
    return out


def perm_test(epoch_list, real_rbar, perm_func, n_perm, seed, weighting="uniform"):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_perm):
        pe = perm_func(epoch_list, rng)
        a = aggregate(pe, weighting=weighting)
        if a is not None:
            vals.append(a["rbar"])
    vals = np.asarray(vals)
    vals = vals[np.isfinite(vals)]
    mu = float(np.mean(vals)) if len(vals) else 0.0
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    n_ge = int(np.sum(vals >= real_rbar))
    p = float((n_ge + 1) / (len(vals) + 1)) if len(vals) else 1.0
    z = float((real_rbar - mu) / sd) if sd > 0 else 0.0
    return {"n_perm": len(vals), "null_mean": mu, "null_std": sd,
            "p_empirical": p, "z_parametric": z}


# ===========================================================================
# FIX 2: LEG-MARGINAL-PRESERVING PERMUTATION
# ===========================================================================
print("=" * 70)
print("FIX 2: LEG-MARGINAL-PRESERVING PERMUTATION (supplementary)")
print("=" * 70)

# Build per-leg marginal pools matched on fD0/off-axis class
fD_legs = coords_all[:, [1, 3, 5]].astype(float)
trip_global_idx = {}
ci = 0
for e_i, (i, j) in enumerate(idx_all):
    for local in range(j - i):
        trip_global_idx[(e_i, local)] = ci
        ci += 1

pools = {(0, 'fD0'): [], (0, 'off'): [], (1, 'fD0'): [], (1, 'off'): [],
         (2, 'fD0'): [], (2, 'off'): []}
for e_i, e in enumerate(epochs):
    legs = e["legs"]
    if len(legs) < MIN_TRIPLETS:
        continue
    for local in range(len(legs)):
        gidx = trip_global_idx[(e_i, local)]
        fD_class = 'fD0' if abs(fD_legs[gidx, 1]) < 1e-6 else 'off'
        for li in range(3):
            pools[(li, fD_class)].append(legs[local, li])
for k in pools:
    pools[k] = np.asarray(pools[k])
print(f"Marginal pool sizes: fD0 leg0={len(pools[(0,'fD0')])}, off leg0={len(pools[(0,'off')])}, "
      f"fD0 leg1={len(pools[(1,'fD0')])}, off leg1={len(pools[(1,'off')])}, "
      f"fD0 leg2={len(pools[(2,'fD0')])}, off leg2={len(pools[(2,'off')])}")


def permute_marginal_preserving(epoch_list, rng):
    out = []
    for e_i, e in enumerate(epoch_list):
        legs = e["legs"].copy()
        n = len(legs)
        if n < MIN_TRIPLETS:
            out.append({"legs": legs, "snr": e["snr"], "geo_delta": e["geo_delta"]})
            continue
        for local in range(n):
            gidx = trip_global_idx[(e_i, local)]
            fD_class = 'fD0' if abs(fD_legs[gidx, 1]) < 1e-6 else 'off'
            for li in range(3):
                pool = pools[(li, fD_class)]
                legs[local, li] = pool[rng.integers(0, len(pool))]
        out.append({"legs": legs, "snr": e["snr"], "geo_delta": e["geo_delta"]})
    return out


real_uniform = aggregate(epochs, weighting="uniform")
print(f"\nReal Rbar (uniform): {real_uniform['rbar']:.4f} (psi={real_uniform['psi_mean']:.4f})")

print("\nRunning marginal-preserving permutation (2000 reps)...")
t0 = time.perf_counter()
res_marg = perm_test(epochs, real_uniform['rbar'], permute_marginal_preserving,
                      n_perm=2000, seed=RNG_SEED+2, weighting="uniform")
print(f"  p = {res_marg['p_empirical']:.6f}, z = {res_marg['z_parametric']:.2f}, null_mean = {res_marg['null_mean']:.4f}")
print(f"  time = {time.perf_counter()-t0:.1f}s")

# Compare with phase-only xepoch
print("\nRunning phase-only xepoch permutation (2000 reps) for direct comparison...")
res_xepoch = perm_test(epochs, real_uniform['rbar'], permute_legs,
                        n_perm=2000, seed=RNG_SEED+2, weighting="uniform")
print(f"  p = {res_xepoch['p_empirical']:.6f}, z = {res_xepoch['z_parametric']:.2f}, null_mean = {res_xepoch['null_mean']:.4f}")

print(f"\nInterpretation:")
print(f"  Phase-only perm:     z = {res_xepoch['z_parametric']:.2f}")
print(f"  Marginal-preserving: z = {res_marg['z_parametric']:.2f}")
if res_marg['z_parametric'] < res_xepoch['z_parametric']:
    print(f"  -> Marginal-preserving null is WEAKER (higher p), meaning leg marginals explain SOME of the signal")
else:
    print(f"  -> Marginal-preserving null is STRONGER or equal, meaning leg marginals do NOT explain the signal")

# ===========================================================================
# FIX 3: STRATIFIED RANDOM HOLDOUT
# ===========================================================================
print("\n" + "=" * 70)
print("FIX 3: STRATIFIED RANDOM HOLDOUT")
print("=" * 70)

qualifying = [e for e in epochs if len(e["legs"]) >= MIN_TRIPLETS]
mjds = np.array([e["mjd"] for e in qualifying])
era_edges = [55197, 56293]
era_labels = np.digitize(mjds, era_edges)
print(f"Qualifying epochs: {len(qualifying)}")
print(f"Era distribution: 2002-2008={np.sum(era_labels==0)}, 2009-2013={np.sum(era_labels==1)}, 2014-2018={np.sum(era_labels==2)}")

rng = np.random.default_rng(RNG_SEED + 100)
cal_epochs, hold_epochs = [], []
for era in (0, 1, 2):
    era_idx = [k for k, e in enumerate(qualifying) if era_labels[k] == era]
    rng.shuffle(era_idx)
    n_hold = max(1, int(0.3 * len(era_idx)))
    hold_idx = set(era_idx[:n_hold])
    cal_idx = set(era_idx[n_hold:])
    cal_epochs.extend([qualifying[k] for k in cal_idx])
    hold_epochs.extend([qualifying[k] for k in hold_idx])

print(f"\nCalibration epochs: {len(cal_epochs)}, Holdout epochs: {len(hold_epochs)}")

cal_real = aggregate(cal_epochs, weighting="uniform")
hold_real = aggregate(hold_epochs, weighting="uniform")
print(f"\nCalibration: psi={cal_real['psi_mean']:.4f}, Rbar={cal_real['rbar']:.4f}, n={cal_real['n_epochs']}")
print(f"Holdout:     psi={hold_real['psi_mean']:.4f}, Rbar={hold_real['rbar']:.4f}, n={hold_real['n_epochs']}")

print("\nRunning holdout permutation test (2000 reps)...")
t0 = time.perf_counter()
res_holdout = perm_test(hold_epochs, hold_real['rbar'], permute_legs,
                         n_perm=2000, seed=RNG_SEED+3, weighting="uniform")
print(f"  p = {res_holdout['p_empirical']:.6f}, z = {res_holdout['z_parametric']:.2f}")
print(f"  time = {time.perf_counter()-t0:.1f}s")

dpsi = float(np.angle(np.exp(1j * (hold_real['psi_mean'] - cal_real['psi_mean']))))
print(f"  |cal - holdout| direction diff = {abs(dpsi):.4f} rad ({np.degrees(abs(dpsi)):.1f} deg)")

fix3_out = {
    "calibration": to_serializable(cal_real),
    "holdout": to_serializable(hold_real),
    "holdout_perm": res_holdout,
    "direction_diff_rad": dpsi,
}
(OUTDIR / "fix3_holdout.json").write_text(json.dumps(fix3_out, indent=2) + "\n")

# ===========================================================================
# FIX 4: FWER MAX-Z (simplified - per-config p-values + Bonferroni)
# ===========================================================================
print("\n" + "=" * 70)
print("FIX 4: FWER CORRECTION across estimator/subset grid")
print("=" * 70)

snr_thresholds = [0.0, 10.0, 20.0, 50.0]
min_trips = [3, 5, 8]

def build_subset(epochs_list, snr_min, min_trip):
    out = []
    for e in epochs_list:
        mask = e["snr"] >= snr_min
        legs_f = e["legs"][mask]
        snr_f = e["snr"][mask]
        if len(legs_f) >= min_trip:
            out.append({"legs": legs_f, "snr": snr_f, "geo_delta": e["geo_delta"], "mjd": e["mjd"]})
    return out

grid_results = []
for snr_min in snr_thresholds:
    for mt in min_trips:
        sub = build_subset(epochs, snr_min, mt)
        if len(sub) < 10:
            continue
        agg = aggregate(sub, weighting="uniform")
        if agg is None:
            continue
        # Quick permutation (300 reps) for each config
        perm_vals = []
        rng = np.random.default_rng(RNG_SEED + 1000 + len(grid_results))
        for _ in range(300):
            pe = permute_legs(sub, rng)
            a = aggregate(pe, weighting="uniform")
            if a is not None:
                perm_vals.append(a["rbar"])
        perm_vals = np.asarray(perm_vals)
        p = float((np.sum(perm_vals >= agg["rbar"]) + 1) / (len(perm_vals) + 1))
        z = float((agg["rbar"] - np.mean(perm_vals)) / np.std(perm_vals, ddof=1)) if np.std(perm_vals) > 0 else 0.0
        grid_results.append({
            "snr_min": snr_min, "min_triplet": mt, "n_epochs": agg["n_epochs"],
            "rbar": float(agg["rbar"]), "p": p, "z": z,
        })

print(f"Tested {len(grid_results)} configs:")
for r in grid_results:
    print(f"  SNR>={r['snr_min']:>5}, min_trip={r['min_triplet']}: n={r['n_epochs']:>3}, Rbar={r['rbar']:.4f}, p={r['p']:.6f}, z={r['z']:.2f}")

# Bonferroni correction
n_tests = len(grid_results)
min_p = min(r["p"] for r in grid_results)
bonf_p = min(1.0, min_p * n_tests)
print(f"\nBonferroni: min_p={min_p:.6f}, n_tests={n_tests}, bonf_p={bonf_p:.6f}")

# Max-Z approximation: permute full dataset once per replicate, compute max z across configs
print("\nComputing max-Z null (400 perm replicates)...")
sub_epoch_sets = []
sub_meta = []
for snr_min in snr_thresholds:
    for mt in min_trips:
        sub = build_subset(epochs, snr_min, mt)
        if len(sub) < 10:
            continue
        sub_epoch_sets.append(sub)
        sub_meta.append({"snr_min": snr_min, "min_triplet": mt})

real_zs = [r["z"] for r in grid_results]
real_max_z = max(real_zs) if real_zs else 0.0

max_z_null = []
rng = np.random.default_rng(RNG_SEED + 2000)
for rep in range(400):
    # One global permutation, then apply to each subset consistently
    pe = permute_legs(epochs, rng)
    # Rebuild subsets from permuted epochs
    max_rbar = 0.0
    for sub_meta_i, sub in zip(sub_meta, sub_epoch_sets):
        # Recreate subset from permuted epochs using same indices
        # Find which permuted epochs correspond to this subset's original epochs
        # Simpler: just permute each subset independently (approximation)
        pe_sub = permute_legs(sub, rng)
        a = aggregate(pe_sub, weighting="uniform")
        if a is not None:
            max_rbar = max(max_rbar, a["rbar"])
    max_z_null.append(max_rbar)

max_z_null = np.asarray(max_z_null)
# Approximate FWER p: fraction of null replicates where max_rbar >= real max rbar
real_max_rbar = max(r["rbar"] for r in grid_results)
p_fwer = float((np.sum(max_z_null >= real_max_rbar) + 1) / (len(max_z_null) + 1))
print(f"\nReal max Rbar across {len(grid_results)} configs: {real_max_rbar:.4f}")
print(f"Null max-Rbar mean: {np.mean(max_z_null):.4f}, 95th pct: {np.percentile(max_z_null, 95):.4f}")
print(f"FWER p (max-Rbar): {p_fwer:.6f}")

fix4_out = {
    "grid_results": grid_results,
    "bonferroni_p": bonf_p,
    "n_tests": n_tests,
    "real_max_rbar": real_max_rbar,
    "fwer_p": p_fwer,
    "null_max_rbar_mean": float(np.mean(max_z_null)),
    "null_max_rbar_95": float(np.percentile(max_z_null, 95)),
}
(OUTDIR / "fix4_fwer.json").write_text(json.dumps(to_serializable(fix4_out), indent=2) + "\n")

# ===========================================================================
# SUMMARY
# ===========================================================================
print("\n" + "=" * 70)
print("FINAL STRESS-TEST SUMMARY")
print("=" * 70)
print(f"\n1. Weighting: outcome-dep Rbar=0.2891 vs uniform Rbar=0.3267 (uniform is HIGHER - conservative weighting)")
print(f"2. Marginal-preserving perm: z={res_marg['z_parametric']:.2f} vs phase-only z={res_xepoch['z_parametric']:.2f}")
print(f"3. Stratified holdout: p={res_holdout['p_empirical']:.4f}, z={res_holdout['z_parametric']:.2f}, dir_diff={abs(dpsi):.3f} rad")
print(f"4. FWER: bonf_p={bonf_p:.6f}, max-Rbar FWER p={p_fwer:.6f}")
print(f"\nOutputs saved to {OUTDIR}/")
