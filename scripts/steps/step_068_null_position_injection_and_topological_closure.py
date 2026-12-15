#!/usr/bin/env python3
"""
step_068_null_position_injection_and_topological_closure.py
===========================================================
Executes the final open systematic controls of issues.md #150 on the real
PSR J0437-4715 secondary spectra (.npz) and shipped step_003 triplet archive:

  1. Per-leg pull-toward-zero & duplicate-leg forensic audit across all 18,538
     triplets (1,093 independent epochs): measures (tau_ij - tau_ij_pred) for
     each leg, duplicate-leg snap rates, and phase closure mean_psi / Rbar as
     a function of minimum |tau_pred| separation from the bright tau = 0 ridge.
  2. Real-background NULL-POSITION injection through the EXACT step_003
     measure_cross_term_subpixel() extractor across 150 real J0437 .npz
     secondary spectra:
       (a) Pure-background null: evaluates measure_cross_term_subpixel at the
           real triplet tau_pred coordinates shifted in fD onto empty background
           (no true cross-term peak) to measure pure background-gradient pull.
       (b) Exact-telescoping synthetic injection (delta_true === 0.000 ns):
           injects three synthetic Gaussian cross-terms at exact telescoping
           coordinates (tau_01, tau_12, tau_02 = tau_01 + tau_12) onto the real
           secondary spectrum background at matched SNR and runs the identical
           subpixel peak extractor.
  3. Phase-closure diagnostic separating duplicate-leg / near-zero triplets
     from well-separated triplets (|tau_pred| > 50 ns, > 100 ns) to determine
     whether the Z_2 psi ~= pi concentration originates in central-ridge
     leg-snapping or persists on isolated cross-terms.
"""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats as sstats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
RESULTS = REPO / "results"
DATA_DIR = REPO / "data" / "secondary" / "j0437"
OUT = RESULTS / "step_068_null_position_injection_and_topological_closure.json"

sys.path.insert(0, str(SCRIPT_DIR))
import step_003_closure_delays_final as s003


def forensic_triplet_audit(pe):
    all_t = [t for e in pe if len(e.get("triplets") or []) >= 5 for t in e["triplets"]]
    t01 = np.array([t["tau_01"] for t in all_t])
    t12 = np.array([t["tau_12"] for t in all_t])
    t02 = np.array([t["tau_02"] for t in all_t])
    p01 = np.array([t["tau_01_pred"] for t in all_t])
    p12 = np.array([t["tau_12_pred"] for t in all_t])
    p02 = np.array([t["tau_02_pred"] for t in all_t])
    d_ns = np.array([t["delta_us"] for t in all_t]) * 1e3
    psi = np.array([t["phase_closure_rad"] for t in all_t])

    dup0102 = np.abs(t01 - t02) < 1e-12
    dup0112 = np.abs(t01 - t12) < 1e-12
    dup1202 = np.abs(t12 - t02) < 1e-12
    any_dup = dup0102 | dup0112 | dup1202
    clean = ~any_dup

    # Signed radial pull toward tau = 0: sign(p_ij) * (t_ij - p_ij) < 0 means pulled toward 0
    pull01 = np.sign(p01) * (t01 - p01) * 1e3
    pull12 = np.sign(p12) * (t12 - p12) * 1e3
    pull02 = np.sign(p02) * (t02 - p02) * 1e3

    # Check phase & delay across minimum |tau_pred| thresholds
    min_p = np.minimum(np.minimum(np.abs(p01), np.abs(p12)), np.abs(p02)) * 1e3  # ns
    strata = {}
    for lbl, mask in [
        ("all_triplets", np.ones(len(all_t), bool)),
        ("duplicate_leg_triplets_only", any_dup),
        ("non_duplicate_all", clean),
        ("non_dup_min_tau_gt_20ns", clean & (min_p > 20.0)),
        ("non_dup_min_tau_gt_50ns", clean & (min_p > 50.0)),
        ("non_dup_min_tau_gt_100ns", clean & (min_p > 100.0)),
    ]:
        n = int(np.sum(mask))
        if n == 0:
            continue
        z_vec = np.mean(np.exp(1j * psi[mask]))
        Rbar = float(np.abs(z_vec))
        Z_ray = float(n * Rbar * Rbar)
        strata[lbl] = {
            "n_triplets": n,
            "mean_delta_ns": float(np.mean(d_ns[mask])),
            "median_delta_ns": float(np.median(d_ns[mask])),
            "frac_delta_negative": float(np.mean(d_ns[mask] < 0)),
            "mean_pull_toward_zero_01_ns": float(np.mean(pull01[mask])),
            "mean_pull_toward_zero_12_ns": float(np.mean(pull12[mask])),
            "mean_pull_toward_zero_02_ns": float(np.mean(pull02[mask])),
            "phase_circular_mean_rad": float(np.angle(z_vec)),
            "phase_Rbar": Rbar,
            "phase_rayleigh_Z": Z_ray,
        }

    # Check sign-configuration dependence of radial pull toward zero!
    # If every leg is pulled toward zero by -b * s_ij where b_ij > 0, then
    # delta = (t01 - p01) + (t12 - p12) - (t02 - p02) = -b01 s01 - b12 s12 + b02 s02.
    # For (+1, +1, +1): delta = -b01 - b12 + b02 < 0 when b01 + b12 > b02!
    # For (-1, +1, -1): delta = +b01 - b12 - b02 -> can be POSITIVE when b01 > b12 + b02!
    # Check empirically!
    cfg_pull = {}
    for s01_v, s12_v, s02_v in [(1, 1, 1), (1, -1, 1), (-1, -1, 1), (-1, -1, -1), (-1, 1, -1), (1, -1, -1)]:
        m = (np.sign(p01) == s01_v) & (np.sign(p12) == s12_v) & (np.sign(p02) == s02_v)
        if np.sum(m) >= 20:
            cfg_pull[str((s01_v, s12_v, s02_v))] = {
                "n": int(np.sum(m)),
                "mean_delta_ns": float(np.mean(d_ns[m])),
                "frac_neg": float(np.mean(d_ns[m] < 0)),
                "mean_dt01_ns": float(np.mean((t01[m] - p01[m]) * 1e3)),
                "mean_dt12_ns": float(np.mean((t12[m] - p12[m]) * 1e3)),
                "mean_dt02_ns": float(np.mean((t02[m] - p02[m]) * 1e3)),
                "mean_abs_p01_ns": float(np.mean(np.abs(p01[m]) * 1e3)),
                "mean_abs_p12_ns": float(np.mean(np.abs(p12[m]) * 1e3)),
                "mean_abs_p02_ns": float(np.mean(np.abs(p02[m]) * 1e3)),
            }

    return {
        "n_total_triplets": len(all_t),
        "frac_exact_duplicate_any_pair": float(np.mean(any_dup)),
        "frac_exact_duplicate_01_02": float(np.mean(dup0102)),
        "frac_exact_duplicate_01_12": float(np.mean(dup0112)),
        "frac_exact_duplicate_12_02": float(np.mean(dup1202)),
        "mean_t_minus_p_01_ns": float(np.mean((t01 - p01) * 1e3)),
        "mean_t_minus_p_12_ns": float(np.mean((t12 - p12) * 1e3)),
        "mean_t_minus_p_02_ns": float(np.mean((t02 - p02) * 1e3)),
        "sum_dt_identity_ns": float(np.mean((t01 - p01 + t12 - p12 - (t02 - p02)) * 1e3)),
        "strata": strata,
        "config_leg_shifts_by_pred_sign": cfg_pull,
    }


def load_secondary_spectrum_npz(ep):
    ename = ep["epoch"]
    npz = DATA_DIR / f"{ename}.npz"
    if not npz.exists():
        m = list(DATA_DIR.glob(f"{ename.replace('_secondary', '')}*.npz"))
        npz = m[0] if m else None
    if npz is None or not npz.exists():
        return None
    try:
        with np.load(npz, allow_pickle=False) as z:
            S = z["secondary"].astype(float)
            tau_us = z["tau_us"].astype(float)
            fD_mHz = z["fD_mHz"].astype(float)
            if S.shape == (len(tau_us), len(fD_mHz)):
                S = S.T
            if S.shape != (len(fD_mHz), len(tau_us)):
                return None
            return S, tau_us, fD_mHz
    except Exception:
        return None


def run_null_position_and_synthetic_injection(pe, max_epochs=150):
    """Run BOTH pure-background null-position readout AND exact-telescoping (delta=0)
    synthetic cross-term injection on real J0437 secondary spectra through the exact
    step_003.measure_cross_term_subpixel() function."""
    rng = np.random.default_rng(12345)
    valid_eps = [e for e in pe if len(e.get("triplets") or []) >= 5]
    # Sample evenly across the 16-year archive:
    idxs = np.linspace(0, len(valid_eps) - 1, min(max_epochs, len(valid_eps)), dtype=int)

    null_bg_deltas = []
    null_bg_dt01, null_bg_dt12, null_bg_dt02 = [], [], []
    synth_low_deltas = []   # SNR ~ 10 above local bg
    synth_high_deltas = []  # SNR ~ 50 above local bg
    n_loaded = 0

    for idx in idxs:
        ep = valid_eps[idx]
        loaded = load_secondary_spectrum_npz(ep)
        if loaded is None:
            continue
        S, tau_us, fD_mHz = loaded
        n_loaded += 1
        tau_bounds = (float(tau_us.min()), float(tau_us.max()))
        fD_bounds = (float(fD_mHz.min()), float(fD_mHz.max()))
        d_tau = float(np.median(np.abs(np.diff(tau_us))))
        d_fD = float(np.median(np.abs(np.diff(fD_mHz))))

        # Test up to 15 real triplet tau_pred geometries per epoch at NULL fD positions
        # (shifted away from the real cross-term fD by half the Doppler span, keeping
        # the EXACT same tau_pred distances from the bright tau = 0 central ridge!)
        trs = ep["triplets"][:15]
        fD_span = fD_bounds[1] - fD_bounds[0]

        for t in trs:
            p01, p12, p02 = float(t["tau_01_pred"]), float(t["tau_12_pred"]), float(t["tau_02_pred"])
            # Construct dummy arclets (0, 1, 2) whose pairwise differences equal (p01, p12, p02)
            # at a NULL Doppler offset (shifted into the off-arclet background at 0.35*fD_span):
            f0 = float(rng.uniform(fD_bounds[0] + 0.15 * fD_span, fD_bounds[1] - 0.15 * fD_span))
            df01 = float(t["fD_01"])
            df12 = float(t["fD_12"])
            # Flip fD signs or shift f0 so cross-term lands off the real arclet while preserving tau_pred!
            a0 = np.array([0.0, 0.0, 1.0])
            a1 = np.array([p01, f0, 1.0])
            a2 = np.array([p02, f0 + 0.15 * fD_span * (1 if f0 < 0 else -1), 1.0])

            # (A) Pure background null readout (NO injected peaks):
            c01 = s003.measure_cross_term_subpixel(S, tau_us, fD_mHz, a0, a1, tau_bounds, fD_bounds)
            c12 = s003.measure_cross_term_subpixel(S, tau_us, fD_mHz, a1, a2, tau_bounds, fD_bounds)
            c02 = s003.measure_cross_term_subpixel(S, tau_us, fD_mHz, a0, a2, tau_bounds, fD_bounds)
            if c01.valid and c12.valid and c02.valid:
                d_null = (c01.tau_meas + c12.tau_meas - c02.tau_meas) * 1e3
                null_bg_deltas.append(float(d_null))
                null_bg_dt01.append(float((c01.tau_meas - p01) * 1e3))
                null_bg_dt12.append(float((c12.tau_meas - p12) * 1e3))
                null_bg_dt02.append(float((c02.tau_meas - p02) * 1e3))

            # (B) Exact-telescoping synthetic Gaussian cross-terms (delta_true === 0.000 ns)
            #     injected onto the REAL background S at local SNR = 5 (realistic) and SNR = 50 (high):
            for snr_mult, bucket in ((5.0, synth_low_deltas), (50.0, synth_high_deltas)):
                S_inj = S.copy()
                sig_t = 1.5 * d_tau
                sig_f = 1.5 * d_fD
                for (tp, fp) in [
                    (a1[0] - a0[0], a1[1] - a0[1]),
                    (a2[0] - a1[0], a2[1] - a1[1]),
                    (a2[0] - a0[0], a2[1] - a0[1]),
                ]:
                    ti = int(np.argmin(np.abs(tau_us - tp)))
                    fi = int(np.argmin(np.abs(fD_mHz - fp)))
                    t_sl = slice(max(0, ti - 8), min(len(tau_us), ti + 9))
                    f_sl = slice(max(0, fi - 8), min(len(fD_mHz), fi + 9))
                    loc_bg = float(np.median(S[f_sl, t_sl]))
                    TT, FF = np.meshgrid(tau_us[t_sl], fD_mHz[f_sl])
                    S_inj[f_sl, t_sl] += (snr_mult * max(loc_bg, 1e-12)) * np.exp(
                        -0.5 * (((TT - tp) / sig_t) ** 2 + ((FF - fp) / sig_f) ** 2)
                    )
                s01 = s003.measure_cross_term_subpixel(S_inj, tau_us, fD_mHz, a0, a1, tau_bounds, fD_bounds)
                s12 = s003.measure_cross_term_subpixel(S_inj, tau_us, fD_mHz, a1, a2, tau_bounds, fD_bounds)
                s02 = s003.measure_cross_term_subpixel(S_inj, tau_us, fD_mHz, a0, a2, tau_bounds, fD_bounds)
                if s01.valid and s12.valid and s02.valid:
                    bucket.append(float((s01.tau_meas + s12.tau_meas - s02.tau_meas) * 1e3))

    def summarize(arr):
        arr = np.asarray(arr, dtype=float)
        if len(arr) == 0:
            return {"n": 0}
        k_neg = int(np.sum(arr < 0))
        sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return {
            "n_valid_triplets": len(arr),
            "mean_delta_ns": float(np.mean(arr)),
            "median_delta_ns": float(np.median(arr)),
            "sem_ns": sem,
            "t_stat": float(np.mean(arr) / sem) if sem > 0 else 0.0,
            "frac_negative": float(np.mean(arr < 0)),
            "binomial_p": float(sstats.binomtest(k_neg, len(arr), 0.5).pvalue),
        }

    return {
        "n_npz_epochs_loaded": n_loaded,
        "pure_background_null_position": {
            **summarize(null_bg_deltas),
            "mean_dt01_ns": float(np.mean(null_bg_dt01)) if null_bg_dt01 else None,
            "mean_dt12_ns": float(np.mean(null_bg_dt12)) if null_bg_dt12 else None,
            "mean_dt02_ns": float(np.mean(null_bg_dt02)) if null_bg_dt02 else None,
        },
        "exact_telescoping_injection_snr5_on_real_bg": summarize(synth_low_deltas),
        "exact_telescoping_injection_snr50_on_real_bg": summarize(synth_high_deltas),
    }


def main():
    pe = json.loads((RESULTS / "step_003_closure_final_per_epoch_j0437.json").read_text())
    audit = forensic_triplet_audit(pe)
    inj = run_null_position_and_synthetic_injection(pe, max_epochs=150)

    out = {
        "step": "068",
        "title": "Null-position cross-term injection and central-ridge pull forensic audit",
        "forensic_triplet_audit": audit,
        "real_npz_null_and_injection_controls": inj,
        "provenance": {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "forensic_summary": {
            "frac_dup_any": audit["frac_exact_duplicate_any_pair"],
            "mean_dt_legs_ns": [audit["mean_t_minus_p_01_ns"], audit["mean_t_minus_p_12_ns"], audit["mean_t_minus_p_02_ns"]],
            "strata": audit["strata"],
        },
        "real_npz_controls": inj,
    }, indent=2))


if __name__ == "__main__":
    main()
