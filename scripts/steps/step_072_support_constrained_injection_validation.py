#!/usr/bin/env python3
"""STEP 072: SUPPORT-CONSTRAINED INJECTION VALIDATION

Corrected calibration follow-up to Step 071.

Step 071 deliberately stress-tested nonzero-closure recovery on randomized
geometries, but it counted every impossible geometry as an estimator failure.
In particular, its opposite-sign random Doppler assignment often placed the
leg-12 cross-term outside the observed fD support. Those trials were edge
failures by construction rather than extraction failures.

This step keeps the same adversarial injection philosophy while censoring only
pre-measurement impossibilities: randomized geometries are accepted before
injection only when all three cross-term positions are inside the measured
tau/fD support, clear of the central ridges, and pairwise distinct enough to
avoid shared-pixel contamination. The extraction code itself is unchanged.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/steps"))

import step_069_detrended_j0437_reextraction as s69
import step_003_closure_delays_final as s003
from step_071_nonzero_injection_transfer_calibration import (
    add_power_bump,
    circ_stats,
    lin_stats,
    measure_triplet,
)

DATA_DIR = REPO / "data/secondary/j0437"
RESULTS = REPO / "results"
OUT = RESULTS / "step_072_support_constrained_injection_validation.json"
RNG_SEED = 20437


def fD_support_ok(vals, bounds, margin):
    return all(bounds[0] + margin <= float(v) <= bounds[1] - margin for v in vals)


def sample_support_constrained_fd(rng, bounds, margin, ridge_mask, max_trials=2000):
    """Sample x=fD01 and z=fD02, with y=fD12=z-x, all inside support.

    The sampled positions are cross-term Doppler coordinates, not physical
    arclet vertex coordinates. Pairwise distinctness is imposed because the
    primary artifact-controlled analysis excludes shared-pixel triplets.
    """
    lo = float(bounds[0] + margin)
    hi = float(bounds[1] - margin)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None, 0
    for trial in range(1, max_trials + 1):
        x = float(rng.uniform(lo, hi))
        z = float(rng.uniform(lo, hi))
        y = z - x
        vals = np.array([x, y, z], dtype=float)
        if not fD_support_ok(vals, bounds, margin):
            continue
        if np.min(np.abs(vals)) <= ridge_mask:
            continue
        pair_sep = min(abs(x - y), abs(x - z), abs(y - z))
        if pair_sep <= ridge_mask:
            continue
        return (x, z), trial
    return None, max_trials


def measure_legs(S, tau_us, fD_mHz, a0, a1, a2, bounds, d_tau, d_fD, bg):
    c01 = s69.fast_measure_cross_term_2d(S, tau_us, fD_mHz, a0, a1, bounds[0], bounds[1], d_tau, d_fD, bg)
    c12 = s69.fast_measure_cross_term_2d(S, tau_us, fD_mHz, a1, a2, bounds[0], bounds[1], d_tau, d_fD, bg)
    c02 = s69.fast_measure_cross_term_2d(S, tau_us, fD_mHz, a0, a2, bounds[0], bounds[1], d_tau, d_fD, bg)
    valid = [c01 is not None, c12 is not None, c02 is not None]
    if not all(valid):
        return None, valid
    closure_ns = float((c01["tau_meas"] + c12["tau_meas"] - c02["tau_meas"]) * 1e3)
    return (c01, c12, c02, closure_ns), valid


def load_epoch(npz):
    try:
        with np.load(npz, allow_pickle=False) as z:
            S_raw = z["secondary"].astype(float)
            tau_us = z["tau_us"].astype(float)
            fD_mHz = z["fD_mHz"].astype(float)
            arclets = z["arclets"].astype(float) if "arclets" in z else None
            Sc_raw = z["secondary_complex"].copy() if "secondary_complex" in z else None
            phase_pd = bool(z["phase_postdarkened"]) if "phase_postdarkened" in z else False
    except Exception:
        return None
    if S_raw.shape == (len(tau_us), len(fD_mHz)):
        S_raw = S_raw.T
        if Sc_raw is not None and Sc_raw.shape == (len(tau_us), len(fD_mHz)):
            Sc_raw = Sc_raw.T
    if S_raw.shape != (len(fD_mHz), len(tau_us)) or arclets is None or len(arclets) < 3:
        return None
    return S_raw, tau_us, fD_mHz, arclets, Sc_raw, phase_pd


def main():
    t0 = time.perf_counter()
    pe = json.loads((RESULTS / "step_003_closure_final_per_epoch_j0437.json").read_text())
    rng = np.random.default_rng(RNG_SEED)
    legacy_rng = np.random.default_rng(90437)
    idxs = np.linspace(0, len(pe) - 1, 120, dtype=int)

    rows = []
    phase_rows = []
    rawscale = []
    geometry_rows = []
    nload = 0
    n_base_candidates = 0
    n_support_geometries = 0
    legacy_outside = 0
    legacy_total = 0
    rejection_reason_counts = {
        "insufficient_arclets_or_unloadable_epoch": 0,
        "tau_ridge_or_catalog_geometry_rejected": 0,
        "no_support_constrained_fd_geometry": 0,
    }

    for idx in idxs:
        ep = pe[int(idx)]
        ename = ep["epoch"]
        npz = DATA_DIR / f"{ename}.npz"
        if not npz.exists():
            matches = list(DATA_DIR.glob(f"{ename.replace('_secondary', '')}*.npz"))
            npz = matches[0] if matches else None
        if npz is None or not npz.exists():
            rejection_reason_counts["insufficient_arclets_or_unloadable_epoch"] += 1
            continue
        loaded = load_epoch(npz)
        if loaded is None:
            rejection_reason_counts["insufficient_arclets_or_unloadable_epoch"] += 1
            continue
        S_raw, tau_us, fD_mHz, arclets, Sc_raw, phase_pd = loaded
        nload += 1
        S_flat = s69.flatten_secondary_spectrum(S_raw)
        Sc, Sc_base, grid_meta = s69.prepare_complex_spectra(Sc_raw, phase_pd)
        tau_bounds = (float(np.min(tau_us)), float(np.max(tau_us)))
        fD_bounds = (float(np.min(fD_mHz)), float(np.max(fD_mHz)))
        d_tau = float(np.median(np.abs(np.diff(tau_us))))
        d_fD = float(np.median(np.abs(np.diff(fD_mHz))))
        sig_t, sig_f = 1.2 * d_tau, 1.2 * d_fD
        ridge_mask_us = max(5 * d_tau, 0.020)
        fD_ridge_mask = max(3 * d_fD, 0.05)
        margin = s003.EDGE_MARGIN
        fD_span = fD_bounds[1] - fD_bounds[0]

        accepted_this_epoch = False
        for t in ep.get("triplets", []):
            i0, i1, i2 = t["triplet"]
            if max(i0, i1, i2) >= len(arclets):
                continue
            aa0, aa1, aa2 = arclets[i0], arclets[i1], arclets[i2]
            p01 = float(aa1[0] - aa0[0])
            p12 = float(aa2[0] - aa1[0])
            p02 = float(aa2[0] - aa0[0])
            if min(abs(p01), abs(p12), abs(p02)) <= ridge_mask_us:
                continue
            if not fD_support_ok([p01, p12, p02], tau_bounds, margin):
                continue
            n_base_candidates += 1

            legacy_f1 = float(legacy_rng.choice([-1.0, 1.0]) * legacy_rng.uniform(0.18 * fD_span, 0.38 * fD_span))
            legacy_f2 = float(-np.sign(legacy_f1) * legacy_rng.uniform(0.18 * fD_span, 0.38 * fD_span))
            legacy_total += 1
            if not fD_support_ok([legacy_f1, legacy_f2 - legacy_f1, legacy_f2], fD_bounds, margin):
                legacy_outside += 1

            fd_sample, n_fd_trials = sample_support_constrained_fd(
                rng, fD_bounds, margin, fD_ridge_mask
            )
            if fd_sample is None:
                rejection_reason_counts["no_support_constrained_fd_geometry"] += 1
                continue
            f1, f2 = fd_sample
            y12 = f2 - f1
            a0 = np.array([0.0, 0.0, 1.0])
            a1 = np.array([p01, f1, 1.0])
            a2 = np.array([p02, f2, 1.0])
            n_support_geometries += 1
            accepted_this_epoch = True
            geometry_rows.append(
                {
                    "epoch": ename,
                    "mjd": float(ep.get("mjd", np.nan)),
                    "p01_us": p01,
                    "p12_us": p12,
                    "p02_us": p02,
                    "fD01_mHz": f1,
                    "fD12_mHz": y12,
                    "fD02_mHz": f2,
                    "n_fd_sampling_trials": int(n_fd_trials),
                    "tau_step_us": d_tau,
                    "fD_step_mHz": d_fD,
                }
            )

            for delta_ns in (-2.5, -5.0, -10.0):
                delta_us = delta_ns / 1000.0
                geometries = {
                    "concentrated": [(p01, f1), (p12 + delta_us, y12), (p02, f2)],
                    "distributed": [
                        (p01 + delta_us / 3.0, f1),
                        (p12 + delta_us / 3.0, y12),
                        (p02 - delta_us / 3.0, f2),
                    ],
                }
                for realization, legs in geometries.items():
                    for snr in (5.0, 50.0):
                        Si = S_flat.copy()
                        for tp, fp in legs:
                            add_power_bump(Si, tau_us, fD_mHz, tp, fp, snr, sig_t, sig_f)
                        out, leg_valid = measure_legs(
                            Si, tau_us, fD_mHz, a0, a1, a2,
                            (tau_bounds, fD_bounds), d_tau, d_fD, float(np.median(Si))
                        )
                        base = {
                            "route": "postflat",
                            "realization": realization,
                            "delta_true_ns": delta_ns,
                            "snr": snr,
                            "attempted": 1,
                            "leg_valid": leg_valid,
                        }
                        if out:
                            c01, c12, c02, meas = out
                            base.update({"meas_ns": meas, "snr_legs": [c01["snr"], c12["snr"], c02["snr"]], "valid": 1})
                        rows.append(base)

                        Sr = S_raw.copy()
                        raw_amp = snr * float(np.median(S_raw))
                        for tp, fp in legs:
                            add_power_bump(Sr, tau_us, fD_mHz, tp, fp, raw_amp, sig_t, sig_f)
                        Srflat = s69.flatten_secondary_spectrum(Sr)
                        out, leg_valid = measure_legs(
                            Srflat, tau_us, fD_mHz, a0, a1, a2,
                            (tau_bounds, fD_bounds), d_tau, d_fD, float(np.median(Srflat))
                        )
                        base = {
                            "route": "raw_then_flat",
                            "realization": realization,
                            "delta_true_ns": delta_ns,
                            "snr": snr,
                            "attempted": 1,
                            "leg_valid": leg_valid,
                        }
                        if out:
                            c01, c12, c02, meas = out
                            base.update({"meas_ns": meas, "snr_legs": [c01["snr"], c12["snr"], c02["snr"]], "valid": 1})
                            rawscale.append({"snr_target": snr, "snr_meas_median": float(np.median([c01["snr"], c12["snr"], c02["snr"]]))})
                        rows.append(base)

            if Sc_base is not None:
                for psi_true in (np.pi / 3.0, 2.0 * np.pi / 3.0):
                    th = rng.uniform(-np.pi, np.pi, 3)
                    ph01 = th[1] - th[0]
                    ph12 = th[2] - th[1] + psi_true
                    ph02 = th[2] - th[0]
                    for snr in (5.0, 50.0):
                        attempt = {"psi_true_rad": float(psi_true), "snr": snr, "attempted": 1}
                        Scbi = Sc_base.copy()
                        for tp, fp, ph in ((p01, f1, ph01), (p12, y12, ph12), (p02, f2, ph02)):
                            ti = int(np.argmin(np.abs(tau_us - tp)))
                            fi = int(np.argmin(np.abs(fD_mHz - fp)))
                            t_sl = slice(max(0, ti - 8), min(len(tau_us), ti + 9))
                            f_sl = slice(max(0, fi - 8), min(len(fD_mHz), fi + 9))
                            TT, FF = np.meshgrid(tau_us[t_sl], fD_mHz[f_sl])
                            env = np.exp(-0.5 * (((TT - tp) / sig_t) ** 2 + ((FF - fp) / sig_f) ** 2))
                            bgc = float(np.median(np.abs(Sc_base)))
                            Scbi[f_sl, t_sl] += np.sqrt(snr) * bgc * np.sqrt(env) * np.exp(1j * ph)
                        Si = S_flat.copy()
                        for tp, fp in ((p01, f1), (p12, y12), (p02, f2)):
                            add_power_bump(Si, tau_us, fD_mHz, tp, fp, snr, sig_t, sig_f)
                        out, leg_valid = measure_legs(
                            Si, tau_us, fD_mHz, a0, a1, a2,
                            (tau_bounds, fD_bounds), d_tau, d_fD, float(np.median(Si))
                        )
                        attempt["leg_valid"] = leg_valid
                        if out:
                            c01, c12, c02, _ = out
                            npad_t, npad_l, t_mid, l_mid, f_time, f_lam = grid_meta
                            Sc_inj = Scbi * np.exp(-1j * 2 * np.pi * (f_time[:, None] * t_mid + f_lam[None, :] * l_mid))
                            p1 = s69.extract_phases_multi(Sc_inj, Scbi, grid_meta, c01)[3]
                            p2 = s69.extract_phases_multi(Sc_inj, Scbi, grid_meta, c12)[3]
                            p3 = s69.extract_phases_multi(Sc_inj, Scbi, grid_meta, c02)[3]
                            psi = s69.wrap_closure(p1, p2, p3)
                            if np.isfinite(psi):
                                attempt["meas_rad"] = float(psi)
                                attempt["valid"] = 1
                        phase_rows.append(attempt)
            break
        if not accepted_this_epoch:
            rejection_reason_counts["tau_ridge_or_catalog_geometry_rejected"] += 1

    delay_agg = {}
    for route in ("postflat", "raw_then_flat"):
        for realization in ("concentrated", "distributed"):
            for delta in (-2.5, -5.0, -10.0):
                for snr in (5.0, 50.0):
                    sel = [
                        r for r in rows
                        if r["route"] == route and r["realization"] == realization
                        and r["delta_true_ns"] == delta and r["snr"] == snr
                    ]
                    vals = [r["meas_ns"] for r in sel if "meas_ns" in r]
                    key = f"{route}_{realization}_delta_{delta:g}_snr{snr:g}"
                    delay_agg[key] = lin_stats(vals, delta)
                    delay_agg[key]["attempted"] = len(sel)
                    delay_agg[key]["valid_measurements"] = len(vals)
                    delay_agg[key]["acceptance_rate"] = float(len(vals) / len(sel)) if sel else 0.0
                    delay_agg[key]["leg_failure_counts"] = {
                        "leg01": int(sum(1 for r in sel if not r.get("leg_valid", [True])[0])),
                        "leg12": int(sum(1 for r in sel if len(r.get("leg_valid", [])) > 1 and not r["leg_valid"][1])),
                        "leg02": int(sum(1 for r in sel if len(r.get("leg_valid", [])) > 2 and not r["leg_valid"][2])),
                    }

    phase_agg = {}
    for psi in (np.pi / 3.0, 2.0 * np.pi / 3.0):
        for snr in (5.0, 50.0):
            sel = [r for r in phase_rows if abs(r["psi_true_rad"] - psi) < 1e-9 and r["snr"] == snr]
            vals = [r["meas_rad"] for r in sel if "meas_rad" in r]
            key = f"phase_psi_{psi:.3f}_snr{snr:g}"
            phase_agg[key] = circ_stats(vals, psi)
            phase_agg[key]["attempted"] = len(sel)
            phase_agg[key]["valid_measurements"] = len(vals)
            phase_agg[key]["acceptance_rate"] = float(len(vals) / len(sel)) if sel else 0.0

    scale = {}
    for snr in (5.0, 50.0):
        vals = [x["snr_meas_median"] for x in rawscale if x["snr_target"] == snr]
        scale[str(snr)] = {
            "n": len(vals),
            "median_measured_flat_snr": float(np.median(vals)) if vals else None,
            "q10_q90": [float(x) for x in np.quantile(vals, [0.1, 0.9])] if vals else None,
        }

    postflat_hi = delay_agg.get("postflat_distributed_delta_-5_snr50", {})
    phase_hi = phase_agg.get("phase_psi_2.094_snr50", {})
    corrected_high_snr_usable = bool(
        postflat_hi.get("acceptance_rate", 0.0) >= 0.80
        and postflat_hi.get("frac_abs_err_lt_1ns", 0.0) >= 0.80
        and phase_hi.get("acceptance_rate", 0.0) >= 0.80
        and phase_hi.get("frac_abs_err_lt_0p5", 0.0) >= 0.80
    )

    out = {
        "step": 72,
        "title": "Support-constrained nonzero-injection validation",
        "rng_seed": RNG_SEED,
        "n_epochs_loaded": int(nload),
        "n_base_catalog_geometry_candidates": int(n_base_candidates),
        "n_support_constrained_geometries": int(n_support_geometries),
        "rejection_reason_counts": rejection_reason_counts,
        "legacy_step071_geometry_audit": {
            "n_random_opposite_sign_geometries": int(legacy_total),
            "n_with_any_cross_term_outside_fD_support": int(legacy_outside),
            "outside_support_rate": float(legacy_outside / legacy_total) if legacy_total else None,
            "interpretation": "out-of-support randomized injections are pre-measurement impossibilities and must not count as extraction failures",
        },
        "geometry_rows_preview": geometry_rows[:10],
        "delay_recovery": delay_agg,
        "phase_recovery": phase_agg,
        "raw_injection_snr_scaling": scale,
        "corrected_high_snr_usability_gate": {
            "passed": corrected_high_snr_usable,
            "criteria": "postflat distributed -5 ns SNR50 acceptance >=0.80 and >=80% within 1 ns; phase psi=2.094 SNR50 acceptance >=0.80 and >=80% within 0.5 rad",
            "postflat_distributed_delta_-5_snr50": postflat_hi,
            "phase_psi_2.094_snr50": phase_hi,
        },
        "runtime_seconds": float(time.perf_counter() - t0),
        "scientific_interpretation": "This output calibrates extraction transfer on physically observable support-constrained geometries. It corrects Step 071's acceptance denominator; it does not by itself prove temporal stability, independent replication, or the physical origin of the observed closure.",
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["corrected_high_snr_usability_gate"], indent=2))


if __name__ == "__main__":
    main()
