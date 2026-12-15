#!/usr/bin/env python3
"""STEP 075: PRODUCTION-CHAIN REFERENCE-GEOMETRY INJECTION VALIDATION

Corrects two remaining transfer-calibration gaps in Steps 071-072:

1. those steps validate the flattened Step 069 measurement chain, whereas the
   primary phase evidence uses the production Step 003 raw secondary-spectrum
   extraction; and
2. their support-constrained Doppler randomization excludes near-zero fD legs,
   while the real artifact-excluded association is concentrated in triplets
   containing an fD=0 reference leg.

This step therefore performs paired high-SNR injections through the production
Step 003 measurement logic on matched catalogue tau geometries: one strictly
off-axis Doppler geometry and one geometry containing an exact zero-Doppler
reference leg. The comparison calibrates whether the reference geometry is
measurable through the production chain. It is a transfer diagnostic, not by
itself physical confirmation.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/steps"))

import step_003_closure_delays_final as s003
from step_071_nonzero_injection_transfer_calibration import add_power_bump, circ_stats, lin_stats
from step_072_support_constrained_injection_validation import (
    fD_support_ok,
    load_epoch,
    sample_support_constrained_fd,
)

DATA_DIR = REPO / "data/secondary/j0437"
RESULTS = REPO / "results"
OUT = RESULTS / "step_075_production_reference_injection.json"
RNG_SEED = 750437


def angdiff(a, b):
    return float(np.angle(np.exp(1j * (a - b))))


def production_complex(Sc_raw, phase_pd):
    """Apply the production Step 003 pre-whitening correction."""
    if Sc_raw is None:
        return None
    Sc = Sc_raw.astype(np.complex128, copy=True)
    if not phase_pd:
        npad_l = Sc.shape[1]
        f_lam = np.fft.fftshift(np.fft.fftfreq(npad_l))
        H_pw = np.exp(1j * 2.0 * np.pi * f_lam) - 1.0
        dc_mask = np.abs(f_lam) > 1e-12
        U_pw = np.zeros_like(H_pw)
        U_pw[dc_mask] = H_pw[dc_mask] / np.abs(H_pw[dc_mask])
        Sc = Sc * np.conj(U_pw)[np.newaxis, :]
        Sc[:, ~dc_mask] = 0.0
    return Sc


def measure_production_legs(S, tau_us, fD_mHz, a0, a1, a2, tau_bounds, fD_bounds):
    c01 = s003.measure_cross_term_subpixel(S, tau_us, fD_mHz, a0, a1, tau_bounds, fD_bounds)
    c12 = s003.measure_cross_term_subpixel(S, tau_us, fD_mHz, a1, a2, tau_bounds, fD_bounds)
    c02 = s003.measure_cross_term_subpixel(S, tau_us, fD_mHz, a0, a2, tau_bounds, fD_bounds)
    valid = [bool(c01.valid), bool(c12.valid), bool(c02.valid)]
    if not all(valid):
        return None, valid, (c01, c12, c02)
    closure_ns = float((c01.tau_meas + c12.tau_meas - c02.tau_meas) * 1e3)
    return (c01, c12, c02, closure_ns), valid, (c01, c12, c02)


def production_phase_at(ct, Sc, tau_us, fD_mHz):
    f_idx = int(np.argmin(np.abs(fD_mHz - ct.fD_meas)))
    t_idx = int(np.argmin(np.abs(tau_us - ct.tau_meas)))
    f_start = max(0, f_idx - 1)
    f_end = min(len(fD_mHz), f_idx + 2)
    t_start = max(0, t_idx - 1)
    t_end = min(len(tau_us), t_idx + 2)
    return float(np.angle(np.mean(Sc[f_start:f_end, t_start:t_end])))


def sample_reference_fd(rng, bounds, margin, ridge_mask, zero_leg, max_trials=2000):
    """Sample a Doppler geometry with exactly one zero cross-term leg."""
    lo = float(bounds[0] + margin)
    hi = float(bounds[1] - margin)
    for trial in range(1, max_trials + 1):
        if zero_leg == "fD01":
            z = float(rng.uniform(lo, hi))
            x, y = 0.0, z
        elif zero_leg == "fD12":
            x = float(rng.uniform(lo, hi))
            y, z = 0.0, x
        else:  # fD02 == 0, so z=0 and y=-x
            x = float(rng.uniform(lo, hi))
            y, z = -x, 0.0
        vals = [x, y, z]
        if not fD_support_ok(vals, bounds, margin):
            continue
        # Keep the two nonzero legs separated from the ridge; the chosen leg is exactly zero.
        nonzero = [v for j, v in enumerate(vals) if j != ("fD01", "fD12", "fD02").index(zero_leg)]
        if min(abs(v) for v in nonzero) <= ridge_mask:
            continue
        return (x, z), trial
    return None, max_trials


def inject_power_and_measure(S_raw, tau_us, fD_mHz, positions, shifts_us, a0, a1, a2, bounds, snr, sig_t, sig_f):
    Si = S_raw.copy()
    amp = snr * float(np.median(S_raw))
    for (tp, fp), ds in zip(positions, shifts_us):
        add_power_bump(Si, tau_us, fD_mHz, tp + ds, fp, amp, sig_t, sig_f)
    return measure_production_legs(Si, tau_us, fD_mHz, a0, a1, a2, bounds[0], bounds[1])


def inject_complex_closure(Sc, tau_us, fD_mHz, positions, phases, snr, sig_t, sig_f):
    Sci = Sc.copy()
    bgc = float(np.median(np.abs(Sc)))
    for (tp, fp), ph in zip(positions, phases):
        ti = int(np.argmin(np.abs(tau_us - tp)))
        fi = int(np.argmin(np.abs(fD_mHz - fp)))
        t_sl = slice(max(0, ti - 8), min(len(tau_us), ti + 9))
        f_sl = slice(max(0, fi - 8), min(len(fD_mHz), fi + 9))
        TT, FF = np.meshgrid(tau_us[t_sl], fD_mHz[f_sl])
        env = np.exp(-0.5 * (((TT - tp) / sig_t) ** 2 + ((FF - fp) / sig_f) ** 2))
        Sci[f_sl, t_sl] += np.sqrt(snr) * bgc * np.sqrt(env) * np.exp(1j * ph)
    return Sci


def main():
    t0 = time.perf_counter()
    max_epochs = int(os.environ.get("STEP075_MAX_EPOCHS", "120"))
    n_triplets_per_epoch = int(os.environ.get("STEP075_TRIPLETS_PER_EPOCH", "1"))
    pe = json.loads((RESULTS / "step_003_closure_final_per_epoch_j0437.json").read_text())
    rng = np.random.default_rng(RNG_SEED)
    idxs = np.linspace(0, len(pe) - 1, min(max_epochs, len(pe)), dtype=int)
    zero_modes = ("fD01", "fD12", "fD02")
    rows = []
    nload = 0
    n_pairs = 0
    n_triplets_seen = 0

    for idx in idxs:
        ep = pe[int(idx)]
        ename = ep["epoch"]
        npz = DATA_DIR / f"{ename}.npz"
        if not npz.exists():
            matches = list(DATA_DIR.glob(f"{ename.replace('_secondary', '')}*.npz"))
            npz = matches[0] if matches else None
        if npz is None or not npz.exists():
            continue
        loaded = load_epoch(npz)
        if loaded is None:
            continue
        S_raw, tau_us, fD_mHz, arclets, Sc_raw, phase_pd = loaded
        Scp = production_complex(Sc_raw, phase_pd)
        if Scp is None:
            continue
        nload += 1
        tau_bounds = (float(np.min(tau_us)), float(np.max(tau_us)))
        fD_bounds = (float(np.min(fD_mHz)), float(np.max(fD_mHz)))
        bounds = (tau_bounds, fD_bounds)
        d_tau = float(np.median(np.abs(np.diff(tau_us))))
        d_fD = float(np.median(np.abs(np.diff(fD_mHz))))
        sig_t, sig_f = 1.2 * d_tau, 1.2 * d_fD
        ridge_mask_us = max(5 * d_tau, 0.020)
        fD_ridge_mask = max(3 * d_fD, 0.05)
        margin = s003.EDGE_MARGIN

        used = 0
        for t in ep.get("triplets", []):
            if used >= n_triplets_per_epoch:
                break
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
            n_triplets_seen += 1

            fd_off, ntry_off = sample_support_constrained_fd(rng, fD_bounds, margin, fD_ridge_mask)
            zero_leg = zero_modes[n_pairs % len(zero_modes)]
            fd_ref, ntry_ref = sample_reference_fd(rng, fD_bounds, margin, fD_ridge_mask, zero_leg)
            if fd_off is None or fd_ref is None:
                continue
            used += 1
            n_pairs += 1

            for geom_class, fd, ntry in (
                ("offaxis_control", fd_off, ntry_off),
                ("reference_fD0", fd_ref, ntry_ref),
            ):
                f1, f2 = fd
                y12 = f2 - f1
                positions = [(p01, f1), (p12, y12), (p02, f2)]
                a0 = np.array([0.0, 0.0, 1.0])
                a1 = np.array([p01, f1, 1.0])
                a2 = np.array([p02, f2, 1.0])
                snr = 50.0

                # Distributed -5 ns delay transfer through the raw production power extractor.
                delta_ns = -5.0
                delta_us = delta_ns / 1000.0
                shifts = (delta_us / 3.0, delta_us / 3.0, -delta_us / 3.0)
                out, leg_valid, cts = inject_power_and_measure(
                    S_raw, tau_us, fD_mHz, positions, shifts, a0, a1, a2, bounds, snr, sig_t, sig_f
                )
                drow = {
                    "test": "delay_distributed_minus5ns",
                    "geometry_class": geom_class,
                    "zero_leg": zero_leg if geom_class == "reference_fD0" else "none",
                    "epoch": ename,
                    "attempted": 1,
                    "leg_valid": leg_valid,
                    "snr_target": snr,
                    "n_fd_sampling_trials": int(ntry),
                }
                if out:
                    c01, c12, c02, meas = out
                    drow.update({
                        "meas_ns": meas,
                        "valid": 1,
                        "measured_global_snr_median": float(np.median([c01.snr, c12.snr, c02.snr])),
                    })
                rows.append(drow)

                # Nonzero phase closure through the production raw-power position
                # measurement plus production 3x3 complex-phase extraction.
                psi_true = 2.0 * np.pi / 3.0
                th = rng.uniform(-np.pi, np.pi, 3)
                phases = [th[1] - th[0], th[2] - th[1] + psi_true, th[2] - th[0]]
                zero_shifts = (0.0, 0.0, 0.0)
                out, leg_valid, cts = inject_power_and_measure(
                    S_raw, tau_us, fD_mHz, positions, zero_shifts, a0, a1, a2, bounds, snr, sig_t, sig_f
                )
                prow = {
                    "test": "phase_psi_2p094",
                    "geometry_class": geom_class,
                    "zero_leg": zero_leg if geom_class == "reference_fD0" else "none",
                    "epoch": ename,
                    "attempted": 1,
                    "leg_valid": leg_valid,
                    "snr_target": snr,
                    "n_fd_sampling_trials": int(ntry),
                }
                if out:
                    c01, c12, c02, _ = out
                    Sci = inject_complex_closure(Scp, tau_us, fD_mHz, positions, phases, snr, sig_t, sig_f)
                    ph1 = production_phase_at(c01, Sci, tau_us, fD_mHz)
                    ph2 = production_phase_at(c12, Sci, tau_us, fD_mHz)
                    ph3 = production_phase_at(c02, Sci, tau_us, fD_mHz)
                    psi = (ph1 + ph2 - ph3 + np.pi) % (2 * np.pi) - np.pi
                    prow.update({
                        "meas_rad": float(psi),
                        "valid": 1,
                        "measured_global_snr_median": float(np.median([c01.snr, c12.snr, c02.snr])),
                    })
                rows.append(prow)

    def aggregate(test, geom):
        sel = [r for r in rows if r["test"] == test and r["geometry_class"] == geom]
        vals = [r.get("meas_ns") for r in sel if "meas_ns" in r] if test.startswith("delay") else [r.get("meas_rad") for r in sel if "meas_rad" in r]
        if test.startswith("delay"):
            ans = lin_stats(vals, -5.0)
        else:
            ans = circ_stats(vals, 2.0 * np.pi / 3.0)
        ans["attempted"] = len(sel)
        ans["valid_measurements"] = len(vals)
        ans["acceptance_rate"] = float(len(vals) / len(sel)) if sel else 0.0
        ans["leg_failure_counts"] = {
            "leg01": int(sum(1 for r in sel if len(r.get("leg_valid", [])) > 0 and not r["leg_valid"][0])),
            "leg12": int(sum(1 for r in sel if len(r.get("leg_valid", [])) > 1 and not r["leg_valid"][1])),
            "leg02": int(sum(1 for r in sel if len(r.get("leg_valid", [])) > 2 and not r["leg_valid"][2])),
        }
        sm = [r["measured_global_snr_median"] for r in sel if "measured_global_snr_median" in r]
        ans["measured_global_snr_median"] = float(np.median(sm)) if sm else None
        return ans

    aggregates = {
        test + "_" + geom: aggregate(test, geom)
        for test in ("delay_distributed_minus5ns", "phase_psi_2p094")
        for geom in ("offaxis_control", "reference_fD0")
    }

    def usable(row, phase=False):
        if phase:
            return bool(row.get("acceptance_rate", 0) >= 0.80 and row.get("frac_abs_err_lt_0p5", 0) >= 0.80)
        return bool(row.get("acceptance_rate", 0) >= 0.80 and row.get("frac_abs_err_lt_1ns", 0) >= 0.80)

    gates = {
        "paired_injection_sample_completed": bool(n_pairs >= 40),
        "offaxis_control_delay_usable": usable(aggregates["delay_distributed_minus5ns_offaxis_control"]),
        "offaxis_control_phase_usable": usable(aggregates["phase_psi_2p094_offaxis_control"], phase=True),
        "reference_delay_transfer_calibrated": bool(aggregates["delay_distributed_minus5ns_reference_fD0"]["attempted"] >= 40),
        "reference_phase_transfer_calibrated": bool(aggregates["phase_psi_2p094_reference_fD0"]["attempted"] >= 40),
        "reference_delay_high_snr_usable": usable(aggregates["delay_distributed_minus5ns_reference_fD0"]),
        "reference_phase_high_snr_usable": usable(aggregates["phase_psi_2p094_reference_fD0"], phase=True),
    }

    out = {
        "step": 75,
        "title": "Production-chain reference-geometry injection validation",
        "rng_seed": RNG_SEED,
        "snr_target": 50.0,
        "n_epochs_loaded": nload,
        "n_catalog_tau_triplets_seen": n_triplets_seen,
        "n_paired_geometry_trials": n_pairs,
        "geometry_design": {
            "offaxis_control": "support-constrained randomized Doppler geometry with all legs away from fD=0",
            "reference_fD0": "matched catalogue tau geometry with exactly one exact-zero Doppler cross-term; zero leg cycles fD01/fD12/fD02",
            "pairing": "both classes use the same epoch and catalogue tau geometry within a trial",
        },
        "aggregates": aggregates,
        "validation_gates": gates,
        "n_validation_gates_passed": int(sum(gates.values())),
        "n_validation_gates_total": len(gates),
        "production_reference_transfer_supported": bool(
            gates["offaxis_control_delay_usable"]
            and gates["offaxis_control_phase_usable"]
            and gates["reference_delay_high_snr_usable"]
            and gates["reference_phase_high_snr_usable"]
        ),
        "runtime_seconds": float(time.perf_counter() - t0),
        "scientific_interpretation": (
            "This is the first direct high-SNR injection calibration of the production raw-spectrum "
            "measurement chain on reference-leg geometries. Passing reference gates mean the geometry that "
            "carries the real association can transmit nonzero closure through the production extractor. "
            "Failure does not prove the real association is artificial, but leaves its geometry transfer "
            "uncalibrated; success does not prove physical origin or independent replication."
        ),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "output": str(OUT),
        "n_paired_geometry_trials": n_pairs,
        "aggregates": aggregates,
        "validation_gates": gates,
        "production_reference_transfer_supported": out["production_reference_transfer_supported"],
    }, indent=2))


if __name__ == "__main__":
    main()
