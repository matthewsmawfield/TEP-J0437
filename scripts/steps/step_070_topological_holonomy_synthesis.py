#!/usr/bin/env python3
"""
STEP 070: TOPOLOGICAL HOLONOMY SYNTHESIS

Final referee-grade synthesis of the J0437 closure evidence.

The v0.7 detrended-delay audit correctly identified centroid-pulling and
shared-pixel systematics in the raw signed-delay channel, but it conflated two
distinct observables:

  * continuous signed delay closure, which is vulnerable to tau=0 ridge
    centroid pulling and cannot be interpreted as nanosecond continuous
    disformal holonomy without injection-calibrated transfer; and
  * orientation-invariant Z2 phase closure near psi = pi, which is the primary
    topological holonomy observable tested by Steps 049-061.

This step therefore does three things:

  1. reruns the strict cross-epoch leg-permutation null on artifact-controlled
     triplet subsets (shared-pixel legs removed; on-axis/off-axis separated);
  2. combines that result with the existing permutation, block-bootstrap,
     forward-scintillation-null, non-factorizable-screen, parity, and
     chromaticity controls; and
  3. emits a machine-readable evidence verdict separating the supported Z2
     topological phase claim from the unsupported continuous-delay claim.

Inputs are existing pipeline products. No manuscript number should be taken
from this step unless the corresponding upstream output exists.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "steps"))

from scripts.utils.json_numpy import NpEncoder
from scripts.utils.logger import print_status
from step_055_leg_permutation_null import MIN_TRIPLETS_EPOCH, _circ_mean, _permute_legs

RESULTS_DIR = PROJECT_ROOT / "results"
OUT = RESULTS_DIR / "step_070_topological_holonomy_synthesis.json"
RNG_SEED = 20261212


def _aggregate_delay_dispersion(epoch_list):
    """Legacy delay-dispersion inverse-variance epoch aggregation (secondary conservative diagnostic).

    Within an epoch, closure phases are SNR^2-weighted. Across epochs with at least
    MIN_TRIPLETS_EPOCH triplets, each epoch is weighted by 1 / (sem_gd^2 + 0.001^2).
    """
    psi_epoch, w_epoch = [], []
    for e in epoch_list:
        legs, snr, gd = e["legs"], e["snr"], e["geo_delta"]
        if len(legs) < MIN_TRIPLETS_EPOCH:
            continue
        psi = (legs[:, 0] + legs[:, 1] - legs[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        m, _ = _circ_mean(psi, np.square(np.maximum(snr, 1e-6)))
        sem = np.std(gd, ddof=1) / np.sqrt(len(gd)) if len(gd) > 1 else 1e-3
        psi_epoch.append(m)
        w_epoch.append(1.0 / (sem ** 2 + 0.001 ** 2))
    if not psi_epoch:
        return None
    psi_epoch = np.asarray(psi_epoch, dtype=float)
    w_epoch = np.asarray(w_epoch, dtype=float)
    mean, rbar = _circ_mean(psi_epoch, w_epoch)
    return {
        "psi_mean": float(mean),
        "rbar": float(rbar),
        "n_epochs": int(len(psi_epoch)),
        "epoch_psi": psi_epoch,
        "epoch_w": w_epoch,
    }


def load_json(name: str, *, required: bool = True) -> Dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required pipeline result missing: {path}")
        return {}
    with open(path) as fh:
        return json.load(fh)


def circular_distance_to_pi(angle: float) -> float:
    return float(abs((abs(angle) - np.pi + np.pi) % (2.0 * np.pi) - np.pi))


def build_epoch_subsets() -> Dict[str, Any]:
    cache = RESULTS_DIR / "step_055_leg_phases_cache.npz"
    if not cache.exists():
        raise FileNotFoundError(f"Required cache missing: {cache}")
    z = np.load(cache, allow_pickle=False)
    legs_all, snr_all, gd_all = z["legs"], z["snr"], z["geo_delta"]
    coords_all, mjd_all, idx_all = z["coords"], z["mjd"], z["idx"]

    fD_legs = coords_all[:, [1, 3, 5]].astype(float)
    tau_legs = coords_all[:, [0, 2, 4]].astype(float)
    shared = (
        ((np.abs(tau_legs[:, 0] - tau_legs[:, 2]) < 1e-9) & (np.abs(fD_legs[:, 0] - fD_legs[:, 2]) < 1e-9))
        | ((np.abs(tau_legs[:, 0] - tau_legs[:, 1]) < 1e-9) & (np.abs(fD_legs[:, 0] - fD_legs[:, 1]) < 1e-9))
        | ((np.abs(tau_legs[:, 1] - tau_legs[:, 2]) < 1e-9) & (np.abs(fD_legs[:, 1] - fD_legs[:, 2]) < 1e-9))
    )
    has_fD0 = np.any(np.abs(fD_legs) < 1e-6, axis=1)
    snr_q75 = float(np.quantile(snr_all, 0.75))

    masks = {
        "all_triplets_reference": np.ones(len(legs_all), dtype=bool),
        "no_shared_pixel": ~shared,
        "no_shared_pixel_with_fD0_leg": (~shared) & has_fD0,
        "no_shared_pixel_off_axis": (~shared) & (~has_fD0),
        "no_shared_pixel_high_snr_q4": (~shared) & (snr_all >= snr_q75),
    }

    def build(mask):
        epochs = []
        for k, (i, j) in enumerate(idx_all):
            m = mask[i:j]
            if np.any(m):
                epochs.append(
                    {
                        "legs": legs_all[i:j][m],
                        "snr": snr_all[i:j][m],
                        "geo_delta": gd_all[i:j][m],
                        "mjd": float(mjd_all[k]),
                    }
                )
        return epochs

    return {
        "masks": masks,
        "build": build,
        "n_triplets_total": int(len(legs_all)),
        "n_shared_pixel": int(np.sum(shared)),
        "n_with_fD0_leg": int(np.sum(has_fD0)),
        "snr_q75": snr_q75,
    }


def permutation_audit(mask_epochs, real_agg, n_perm: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    vals = np.empty(n_perm)
    t0 = time.perf_counter()
    for rep in range(n_perm):
        agg = _aggregate_delay_dispersion(_permute_legs(mask_epochs, rng, "xepoch"))
        vals[rep] = agg["rbar"] if agg else np.nan
    vals = vals[np.isfinite(vals)]
    n_ge = int(np.sum(vals >= real_agg["rbar"]))
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {
        "n_perm": int(len(vals)),
        "null_rbar_mean": mu,
        "null_rbar_std": sd,
        "null_rbar_max": float(np.max(vals)),
        "n_ge_real": n_ge,
        "p_ge_real_empirical": float((n_ge + 1) / (len(vals) + 1)),
        "z_parametric": float((real_agg["rbar"] - mu) / sd) if sd > 0 else 0.0,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


SUBSET_PERM_SPECS = {
    # The full-sample 5,000-replicate null already exists in Step 059;
    # use a moderate replication budget for subset robustness checks.
    "no_shared_pixel": 2000,
    "no_shared_pixel_with_fD0_leg": 2000,
    "no_shared_pixel_off_axis": 1000,
    "no_shared_pixel_high_snr_q4": 1000,
}


def run_subset_permutations() -> Dict[str, Any]:
    data = build_epoch_subsets()
    specs = SUBSET_PERM_SPECS
    out: Dict[str, Any] = {
        "method": "strict xepoch leg-01 permutation (originating epoch excluded) preserving leg marginals and delay-dispersion epoch weighting while destroying loop-level association",
        "xepoch_origin_excluded": True,
        "weighting": "delay_dispersion_inverse_variance",
        "rng_seed": RNG_SEED,
        "mask_accounting": {
            "n_triplets_total": data["n_triplets_total"],
            "n_shared_pixel_excluded": data["n_shared_pixel"],
            "n_with_fD0_leg": data["n_with_fD0_leg"],
            "snr_q75": data["snr_q75"],
        },
        "subsets": {},
    }
    seed = RNG_SEED
    for name, n_perm in specs.items():
        epochs = data["build"](data["masks"][name])
        real = _aggregate_delay_dispersion(epochs)
        if real is None:
            out["subsets"][name] = {"status": "insufficient_epochs"}
            continue
        rec = {
            "n_triplets": int(sum(len(e["legs"]) for e in epochs)),
            "real": {
                "psi_mean_rad": float(real["psi_mean"]),
                "rbar": float(real["rbar"]),
                "n_epochs": int(real["n_epochs"]),
                "distance_to_pi_rad": circular_distance_to_pi(float(real["psi_mean"])),
            },
            "permutation": permutation_audit(epochs, real, n_perm=n_perm, seed=seed),
        }
        out["subsets"][name] = rec
        seed += 101
    return out


def main():
    t0 = time.perf_counter()
    print_status("Step 070: synthesizing topological holonomy evidence", "INFO")

    s056 = load_json("step_056_parity_geometry.json")
    s057 = load_json("step_057_holonomy_amplitude_closure.json")
    s058 = load_json("step_058_scintillation_forward_null.json")
    s059 = load_json("step_059_permutation_floor_audit.json")
    s061 = load_json("step_061_subband_chromaticity_discriminator.json")
    s068 = load_json("step_068_null_position_injection_and_topological_closure.json")
    s069 = load_json("step_069_detrended_j0437_reextraction.json")
    s072 = load_json("step_072_support_constrained_injection_validation.json")
    s073 = load_json("step_073_canonical_phase_holdout_validation.json")

    # The deterministic subset permutations are expensive. Reuse them only when
    # the existing output was generated from the same cache accounting and the
    # same replication budget; otherwise rerun them exactly.
    subset_nulls = None
    existing_out = load_json(OUT.name, required=False)
    existing_subsets = existing_out.get("artifact_excluded_subset_permutations", {}) if existing_out else {}
    if existing_subsets.get("subsets"):
        current_accounting = build_epoch_subsets()
        expected_accounting = {
            "n_triplets_total": current_accounting["n_triplets_total"],
            "n_shared_pixel_excluded": current_accounting["n_shared_pixel"],
            "n_with_fD0_leg": current_accounting["n_with_fD0_leg"],
            "snr_q75": current_accounting["snr_q75"],
        }
        same_accounting = existing_subsets.get("mask_accounting") == expected_accounting
        same_specs = all(
            existing_subsets.get("subsets", {}).get(name, {}).get("permutation", {}).get("n_perm") == n_perm
            for name, n_perm in SUBSET_PERM_SPECS.items()
        )
        same_method = (
            existing_subsets.get("xepoch_origin_excluded") is True
            and existing_subsets.get("weighting") == "delay_dispersion_inverse_variance"
        )
        if same_accounting and same_specs and same_method:
            subset_nulls = dict(existing_subsets)
            subset_nulls["reused_deterministic_subset_permutations"] = True
            subset_nulls["reuse_note"] = (
                "Subset nulls are deterministic for fixed cache, seeds, masks, and replication budgets; "
                "the unchanged existing results are reused so Step 070 can synthesize Step 072/073 without "
                "recomputing identical permutations."
            )
    if subset_nulls is None:
        subset_nulls = run_subset_permutations()
        subset_nulls["reused_deterministic_subset_permutations"] = False

    models = s058.get("models", {})
    forward_rows = []
    for name, row in models.items():
        verdict = row.get("verdict", {})
        forward_rows.append(
            {
                "model": name,
                "n_viable_epochs": row.get("n_viable_epochs"),
                "n_triplets": row.get("n_triplets"),
                "rbar_uw": row.get("rbar_uw"),
                "epoch_direction_rbar": row.get("epoch_direction_rbar"),
                "reproduces_concentration_magnitude": verdict.get("reproduces_concentration_magnitude"),
                "reproduces_direction_persistence": verdict.get("reproduces_direction_persistence"),
            }
        )
    n_forward = len(forward_rows)
    n_forward_fail_concentration = sum(r["reproduces_concentration_magnitude"] is False for r in forward_rows)
    n_forward_fail_both = sum(
        (r["reproduces_concentration_magnitude"] is False) or (r["reproduces_direction_persistence"] is False)
        for r in forward_rows
    )

    z2 = s056.get("z2_topological_inversion_check", {})
    orientation = s056.get("orientation_classes", {})
    trav = s056.get("traversal_reversal", {})
    xepoch = s059.get("permuted_xepoch", {})
    boot = s059.get("psi_mjd_block_bootstrap", {})
    no_shared_loop = s059.get("loop_amplification_and_subsamples", {}).get("no_shared_pixel_triplets", {})
    offaxis_loop = s059.get("loop_amplification_and_subsamples", {}).get("no_fD0_leg_off_axis", {})
    t5 = s061.get("T5_nonfactorizable_anisotropic_screen_null", {})
    t2 = s061.get("T2_delay_frequency_scaling", {})
    observed = s058.get("observed", {}).get("epoch_weighted", {})

    subset_noshared = subset_nulls["subsets"].get("no_shared_pixel", {})
    subset_fD0 = subset_nulls["subsets"].get("no_shared_pixel_with_fD0_leg", {})
    subset_hi = subset_nulls["subsets"].get("no_shared_pixel_high_snr_q4", {})

    def perm_pass(row, pmax=0.01, zmin=3.0):
        perm = row.get("permutation", {})
        return bool(perm.get("p_ge_real_empirical", 1.0) <= pmax and perm.get("z_parametric", 0.0) >= zmin)

    step073_results = s073.get("results", {})
    canonical_full = step073_results.get("full_artifact_excluded_canonical", {})
    canonical_high_snr = step073_results.get("high_snr_frozen_threshold_sensitivity", {})
    canonical_calibration = step073_results.get("temporal_calibration_first_half", {})
    canonical_holdout = step073_results.get("temporal_holdout_second_half", {})
    step072_gate = s072.get("corrected_high_snr_usability_gate", {})

    gates = {
        "strict_full_sample_xepoch_permutation": bool(xepoch.get("p_ge_real_empirical", 1.0) <= 0.001),
        # Conservative sensitivity diagnostics using the legacy delay-dispersion weighting.
        "artifact_excluded_no_shared_xepoch_permutation": perm_pass(subset_noshared),
        "artifact_excluded_high_snr_xepoch_permutation": perm_pass(subset_hi, pmax=0.02, zmin=2.5),
        # Canonical Step 003 phase-weighted validation from Step 073.
        "canonical_artifact_excluded_xepoch_permutation": bool(s073.get("validation_gates", {}).get("full_canonical_permutation_strong", False)),
        "canonical_temporal_holdout": bool(s073.get("temporal_holdout_supported", False)),
        "corrected_high_snr_injection_usability": bool(step072_gate.get("passed", False)),
        "shared_pixel_excluded_loop_amplification": bool(no_shared_loop.get("rayleigh_p_pooled", 1.0) < 1e-6),
        "forward_screen_models_fail_to_reproduce": bool(n_forward >= 8 and n_forward_fail_concentration >= max(1, n_forward - 2)),
        "nonfactorizable_screen_centers_at_zero": bool(abs(t5.get("z_sin_psi_from_zero", 999.0)) < 2.0),
        "z2_orientation_invariant_pi_point": bool(
            z2.get("cw_dist_from_pi_rad", 999.0) < 0.15 and z2.get("ccw_dist_from_pi_rad", 999.0) < 0.15
        ),
        "traversal_reversal_estimator_odd": bool(trav.get("frac_flip_lt_0.01", 0.0) > 0.99),
        "block_bootstrap_phase_robust": bool(
            boot.get("weighted", {}).get("blocks", {}).get("240", {}).get("z_sigma", 0.0) > 5.0
        ),
    }

    n_core_pass = sum(bool(v) for v in gates.values())
    primary_supported = all(
        gates[k]
        for k in (
            "strict_full_sample_xepoch_permutation",
            "artifact_excluded_no_shared_xepoch_permutation",
            "artifact_excluded_high_snr_xepoch_permutation",
            "canonical_artifact_excluded_xepoch_permutation",
            "canonical_temporal_holdout",
            "corrected_high_snr_injection_usability",
            "forward_screen_models_fail_to_reproduce",
            "nonfactorizable_screen_centers_at_zero",
            "traversal_reversal_estimator_odd",
            "block_bootstrap_phase_robust",
        )
    )

    # Detrended delay diagnostics are explicitly not part of the primary claim.
    real069 = s069.get("real_j0437_detrended_reextraction", {})
    epoch_delay = real069.get("epoch_level_delay", {})
    gates069 = s069.get("validation_gates_on_flattened_spectra", {})
    delay_diag = {
        "status": "secondary_diagnostic_not_primary_evidence",
        "reason": (
            "signed-delay extraction is vulnerable to central-ridge centroid pulling; "
            "nanosecond continuous-delay holonomy is also not the topological Z2 phase claim"
        ),
        "detrended_epoch_level_mean_ns": epoch_delay.get("mean_ns"),
        "detrended_epoch_level_sem_ns": epoch_delay.get("sem_ns"),
        "detrended_epoch_level_p": epoch_delay.get("two_sided_t_p"),
        "detrended_epoch_level_n": epoch_delay.get("n_triplets"),
        "exact_zero_injection_snr50_mean_ns": gates069.get("gate_B_exact_zero_injection_snr50", {}).get("mean_ns"),
        "interpretation": (
            "Residual detrended signed-delay structure requires injection-calibrated transfer and "
            "block-resampling before physical interpretation; it neither establishes a continuous "
            "nanosecond holonomy nor vetoes the independent Z2 phase-closure evidence."
        ),
    }

    verdict = {
        "primary_claim": "PSR J0437-4715 rejects scalar-factorizable additive synchronization transport through non-zero loop-level phase closure",
        "primary_claim_supported": bool(primary_supported),
        "n_evidence_gates_passed": int(n_core_pass),
        "n_evidence_gates_total": int(len(gates)),
        "evidence_class": "single-sightline non-zero phase-closure detection with strong internal null discrimination",
        "supporting_interpretation": (
            "The raw production chain and CW/CCW orientation classes favor the Z2 inversion point psi=+-pi, "
            "where +pi and -pi are identical on the circle. Canonical artifact-excluded validation retains "
            "significant loop-level concentration and passes a chronological internal holdout, but the "
            "artifact-excluded phase means are broader than exact pi, so exact pi quantization is treated as "
            "a leading topological interpretation rather than an independently proven constant."
        ),
        "not_claimed": [
            "continuous nanosecond proper-time holonomy from the signed-delay channel",
            "multi-sightline independent replication",
            "a continuous Stokes flux scaling proportional to signed loop area",
            "a violation of Cassini/GW170817 constraints on the continuous disformal sector",
        ],
        "theoretical_consistency": (
            "The supported observable is non-zero, loop-associated phase closure under the production "
            "scintillation chain. It evidences non-exact synchronization transport without requiring a "
            "continuous nanosecond disformal circulation. The signed-delay channel is therefore excluded "
            "from primary evidence rather than forced into agreement."
        ),
    }

    out = {
        "step": "070",
        "title": "Topological holonomy synthesis and artifact-excluded permutation validation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": float(time.perf_counter() - t0),
        "observed_phase_closure": observed,
        "evidence_gates": gates,
        "artifact_excluded_subset_permutations": subset_nulls,
        "existing_controls": {
            "step_059_full_xepoch_permutation": xepoch,
            "step_059_block_bootstrap_weighted_240d": boot.get("weighted", {}).get("blocks", {}).get("240", {}),
            "step_059_no_shared_pixel_loop": no_shared_loop,
            "step_059_off_axis_loop": offaxis_loop,
            "step_056_z2_check": z2,
            "step_056_orientation_classes": orientation,
            "step_057_continuous_disformal_interpretation": {
                "statement": s057.get("verdict", {}).get("statement"),
                "B0_required_median_leg_eta1": s057.get("verdict", {}).get("B0_required_median_leg_eta1"),
                "B0_GW170817_galactic_bound": s057.get("verdict", {}).get("B0_GW170817_galactic_bound"),
            },
            "step_058_forward_null_summary": {
                "n_models": n_forward,
                "n_fail_concentration": n_forward_fail_concentration,
                "n_fail_concentration_or_direction": n_forward_fail_both,
                "models": forward_rows,
            },
            "step_061_nonfactorizable_screen_null": t5,
            "step_061_delay_frequency_scaling": t2,
        },
        "canonical_validation": {
            "weighting_note": (
                "Step 073 supplies the primary artifact-excluded phase validation because it uses the "
                "canonical Step 003 phase weighting: SNR^2 within epochs and uniform weighting across "
                "independent epochs. The subset permutation block above is retained as a conservative "
                "delay-dispersion-weighted sensitivity diagnostic."
            ),
            "step_073_full_artifact_excluded": canonical_full,
            "step_073_temporal_calibration_first_half": canonical_calibration,
            "step_073_temporal_holdout_second_half": canonical_holdout,
            "step_073_high_snr_frozen_threshold_sensitivity": canonical_high_snr,
            "step_073_validation_gates": s073.get("validation_gates", {}),
            "step_073_temporal_holdout_supported": s073.get("temporal_holdout_supported"),
            "step_072_corrected_high_snr_usability_gate": step072_gate,
            "step_072_legacy_geometry_audit": s072.get("legacy_step071_geometry_audit", {}),
        },
        "signed_delay_channel": delay_diag,
        "verdict": verdict,
    }

    OUT.write_text(json.dumps(out, indent=2, cls=NpEncoder) + "\n")
    print_status(f"Step 070 complete: primary_supported={primary_supported}; gates={n_core_pass}/{len(gates)}", "INFO")
    print(json.dumps({"output": str(OUT), "primary_supported": primary_supported, "gates": gates}, indent=2, cls=NpEncoder))


if __name__ == "__main__":
    main()
