"""Regression tests for the Step 072/073 validation repair chain."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with open(ROOT / "results" / name) as f:
        return json.load(f)


def test_step072_support_constrained_injection_gate_passes():
    d = load("step_072_support_constrained_injection_validation.json")
    audit = d["legacy_step071_geometry_audit"]
    assert audit["n_with_any_cross_term_outside_fD_support"] == 47
    assert audit["n_random_opposite_sign_geometries"] == 69
    gate = d["corrected_high_snr_usability_gate"]
    assert gate["passed"] is True
    delay = gate["postflat_distributed_delta_-5_snr50"]
    phase = gate["phase_psi_2.094_snr50"]
    assert delay["acceptance_rate"] == 1.0
    assert delay["valid_measurements"] == 69
    assert delay["frac_abs_err_lt_1ns"] >= 0.80
    assert phase["acceptance_rate"] == 1.0
    assert phase["frac_abs_err_lt_0p5"] >= 0.80


def test_step073_canonical_temporal_holdout_gates_pass():
    d = load("step_073_canonical_phase_holdout_validation.json")
    assert d["temporal_holdout_supported"] is True
    assert d["n_validation_gates_passed"] == d["n_validation_gates_total"] == 5
    full = d["results"]["full_artifact_excluded_canonical"]
    assert full["real"]["n_epochs"] == 1077
    assert abs(full["real"]["psi_mean_rad"] - (-2.756849346381416)) < 1e-12
    assert full["permutation"]["n_ge_real"] == 0
    assert full["permutation"]["z_parametric"] > 10.0
    cal = d["results"]["temporal_calibration_first_half"]
    hold = d["results"]["temporal_holdout_second_half"]
    assert cal["permutation"]["p_ge_real_empirical"] < 0.001
    assert hold["permutation"]["p_ge_real_empirical"] < 0.001
    assert cal["permutation"]["z_parametric"] > 9.0
    assert hold["permutation"]["z_parametric"] > 5.0
    high = d["results"]["high_snr_frozen_threshold_sensitivity"]
    assert high["permutation"]["z_parametric"] > 6.0
    alt = d["alternative_epoch_weighting"]["schemes"]
    assert abs(alt["within_epoch_rbar"]["psi_mean_rad"] - (-2.7321)) < 1e-4
    assert abs(alt["within_epoch_rbar"]["rbar"] - 0.2223) < 1e-4
    assert abs(alt["n_triplet"]["rbar"] - 0.2040) < 1e-4
    assert abs(alt["sqrt_n_triplet"]["rbar"] - 0.1990) < 1e-4
    stress = d["strict_null_stress_tests"]
    assert stress["multi_leg_xepoch_exclusion"]["total_n_ge_real"] == 0
    assert stress["global_without_replacement_derangements"]["total_n_ge_real"] == 0
    assert stress["uniform_donor_epoch_sampling"]["n_ge_real"] == 0
    assert stress["jointly_stratified_xepoch_permutations"]["total_n_ge_real"] == 0
    assert stress["jointly_stratified_xepoch_permutations"]["stratification"]["n_single_epoch_strata"] == 0


def test_step070_synthesis_consumes_corrected_validation():
    d = load("step_070_topological_holonomy_synthesis.json")
    assert d["verdict"]["primary_claim_supported"] is True
    gates = d["evidence_gates"]
    assert gates["canonical_artifact_excluded_xepoch_permutation"] is True
    assert gates["canonical_temporal_holdout"] is True
    assert gates["corrected_high_snr_injection_usability"] is True
    cv = d["canonical_validation"]
    assert cv["step_073_temporal_holdout_supported"] is True
    assert cv["step_072_corrected_high_snr_usability_gate"]["passed"] is True
    assert cv["step_073_full_artifact_excluded"]["permutation"]["z_parametric"] > 10.0
