#!/usr/bin/env python3
"""
sync_manuscript_headlines.py
============================

Regenerate the canonical headline-value registry from the pipeline result
JSONs and rebuild the manuscript markdown from the site components.

This is the first half of the release guardrail pair documented in
scripts/README.md:

    PYTHONPATH=. python scripts/sync_manuscript_headlines.py
    PYTHONPATH=. python scripts/audit_manuscript_consistency.py

Outputs
-------
results/headline_values.json
    Canonical registry mapping each headline quantity to its value (read
    from the result JSONs) and the formatted strings that are expected to
    appear in the manuscript. Consumed by audit_manuscript_consistency.py.

E16-TEP-J0437-v0.7-Sintra.md (and site/dist)
    Rebuilt from site/components via `npm run build:markdown` when npm is
    available; skipped with a warning otherwise.

Usage
-----
    PYTHONPATH=. python scripts/sync_manuscript_headlines.py
    PYTHONPATH=. python scripts/sync_manuscript_headlines.py --no-build
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load(name):
    with open(RESULTS / name) as f:
        return json.load(f)


def build_registry():
    """Extract the canonical headline values from the result JSONs."""
    s3 = load("step_003_closure_final_summary_j0437.json")
    s48 = load("step_048_cmb_dipole_frame_analysis.json")
    s61 = load("step_061_subband_chromaticity_discriminator.json")
    s72 = load("step_072_support_constrained_injection_validation.json")
    s73 = load("step_073_canonical_phase_holdout_validation.json")

    j0437 = s48["J0437-4715"] if "J0437-4715" in s48 else s48.get("j0437", {})
    t4_bands = s61["T4_wideband_3band_parkes_dr2"]["bands"]

    registry = {
        "psi_uniform_rad": {
            "value": s3["phase_closure_mean_rad"],
            "expect": ["+3.0752", "3.0752"],
            "source": "step_003_closure_final_summary_j0437.json:phase_closure_mean_rad",
        },
        "psi_circ_se_rad": {
            "value": s3.get("phase_closure_circ_se_rad"),
            "expect": ["0.0450"],
            "source": "step_003_closure_final_summary_j0437.json:phase_closure_circ_se_rad",
        },
        "psi_rbar": {
            "value": s3.get("phase_closure_rbar", s3.get("rbar")),
            "expect": ["0.3315"],
            "source": "step_003_closure_final_summary_j0437.json:rbar",
        },
        "rayleigh_z": {
            "value": s3.get("phase_closure_rayleigh_z"),
            "expect": ["240.19"],
            "source": "step_003_closure_final_summary_j0437.json:rayleigh_z",
        },
        "rayleigh_p": {
            "value": s3.get("phase_closure_rayleigh_p"),
            "expect": ["6.99"],
            "source": "step_003_closure_final_summary_j0437.json:rayleigh_p",
        },
        "psi_weighted_rad": {
            "value": j0437.get("weighted", {}).get("psi_rad")
            or j0437.get("psi_weighted_rad"),
            "expect": ["-3.133", "\u22123.133"],
            "source": "step_048_cmb_dipole_frame_analysis.json (J0437 weighted)",
        },
        "band_20cm_ratio": {
            "value": s61["T4_wideband_3band_parkes_dr2"]["ratio_20_over_10"]["ratio"]
            if "ratio_20_over_10" in s61["T4_wideband_3band_parkes_dr2"]
            else None,
            "expect": ["2.391"],
            "source": "step_061 T4 ratio 20cm/10cm",
        },
        "band_50cm_ratio": {
            "value": None,
            "expect": ["4.655"],
            "source": "step_061 T4 ratio 50cm/10cm",
        },
        "band_epoch_means": {
            "value": {
                k: v.get("psi_epoch_weighted_rad")
                for k, v in t4_bands.items()
            },
            "expect": ["+3.123", "-3.018", "+2.703", "\u22123.018"],
            "source": "step_061 T4 band epoch-weighted means",
        },
        "artifact_excluded_canonical_psi_rad": {
            "value": s73["results"]["full_artifact_excluded_canonical"]["real"]["psi_mean_rad"],
            "expect": ["-2.7568"],
            "source": "step_073 full artifact-excluded canonical phase mean",
        },
        "artifact_excluded_canonical_rbar": {
            "value": s73["results"]["full_artifact_excluded_canonical"]["real"]["rbar"],
            "expect": ["0.1915"],
            "source": "step_073 full artifact-excluded canonical Rbar",
        },
        "artifact_excluded_canonical_perm_z": {
            "value": s73["results"]["full_artifact_excluded_canonical"]["permutation"]["z_parametric"],
            "expect": [f"{s73['results']['full_artifact_excluded_canonical']['permutation']['z_parametric']:.2f}"],
            "source": "step_073 full artifact-excluded canonical permutation z",
        },
        "artifact_excluded_highsnr_psi_rad": {
            "value": s73["results"]["high_snr_frozen_threshold_sensitivity"]["real"]["psi_mean_rad"],
            "expect": ["-2.5350"],
            "source": "step_073 high-SNR sensitivity phase mean",
        },
        "artifact_excluded_highsnr_rbar": {
            "value": s73["results"]["high_snr_frozen_threshold_sensitivity"]["real"]["rbar"],
            "expect": ["0.2467"],
            "source": "step_073 high-SNR sensitivity Rbar",
        },
        "artifact_excluded_highsnr_perm_z": {
            "value": s73["results"]["high_snr_frozen_threshold_sensitivity"]["permutation"]["z_parametric"],
            "expect": [f"{s73['results']['high_snr_frozen_threshold_sensitivity']['permutation']['z_parametric']:.2f}"],
            "source": "step_073 high-SNR sensitivity permutation z",
        },
        "temporal_calibration_perm_z": {
            "value": s73["results"]["temporal_calibration_first_half"]["permutation"]["z_parametric"],
            "expect": [f"{s73['results']['temporal_calibration_first_half']['permutation']['z_parametric']:.2f}"],
            "source": "step_073 temporal calibration permutation z",
        },
        "temporal_holdout_perm_z": {
            "value": s73["results"]["temporal_holdout_second_half"]["permutation"]["z_parametric"],
            "expect": [f"{s73['results']['temporal_holdout_second_half']['permutation']['z_parametric']:.2f}"],
            "source": "step_073 temporal holdout permutation z",
        },
        "support_constrained_highsnr_acceptance": {
            "value": s72["corrected_high_snr_usability_gate"]["postflat_distributed_delta_-5_snr50"]["acceptance_rate"],
            "expect": ["69/69"],
            "source": "step_072 support-constrained high-SNR injection acceptance",
        },
        "support_constrained_delay_median_error_ns": {
            "value": s72["corrected_high_snr_usability_gate"]["postflat_distributed_delta_-5_snr50"]["median_error_ns"],
            "expect": ["+0.070", "0.070"],
            "source": "step_072 distributed -5 ns median transfer error",
        },
        "M_cl_ns": {
            "value": s3.get("H_magnitude_ns"),
            "expect": [f"{s3['H_magnitude_ns']:.3f}"],
            "source": "step_003_closure_final_summary_j0437.json:H_magnitude_ns",
        },
        "H_noise_bias_ns": {
            "value": s3.get("H_noise_bias_ns"),
            "expect": [f"{s3['H_noise_bias_ns']:.3f}"],
            "source": "step_003_closure_final_summary_j0437.json:H_noise_bias_ns",
        },
        "H_excess_ns": {
            "value": s3.get("H_excess_ns"),
            "expect": [f"{s3['H_excess_ns']:.3f}"],
            "source": "step_003_closure_final_summary_j0437.json:H_excess_ns",
        },
        "H_trim_magnitude_ns": {
            "value": s3.get("H_trim_magnitude_ns"),
            "expect": [f"{s3['H_trim_magnitude_ns']:.3f}"],
            "source": "step_003_closure_final_summary_j0437.json:H_trim_magnitude_ns",
        },
    }
    return registry


def main(force=False, no_build=False):
    registry = build_registry()
    out = RESULTS / "headline_values.json"
    out.write_text(json.dumps(registry, indent=2))
    print(f"[sync] canonical registry written: {out} ({len(registry)} quantities)")

    if no_build:
        print("[sync] --no-build: skipping site markdown rebuild")
        return True

    site = ROOT / "site"
    try:
        proc = subprocess.run(
            ["npm", "run", "build:markdown"],
            cwd=site,
            capture_output=True,
            text=True,
            timeout=600,
        )
        tail = "\n".join(proc.stdout.strip().splitlines()[-4:])
        print(tail)
        if proc.returncode != 0:
            print("[sync] WARNING: site build returned non-zero", file=sys.stderr)
            return False
    except FileNotFoundError:
        print("[sync] WARNING: npm not found; skipping markdown rebuild "
              "(run `npm run build:markdown` in site/ manually)", file=sys.stderr)
    print("[sync] done. Now run: PYTHONPATH=. python scripts/audit_manuscript_consistency.py")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true",
                    help="only refresh the canonical registry, skip the site build")
    ap.add_argument("--force", action="store_true", help="accepted for pipeline compatibility")
    args = ap.parse_args()
    ok = main(force=args.force, no_build=args.no_build)
    sys.exit(0 if ok else 1)
