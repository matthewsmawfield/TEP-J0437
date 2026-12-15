# Temporal Equivalence Principle: Synchronization Holonomy in Pulsar Scintillation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19454619.svg)](https://doi.org/10.5281/zenodo.19454619)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![TEP-J0437: Pulsar Scintillation](site/public/image.webp)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.7 (Sintra)  
**First published:** 17 May 2026 · **Last updated:** 15 December 2026
**Status:** Preprint  
**DOI:** [10.5281/zenodo.19454619](https://doi.org/10.5281/zenodo.19454619)  
**Website:** [https://mlsmawfield.com/tep/j0437/](https://mlsmawfield.com/tep/j0437/)  
**Paper Series:** TEP Series · Group E (V. Pulsars, Astrophysical Clocks & Distance-Ladder Tests) · Paper 16 (`E16`)

## Abstract

<!-- Generated from site/components/0_abstract.html; update the manuscript source, then run tools/sync_current_corpus_readmes.py. -->

The scalar-factorizable thin-screen delay model assigns each scattered ray an additive scalar delay. In this model, differential phases and delays around a closed triplet cancel identically. Each ray enters the sum once with each sign, so \(\tau_{ij}+\tau_{jk}+\tau_{ki}=0\).

The Temporal Equivalence Principle (TEP) permits non-exact proper-time transport in dilute, unscreened environments, making closed-loop synchronization holonomy a direct falsification target. This paper tests that additive-transport null across a 15-pulsar scintillation archive centered on PSR J0437-4715 (1,391 closure-capable Parkes/PPTA epochs; 1,093 independent epochs; 19,167 raw triplets), with PSR J1603-7202, ten Jiamusi pulsars, and three MeerKAT pulsars supplying secondary geometric and noise-floor controls.

The primary test asks whether the three phase differences sum to zero modulo \(2\pi\). For PSR J0437-4715 the epoch-weighted mean closure phase is \(\bar{\psi}=+3.0752\) rad with \(\bar R=0.3315\), Rayleigh \(Z=240.19\) (\(p=6.99\times10^{-53}\)) across 1,093 independent epochs.

This concentration is not explained by leg marginals or epoch weighting: the strict cross-epoch leg-permutation null gives empirical \(p<2.0\times10^{-4}\) (\(z=5.96\) relative to the permutation distribution), while an MJD-ordered contiguous 240-epoch block bootstrap (spanning several years, not 240 days) leaves the weighted mean phase significant at \(24.4\sigma\). Ten standard-scintillation forward nulls—including noise-only, one-screen, multi-screen, curved-arc, persistent-arclet, and scrambled-screen families—fail to reproduce both the concentration magnitude and the epoch-direction persistence. A non-factorizable anisotropic multi-sub-image screen simulation remains centered at zero (\(\langle\sin\psi\rangle=0.0083\), \(1.38\sigma\) from zero), rather than at the observed nonzero closure.

The raw signed-delay channel is not used as primary evidence. Real-spectrum injection shows that unflattened local peak picking suffers strong centroid pulling toward the bright \(\tau=0\) ridge and that 14.6% of raw triplets contain duplicate-leg pixel snaps. After removal of every shared-pixel triplet, Step 073 applies the canonical Step 003 phase weighting—\(\mathrm{SNR}²\) within epochs and uniform weighting across independent epochs—rather than the delay-dispersion weighting appropriate only to the secondary delay diagnostic. The artifact-excluded canonical closure is \(\bar\psi=-2.7568\) rad with \(\bar R=0.1915\) across 1,077 epochs; no replicate in 2,000 strict cross-epoch permutations reaches the real concentration (empirical \(p<5.0\times10^{-4}\), \(z=10.41\)). The frozen high-SNR sensitivity subset gives \(\bar\psi=-2.5350\) rad, \(\bar R=0.2467\), empirical \(p=2.0\times10^{-3}\), and \(z=6.12\). The weaker delay-dispersion-weighted Step 070 statistic remains positive (\(\bar R=0.144\), \(p=3.50\times10^{-3}\), \(z=3.21\)) and is now interpreted as a conservative sensitivity diagnostic rather than the primary phase estimator. Thus duplicate-pixel locking, random noise, leg-marginal structure, and the tested standard-screen morphologies do not account for the loop-level phase closure under the tested controls.

The result is interpreted as a single-sightline rejection of scalar-factorizable additive synchronization transport through nonzero loop-level phase closure. The raw production chain favors the orientation-invariant \(Z_2\) inversion region \(\psi\simeq\pm\pi\), for which \(+\pi\) and \(-\pi\) are identical on the circle; because artifact-excluded subsets broaden the phase mean, exact \(\pi\) quantization is treated as the leading topological interpretation rather than an independently proven constant. No continuous nanosecond proper-time holonomy is claimed from the signed-delay channel: residual detrended delay structure requires injection-calibrated transfer and is not the observable responsible for the phase result. This separation is essential to consistency with Cassini, GW170817, and the kinetically dressed continuous-disformal sector of Paper 0. PSR J1603-7202 and the Jiamusi/MeerKAT sample remain noise-limited controls rather than independent confirmations. The controls do not yet fully calibrate outcome-aware estimator, subset, and acceptance choices.

An audit of the injection tests (Step 072) shows that 47/69 (68.1%) of the earlier randomized injection geometries placed at least one cross-term outside the measured Doppler support and therefore counted pre-measurement impossibilities as extraction failures; on support-constrained geometries, high-SNR post-flattening delay and phase injections are accepted in 69/69 trials, with the distributed \(-5\) ns delay recovered to median error \( +0.070\) ns and 84.1% of trials within 1 ns. A chronological split of the data (Step 073) gives an internal check on persistence. Both temporal halves reject the strict permutation null (calibration \(z=9.89\), holdout \(z=5.18\), each empirical \(p<1.0\times10^{-3}\)), with a 0.688 rad separation of mean direction. Low-SNR injection recovery remains unstable, raw-before-flattening delay transfer remains heavy-tailed, exact \(\pi\) quantization is not independently proven, and prospective blinded validation plus an independent deep sightline remain necessary for confirmation.

Code and data availability: all analysis code, pipeline outputs, and reproduction instructions are available at https://github.com/matthewsmawfield/TEP-J0437.

Keywords: Temporal Equivalence Principle, pulsar scintillation, synchronization holonomy, phase closure, non-exact time transport, modified gravity, interstellar medium, PSR J0437-4715, real-spectrum injection controls

Current manuscript source: [0_abstract.html](site/components/0_abstract.html).

## Evidence Ledger

The pipeline now writes an explicit evidence ledger at `results/step_049_evidence_ledger.json`. This file separates claims by evidential status so the result can be reviewed without relying on rhetorical weight.

| Status | Claim | Current Result |
| --- | --- | --- |
| Primary evidence | J0437 rejects the additive scalar path-delay null through non-zero Phase Closure ψ | ψ̄ = +3.0752 ± 0.0450 rad ≡ π; weighted ψ = −3.133 rad ≡ π; Rayleigh p = 6.99 × 10⁻⁵³; bootstrap CI [+2.956, +3.197] rad encloses π, excludes zero |
| Secondary delay-domain diagnostic | J0437 symmetric 10% trimmed amplitude | M_{cl,sym10} = 22.157 ± 0.75 ns; secondary robustness diagnostic, does not carry primary inferential weight |
| ISM systematic rejection | step_008 scalar-factorizable null simulations | Seven scalar-factorizable ISM null implementations; all returned zero mean Phase Closure, none reproduced the observed coherent orientation-dependent signal |
| Supporting diagnostics | Phase-scramble, pre-alignment phase closure, CMB/heliocentric frame invariance, signed bipolar cancellation | Applicable controls pass; falsification report remains phase-primary |
| Complementary geometry | J1603 bipolar decomposition and larger D/v phase dispersion | Frame-independent bipolar structure and elevated circular variance are complementary checks; phase closure remains noise-limited |
| Secondary scaling channels | Multi-pulsar scaling, cross-telescope environmental bounds, chromaticity, orbital kinematics | Directionally consistent with TEP at the precision of the current data product |
| Diagnostic only | Unsigned M_cl and delay-amplitude estimators | Folded-noise floor and delay-domain systematics prevent primary inference |

---

## The TEP Research Program

| Paper | Repository | Title | DOI |
|-------|-----------|-------|-----|
| **Paper 0** | [TEP](https://github.com/matthewsmawfield/TEP) | Temporal Equivalence Principle: Dynamic Time & Emergent Light Speed | [10.5281/zenodo.16921911](https://doi.org/10.5281/zenodo.16921911) |
| **Paper 1** | [TEP-GNSS](https://github.com/matthewsmawfield/TEP-GNSS) | Global Time Echoes: Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229) |
| **Paper 2** | [TEP-GNSS-II](https://github.com/matthewsmawfield/TEP-GNSS-II) | Global Time Echoes: 25-Year Temporal Evolution | [10.5281/zenodo.17517141](https://doi.org/10.5281/zenodo.17517141) |
| **Paper 3** | [TEP-GNSS-RINEX](https://github.com/matthewsmawfield/TEP-GNSS-RINEX) | Global Time Echoes: Raw RINEX Validation of Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17860166](https://doi.org/10.5281/zenodo.17860166) |
| **Paper 4** | [TEP-GL](https://github.com/matthewsmawfield/TEP-GL) | Temporal-Spatial Coupling in Gravitational Lensing: A Reinterpretation of Dark Matter Observations | [10.5281/zenodo.17982540](https://doi.org/10.5281/zenodo.17982540) |
| **Paper 5** | [TEP-GTE](https://github.com/matthewsmawfield/TEP-GTE) | Global Time Echoes: Empirical Validation of the Temporal Equivalence Principle | [10.5281/zenodo.18004832](https://doi.org/10.5281/zenodo.18004832) |
| **Paper 6** | [TEP-UCD](https://github.com/matthewsmawfield/TEP-UCD) | Universal Critical Density: Unifying Atomic, Galactic, and Compact Object Scales | [10.5281/zenodo.18064365](https://doi.org/10.5281/zenodo.18064365) |
| **Paper 7** | [TEP-RBH](https://github.com/matthewsmawfield/TEP-RBH) | The Soliton Wake: A Runaway Black Hole as a Gravitational Soliton | [10.5281/zenodo.18059250](https://doi.org/10.5281/zenodo.18059250) |
| **Paper 8** | [TEP-SLR](https://github.com/matthewsmawfield/TEP-SLR) | Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging | [10.5281/zenodo.18064581](https://doi.org/10.5281/zenodo.18064581) |
| **Paper 9** | [TEP-EXP](https://github.com/matthewsmawfield/TEP-EXP) | What Do Precision Tests of General Relativity Actually Measure? | [10.5281/zenodo.18109760](https://doi.org/10.5281/zenodo.18109760) |
| **Paper 10** | [TEP-COS](https://github.com/matthewsmawfield/TEP-COS) | The Temporal Equivalence Principle: Suppressed Density Scaling in Globular Cluster Pulsars | [10.5281/zenodo.18165798](https://doi.org/10.5281/zenodo.18165798) |
| **Paper 11** | [TEP-H0](https://github.com/matthewsmawfield/TEP-H0) | The Cepheid Bias: Resolving the Hubble Tension | [10.5281/zenodo.18209702](https://doi.org/10.5281/zenodo.18209702) |
| **Paper 12** | [TEP-JWST](https://github.com/matthewsmawfield/TEP-JWST) | The Temporal Equivalence Principle: A Unified Resolution to the JWST High-Redshift Anomalies | [10.5281/zenodo.19000827](https://doi.org/10.5281/zenodo.19000827) |
| **Paper 13** | [TEP-WB](https://github.com/matthewsmawfield/TEP-WB) | The Temporal Equivalence Principle: Temporal Shear Recovery in Gaia DR3 Wide Binaries | [10.5281/zenodo.19102061](https://doi.org/10.5281/zenodo.19102061) |
| **Paper 15** | [TEP-EFA](https://github.com/matthewsmawfield/TEP-EFA) | Temporal Equivalence Principle: Temporal Shear in the Earth Flyby Anomaly | [10.5281/zenodo.19454862](https://doi.org/10.5281/zenodo.19454862) |
| **Paper 16** | **TEP-J0437** (This repo) | Synchronization Holonomy in Pulsar Scintillation | [10.5281/zenodo.19454619](https://doi.org/10.5281/zenodo.19454619) |
| **Paper 17** | [TEP-LLR](https://github.com/matthewsmawfield/TEP-LLR) | Lunar Laser Ranging and the Nordtvedt Effect | [10.5281/zenodo.19446028](https://doi.org/10.5281/zenodo.19446028) |

## Directory Structure

```
TEP-J0437/
├── data/                          # Pulsar scintillation data
│   ├── raw/                      # Original dynamic spectra
│   │   ├── scintools/           # ATNF Scintools archive (5 epochs)
│   │   └── data/pdfb4/          # PPTA DR2 pdfb4 backend (846 epochs)
│   ├── processed/               # Parsed dynamic spectra (.npz)
│   └── secondary/               # Secondary spectra for analysis
├── scripts/
│   ├── steps/                    # Sequential analysis pipeline
│   └── utils/                    # Shared utilities
├── results/
│   ├── detection/               # Closure delay analysis
│   └── figures/                 # Generated plots
├── site/
│   ├── components/              # Manuscript HTML sections
│   └── public/                 # Site assets (images, docs)
├── logs/                        # Pipeline execution logs
├── README.md                    # This file
└── requirements.txt             # Python dependencies
```

## Installation

```bash
# Clone repository
git clone https://github.com/matthewsmawfield/TEP-J0437.git
cd TEP-J0437

# Install dependencies
pip install -r requirements.txt
```

## Data Source

**Primary Dataset:** PPTA Data Release 2 - Dynamic Spectra for PSR J0437-4715
- **Collection:** CSIRO Data Access Portal (DOI: [10.25919/5f3cd2bc1c213](https://doi.org/10.25919/5f3cd2bc1c213))
- **Authors:** Reardon, Daniel; Coles, Bill; Shannon, Ryan; Hobbs, George; Bailes, Matthew; Kerr, Matthew; Manchester, Dick; & Walker, Mark (2020, ApJ)
- **Backend:** Parkes pdfb4 (846 epochs, 2008-2018)
- **Format:** ASCII dynamic spectra (.dynspec)
- **License:** Creative Commons Attribution 4.0 International

**Control Pulsar Dataset:** Dynamic Spectra for PSR J1603-7202
- **Collection:** CSIRO Data Access Portal (DOI: [10.25919/82f5-mh79](https://doi.org/10.25919/82f5-mh79))
- **Authors:** Walker, Kris; Reardon, Daniel John; Thrane, Eric; & Smith, Rory (2022)
- **Backend:** Parkes 20cm observations (765 files, 2004-2016)
- **Format:** ASCII dynamic spectra (.dynspec)
- **License:** Creative Commons Attribution 4.0 International

**Access:** Downloaded from CSIRO Data Portal (April 4, 2026). The dynamic spectra were formed using psrflux for all observations of PSR J0437-4715 in the PPTA data release 2, as described in Reardon et al. (2020; ApJ). Data recorded with Parkes radio telescope and processed using software described in Kerr et al. (2020; PASA).

## Reproduction Steps

The analysis pipeline consists of 50 analysis steps organized in sequence:

| Steps | Description |
|-------|-------------|
| **Steps 000-003** | Core detection: Data ingestion, parsing, secondary spectra, closure delays |
| **Steps 004-014** | Validation: Verification, statistical tests, falsification criteria |
| **Steps 015-023** | Extended validation: Blind analysis, multi-pulsar, SNR correlation |
| **Steps 024-046** | Advanced analysis: Bayesian modeling, temporal evolution, systematic errors |
| **Steps 047-049** | Direction/frame controls and evidence ledger |

The complete pipeline is orchestrated by `scripts/run_pipeline.py` with comprehensive logging.

## Running the Full Pipeline

Run the complete pipeline:

```bash
python scripts/run_pipeline.py
```

Or run individual steps:

```bash
python scripts/steps/step_000_data_ingestion.py
python scripts/steps/step_001_parse_dynspec.py
python scripts/steps/step_002_secondary_spectra.py
python scripts/steps/step_003_closure_delays_final.py
```

## Citation

```bibtex
@article{smawfield2026tepj0437,
  title={Temporal Equivalence Principle: Synchronization Holonomy in Pulsar Scintillation},
  author={Smawfield, Matthew Lukin},
  year={2026},
  doi={10.5281/zenodo.19454619},
  url={https://doi.org/10.5281/zenodo.19454619},
  note={Preprint v0.7 (Sintra)}
}
```

---

## Open Science Statement

This is a working preprint shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons and MIT licenses to encourage and facilitate replication. Feedback and collaboration are warmly invited and welcome.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)
