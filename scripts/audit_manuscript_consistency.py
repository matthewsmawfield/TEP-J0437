#!/usr/bin/env python3
"""
audit_manuscript_consistency.py
===============================

Fail loudly if the manuscript, README, citation file, or version file
contradict the canonical pipeline result JSONs.

Two checks:

1. STALE-LITERAL BLOCKLIST — superseded headline literals (from the
   pre-correction estimator) must not appear in any public-facing artifact.
2. CANONICAL-VALUE PRESENCE — every quantity in
   results/headline_values.json (written by sync_manuscript_headlines.py)
   must appear, in at least one of its expected formatted forms, in the
   manuscript markdown.

Usage
-----
    PYTHONPATH=. python scripts/audit_manuscript_consistency.py

Exit code 0 = consistent; 1 = drift detected (prints a full report).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_VER = json.loads((ROOT / "VERSION.json").read_text(encoding="utf-8"))["version"]
MANUSCRIPT = ROOT / f"E16-TEP-J0437-v{_VER}-Sintra.md"
PUBLIC_FILES = [
    MANUSCRIPT,
    ROOT / "README.md",
    ROOT / "CITATION.cff",
    ROOT / "VERSION.json",
    ROOT / "site" / "index.html",
]

# Superseded literals from the pre-correction (pre-2026-12-03) estimator.
# Each entry: (literal, why it is stale)
STALE_LITERALS = [
    ("0.984", "pre-correction weighted psi (now +3.0752 rad = pi)"),
    ("+1.120", "pre-correction unweighted psi (now +3.0752 rad = pi)"),
    ("1.120 rad", "pre-correction unweighted psi"),
    ("59.21", "pre-correction Rayleigh Z (now 240.19)"),
    ("1.39\u2009\u00d7\u200910\u207b\u00b9\u00b3", "pre-correction Rayleigh p"),
    ("1.34 \u00d7 10\u207b\u2074\u2074", "pre-correction unweighted Rayleigh p"),
    ("1.39\\times10^{-13}", "pre-correction Rayleigh p (LaTeX)"),
    ("1.34\\times10^{-44}", "pre-correction unweighted Rayleigh p (LaTeX)"),
    ("1.02\\times10^{-5}", "retired V-test p-value"),
    ("2.441", "pre-correction 20cm/10cm ratio (now 2.391)"),
    ("5.020", "pre-correction 50cm/10cm ratio (now 4.655)"),
    ("0.737, 1.235", "pre-correction bootstrap CI"),
    ("0.737,1.235", "pre-correction bootstrap CI"),
    ("+0.990, +1.253", "pre-correction unweighted CI"),
    ("0.988,+1.254", "pre-correction unweighted CI"),
    ("193.4", "pre-correction 20cm Rayleigh Z (now Z_ep=65.2)"),
    ("189.9", "pre-correction 10cm Rayleigh Z (now Z_ep=34.0)"),
    ("+1.72", "pre-correction sb0 sub-band mean (now -1.93)"),
    ("n_eff=313", "pre-correction effective sample size (now 1093)"),
    ("n_{\\rm eff}=313", "pre-correction effective sample size (LaTeX)"),
    ("20.35", "legacy phase t-statistic from superseded ledger"),
    ("8.100", "pre-Thiele-Innes M_cl magnitude (now 7.908 ns)"),
    ("6.810", "pre-Thiele-Innes folded-normal noise floor (now 6.657 ns)"),
    ("1.290", "pre-Thiele-Innes noise-subtracted excess (now 1.251 ns)"),
    ("21.991", "pre-Thiele-Innes 10% trimmed magnitude (now 22.157 ns)"),
]

# Allow-list: files/lines where a stale literal is legitimately quoted as
# history (e.g. the changelog in VERSION.json records the old value).
ALLOW = {
    "VERSION.json": ["changelog"],
}


def is_allowed(path, literal, context):
    """Permit historical mentions inside changelog entries."""
    if path.name == "VERSION.json" and literal in ("0.984", "+1.120", "1.120 rad"):
        return '"entry"' in context or "changelog" in context
    return False


def main():
    failures = []
    warnings = []

    texts = {}
    for f in PUBLIC_FILES:
        if not f.exists():
            failures.append(f"MISSING FILE: {f}")
            continue
        texts[f] = f.read_text(encoding="utf-8")

    # --- Check 1: stale literals ---
    for f, text in texts.items():
        for literal, why in STALE_LITERALS:
            idx = text.find(literal)
            while idx != -1:
                context = text[max(0, idx - 400): idx + 120]
                if not is_allowed(f, literal, context):
                    line = text[:idx].count("\n") + 1
                    failures.append(
                        f"{f.name}:{line}: stale literal {literal!r} ({why})"
                    )
                    break
                idx = text.find(literal, idx + 1)

    # --- Check 2: canonical values present in the manuscript ---
    registry_path = ROOT / "results" / "headline_values.json"
    if not registry_path.exists():
        warnings.append("results/headline_values.json missing; run "
                        "sync_manuscript_headlines.py first (check 2 skipped)")
    elif MANUSCRIPT in texts:
        registry = json.loads(registry_path.read_text())
        md = texts[MANUSCRIPT]
        for name, entry in registry.items():
            expects = entry.get("expect", [])
            if not any(e in md for e in expects):
                failures.append(
                    f"manuscript missing canonical value for {name!r} "
                    f"(expected one of {expects}; source: {entry.get('source')})"
                )

    print("=" * 72)
    print("MANUSCRIPT CONSISTENCY AUDIT")
    print("=" * 72)
    for w in warnings:
        print(f"  WARNING: {w}")
    if failures:
        print(f"\nFAIL — {len(failures)} inconsistency(ies) found:\n")
        for f_ in failures:
            print(f"  - {f_}")
        print("\nFix the artifact or, if the pipeline outputs changed "
              "intentionally, propagate them (see scripts/README.md).")
        return False
    print("PASS — manuscript, README, CITATION.cff and VERSION.json are "
          "consistent with the canonical result JSONs.")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
