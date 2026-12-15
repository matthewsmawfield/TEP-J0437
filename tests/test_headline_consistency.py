"""Regression test for TEP-J0437 Issue #39: headline sync and consistency guardrail."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_manuscript_consistency_audit_passes():
    env = {"PYTHONPATH": str(PROJECT_ROOT)}
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "audit_manuscript_consistency.py")],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env={**dict(__import__("os").environ), **env},
    )
    assert proc.returncode == 0, f"Audit failed:\n{proc.stdout}\n{proc.stderr}"
    assert "PASS" in proc.stdout
