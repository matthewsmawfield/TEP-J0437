import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "phase_holdout", ROOT / "scripts/steps/step_073_canonical_phase_holdout_validation.py"
)
STEP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STEP)


def epochs(lengths):
    result = []
    start = 0
    for n in lengths:
        values = np.arange(start, start + n, dtype=float)
        result.append({"legs": values[:, None], "snr": np.ones(n), "geo_delta": np.zeros(n)})
        start += n
    return result


@pytest.mark.parametrize("lengths", [[], [0, 0], [3, 1], [1]])
def test_impossible_derangement_fails_promptly(lengths):
    with pytest.raises(ValueError, match="Cross-epoch derangement"):
        STEP._permute_derangement(epochs(lengths), np.random.default_rng(1), 0)


def test_feasible_derangement_preserves_rows_and_excludes_origin():
    original = epochs([2, 2, 2])
    result = STEP._permute_derangement(original, np.random.default_rng(1), 0)
    values = np.concatenate([e["legs"][:, 0] for e in result])
    np.testing.assert_array_equal(np.sort(values), np.arange(6))
    for i, epoch in enumerate(result):
        assert not np.isin(epoch["legs"][:, 0], np.arange(2 * i, 2 * i + 2)).any()
