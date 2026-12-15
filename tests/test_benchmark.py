"""Tests for paired benchmark statistics."""

import numpy as np
import pytest

from pso_hpo.benchmark import _bootstrap_mean_ci, _holm_adjust


def test_holm_adjustment_preserves_order_and_controls_family_error() -> None:
    adjusted = _holm_adjust([0.01, 0.04, 0.03])

    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_paired_bootstrap_interval_is_deterministic_and_contains_mean() -> None:
    differences = [-0.5, 0.0, 0.2, 0.4, 0.7]
    low, high = _bootstrap_mean_ci(differences, np.random.default_rng(42))

    assert low < np.mean(differences) < high
    assert (low, high) == _bootstrap_mean_ci(differences, np.random.default_rng(42))


def test_holm_rejects_invalid_p_values() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        _holm_adjust([1.2])
