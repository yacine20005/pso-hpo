"""Tests for paired benchmark statistics, trajectory padding, and plot generation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pso_hpo.benchmark import _bootstrap_mean_ci, _holm_adjust, _pad_histories, _safe_wilcoxon
from pso_hpo.plots import generate_all_plots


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


def test_safe_wilcoxon_handles_ties_and_non_zero_diffs() -> None:
    assert _safe_wilcoxon([0.2], [0.1]) == (0.0, 1.0)
    assert _safe_wilcoxon([0.2, 0.3, 0.4], [0.2, 0.3, 0.4]) == (0.0, 1.0)
    stat, p_val = _safe_wilcoxon([0.10, 0.12, 0.11, 0.13, 0.14], [0.20, 0.22, 0.21, 0.23, 0.24])
    assert stat == 0.0
    assert 0.0 < p_val < 0.1


def test_pad_histories_extends_short_runs_with_final_value() -> None:
    padded = _pad_histories([[0.5, 0.4, 0.3], [0.6, 0.2]])
    assert padded.shape == (2, 3)
    assert np.allclose(padded[1], [0.6, 0.2, 0.2])


def test_generate_all_plots_handles_unequal_lengths_and_mixed_ls_events(tmp_path: Path) -> None:
    summary_df = pd.DataFrame([
        {
            "dataset": "vehicle",
            "method": "random",
            "mean_test_acc": 0.80,
            "std_test_acc": 0.02,
            "baseline_test_acc": 0.78,
        },
        {
            "dataset": "vehicle",
            "method": "hybrid",
            "mean_test_acc": 0.84,
            "std_test_acc": 0.01,
            "baseline_test_acc": 0.78,
        },
    ])
    summary_df.to_csv(tmp_path / "summary.csv", index=False)

    payload = {
        "dataset": "vehicle",
        "baseline": {"val_error": 0.21},
        "runs": [
            {
                "method": "random",
                "seed": 0,
                "best_score": 0.19,
                "eval_history": [0.25, 0.22, 0.19, 0.19],
                "all_points": [[[0.2, 0.3, 0.5, 0.5, 0.5], 0.25], [[0.4, 0.5, 0.5, 0.5, 0.5], 0.19]],
            },
            {
                "method": "hybrid",
                "seed": 0,
                "best_score": 0.16,
                "eval_history": [0.24, 0.20, 0.16],
                "diversity_history": [[1, 0.4], [3, 0.2]],
                "local_search_events": [
                    {"eval_idx": 2, "evals_used": 1, "improved": True},
                    {"eval_idx": 3, "evals_used": 1, "improved": False},
                ],
                "all_points": [[[0.3, 0.4, 0.5, 0.5, 0.5], 0.24], [[0.6, 0.2, 0.5, 0.5, 0.5], 0.16]],
            },
        ],
    }
    ds_dir = tmp_path / "vehicle"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "runs.json").write_text(json.dumps(payload), encoding="utf-8")

    generated = generate_all_plots(tmp_path)
    names = {p.name for p in generated}
    assert {
        "convergence_vehicle.png",
        "exploration_exploitation_vehicle.png",
        "landscape_vehicle.png",
        "boxplots_comparison.png",
        "test_generalization.png",
    } <= names
    assert all(p.is_file() and p.stat().st_size > 0 for p in generated)
