"""Tests for offline datasets, anti-leakage splits, and memoized objective cache."""

import numpy as np
import pandas as pd
import pytest

from pso_hpo.datasets import load_dataset
from pso_hpo.evaluation import HPOObjective, evaluate_default_baseline, evaluate_on_test
from pso_hpo.search_space import MLP_SEARCH_SPACE


@pytest.mark.parametrize("name", ["vehicle", "car", "f1"])
def test_offline_datasets_load_without_nan_targets(name: str) -> None:
    bundle = load_dataset(name)
    assert len(bundle.X_train) > 0
    assert len(bundle.X_test) > 0
    assert bundle.y_train.isna().sum() == 0
    assert bundle.y_test.isna().sum() == 0
    assert set(bundle.X_train.columns) == set(bundle.X_test.columns)


def test_f1_temporal_split_has_no_future_leakage() -> None:
    bundle = load_dataset("f1")
    assert bundle.train_years is not None
    assert bundle.test_years is not None
    assert bundle.train_years[1] < bundle.test_years[0]
    assert "year" not in bundle.X_train.columns


def test_f1_validation_uses_expanding_year_windows() -> None:
    bundle = load_dataset("f1")
    raw = pd.read_csv("data/f1_points_2018_2024.csv")
    training_years = raw.loc[raw["year"] < 2024, "year"].to_numpy()

    assert bundle.cv_validation_years == (2021, 2022, 2023)
    assert bundle.cv_splits is not None
    for (train_idx, valid_idx), valid_year in zip(
        bundle.cv_splits, bundle.cv_validation_years, strict=True
    ):
        assert training_years[train_idx].max() < valid_year
        assert np.all(training_years[valid_idx] == valid_year)


def test_objective_cache_preserves_budget_accounting() -> None:
    bundle = load_dataset("vehicle")
    obj = HPOObjective(bundle, MLP_SEARCH_SPACE, cv_folds=3, eval_seed=42)
    u = np.array([0.5, 0.5, 0.0, 0.2, 0.2])

    z1 = obj(u)
    z2 = obj(u)

    assert z1 == z2
    assert 0.0 <= z1 <= 1.0
    assert obj.total_calls == 2
    assert obj.unique_evals == 1


def test_f1_preserves_temporal_splits_even_with_explicit_cv_folds() -> None:
    bundle = load_dataset("f1")
    assert bundle.cv_splits is not None

    obj = HPOObjective(bundle, MLP_SEARCH_SPACE, cv_folds=3, eval_seed=42)
    assert len(obj._splits) == len(bundle.cv_splits)
    for (tr_got, va_got), (tr_exp, va_exp) in zip(obj._splits, bundle.cv_splits, strict=True):
        assert np.array_equal(tr_got, tr_exp)
        assert np.array_equal(va_got, va_exp)

    with pytest.raises(ValueError, match="fixed temporal CV splits"):
        HPOObjective(bundle, MLP_SEARCH_SPACE, cv_folds=5, eval_seed=42)

    with pytest.raises(ValueError, match="fixed temporal CV splits"):
        evaluate_default_baseline(bundle, cv_folds=5)


def test_evaluate_on_test_returns_expected_metrics() -> None:
    bundle = load_dataset("vehicle")
    params = MLP_SEARCH_SPACE.decode(np.array([0.5, 0.5, 0.5, 0.5, 0.5]))
    metrics = evaluate_on_test(bundle, params, seed=42)
    assert set(metrics) == {"test_accuracy", "test_f1_macro", "fit_time_s"}
    assert 0.0 <= metrics["test_accuracy"] <= 1.0
    assert 0.0 <= metrics["test_f1_macro"] <= 1.0
    assert metrics["fit_time_s"] >= 0.0
