"""Tests for offline datasets, anti-leakage splits, and memoized objective cache."""

import numpy as np
import pandas as pd
import pytest

from pso_hpo.datasets import load_dataset
from pso_hpo.evaluation import HPOObjective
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
