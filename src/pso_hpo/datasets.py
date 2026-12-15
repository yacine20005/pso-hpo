"""Dataset loaders with anti-data-leakage splits and scikit-learn Pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

DatasetName = Literal["vehicle", "car", "f1"]


@dataclass
class DatasetBundle:
    """Prepared train/test data and preprocessing pipeline for one benchmark instance."""

    name: DatasetName
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: Pipeline
    description: str
    split_strategy: str
    default_cv_folds: int = 5
    train_years: tuple[int, int] | None = None
    test_years: tuple[int, int] | None = None
    cv_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
    cv_validation_years: tuple[int, ...] | None = None
    cv_strategy: str = "stratified_random"


def load_dataset(
    name: DatasetName,
    test_size: float = 0.2,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
) -> DatasetBundle:
    """Load an offline CSV dataset and apply an anti-leakage train/test split."""
    if name == "vehicle":
        df = pd.read_csv(data_dir / "vehicle_silhouettes.csv")
        X = df.drop(columns=["target"])
        y = df["target"].astype(str)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )
        preprocessor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        return DatasetBundle(
            name="vehicle",
            X_train=X_train.reset_index(drop=True),
            X_test=X_test.reset_index(drop=True),
            y_train=y_train.reset_index(drop=True),
            y_test=y_test.reset_index(drop=True),
            preprocessor=preprocessor,
            description="UCI Statlog Vehicle Silhouettes (846x18, 4 classes)",
            split_strategy="stratified_80_20",
        )

    if name == "car":
        df = pd.read_csv(data_dir / "car_evaluation.csv")
        X = df.drop(columns=["target"]).astype(str)
        y = df["target"].astype(str)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )
        preprocessor = Pipeline([
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return DatasetBundle(
            name="car",
            X_train=X_train.reset_index(drop=True),
            X_test=X_test.reset_index(drop=True),
            y_train=y_train.reset_index(drop=True),
            y_test=y_test.reset_index(drop=True),
            preprocessor=preprocessor,
            description="UCI Car Evaluation (1728x6 cat, 4 classes)",
            split_strategy="stratified_80_20",
        )

    if name == "f1":
        df = pd.read_csv(data_dir / "f1_points_2018_2024.csv")
        years = sorted(df["year"].unique())
        # Hold out final season (2024) so train=2018-2023 and test=2024 (~17-20%).
        best_cutoff = years[-1]

        train_mask = df["year"] < best_cutoff
        test_mask = df["year"] >= best_cutoff
        training_years = df.loc[train_mask, "year"].to_numpy()
        cv_validation_years = tuple(int(year) for year in years[-4:-1])
        cv_splits = tuple(
            (
                np.flatnonzero(training_years < year),
                np.flatnonzero(training_years == year),
            )
            for year in cv_validation_years
        )
        feature_cols = [c for c in df.columns if c not in ("target", "year")]

        X_train = df.loc[train_mask, feature_cols].reset_index(drop=True)
        X_test = df.loc[test_mask, feature_cols].reset_index(drop=True)
        y_train = df.loc[train_mask, "target"].astype(int).reset_index(drop=True)
        y_test = df.loc[test_mask, "target"].astype(int).reset_index(drop=True)

        preprocessor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        return DatasetBundle(
            name="f1",
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            preprocessor=preprocessor,
            description="Formula 1 Hybrid Era Top-10 Points (pre-race features, binary)",
            split_strategy=f"temporal_year>={int(best_cutoff)}",
            default_cv_folds=3,
            train_years=(int(df.loc[train_mask, "year"].min()), int(df.loc[train_mask, "year"].max())),
            test_years=(int(df.loc[test_mask, "year"].min()), int(df.loc[test_mask, "year"].max())),
            cv_splits=cv_splits,
            cv_validation_years=cv_validation_years,
            cv_strategy="expanding_window_year",
        )

    raise ValueError(f"Unknown dataset name: {name}")


def build_mlp_pipeline(
    bundle: DatasetBundle,
    params: dict[str, float | int],
    random_state: int = 42,
    n_train_samples: int | None = None,
) -> Pipeline:
    """Build an anti-leakage Pipeline wrapping preprocessing and MLPClassifier."""
    n_samples = n_train_samples if n_train_samples is not None else len(bundle.X_train)
    effective_max_batch = max(16, int(n_samples * 0.9))
    batch_size = min(int(params["batch_size"]), effective_max_batch)

    mlp = MLPClassifier(
        hidden_layer_sizes=(int(params["n_neurons"]),) * int(params["n_layers"]),
        learning_rate_init=float(params["learning_rate_init"]),
        alpha=float(params["alpha"]),
        batch_size=batch_size,
        max_iter=100,
        tol=1e-3,
        n_iter_no_change=8,
        early_stopping=False,
        random_state=random_state,
    )
    return Pipeline([
        ("prep", clone(bundle.preprocessor)),
        ("mlp", mlp),
    ])


def build_default_mlp_pipeline(bundle: DatasetBundle, random_state: int = 42) -> Pipeline:
    """Build default scikit-learn MLPClassifier using the same training cap as HPO."""
    return Pipeline([
        ("prep", clone(bundle.preprocessor)),
        (
            "mlp",
            MLPClassifier(
                max_iter=100,
                tol=1e-3,
                n_iter_no_change=8,
                early_stopping=False,
                random_state=random_state,
            ),
        ),
    ])
