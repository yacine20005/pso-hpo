"""Cross-validated objective evaluation with memoized cache and final test evaluation."""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from pso_hpo.datasets import DatasetBundle, build_default_mlp_pipeline, build_mlp_pipeline
from pso_hpo.search_space import SearchSpace


class HPOObjective:
    """Objective Z(x) = 1 - mean(Accuracy_CV) with deterministic folds and evaluation cache."""

    def __init__(
        self,
        bundle: DatasetBundle,
        space: SearchSpace,
        cv_folds: int | None = None,
        eval_seed: int = 42,
    ) -> None:
        self.bundle = bundle
        self.space = space
        self.cv_folds = cv_folds if cv_folds is not None else bundle.default_cv_folds
        self.eval_seed = eval_seed
        if bundle.cv_splits is not None:
            if cv_folds is not None and cv_folds != len(bundle.cv_splits):
                raise ValueError(
                    f"Dataset '{bundle.name}' defines {len(bundle.cv_splits)} fixed temporal CV splits; "
                    f"cannot override with cv_folds={cv_folds}."
                )
            self._splits = list(bundle.cv_splits)
        else:
            skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=eval_seed)
            self._splits = list(skf.split(bundle.X_train, bundle.y_train))
        self._min_fold_train = min(len(tr) for tr, _ in self._splits)
        self._cache: dict[tuple[float | int, ...], float] = {}
        self.total_calls = 0
        self.unique_evals = 0

    def __call__(self, u: np.ndarray) -> float:
        """Evaluate Z(x) = 1 - Acc_CV(x). Cache hits still count as 1 budget call."""
        params = self.space.decode(u)
        key = self.space.config_key(params)
        self.total_calls += 1

        if key in self._cache:
            return self._cache[key]

        pipe = build_mlp_pipeline(
            self.bundle,
            params,
            random_state=self.eval_seed,
            n_train_samples=self._min_fold_train,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            scores = cross_val_score(
                pipe,
                self.bundle.X_train,
                self.bundle.y_train,
                cv=self._splits,
                scoring="accuracy",
                n_jobs=1,
            )

        z = float(1.0 - np.mean(scores))
        self._cache[key] = z
        self.unique_evals += 1
        return z


def evaluate_on_test(
    bundle: DatasetBundle,
    params: dict[str, float | int],
    seed: int = 42,
) -> dict[str, float]:
    """Fit the best hyperparameter pipeline on full X_train and evaluate once on X_test."""
    pipe = build_mlp_pipeline(bundle, params, random_state=seed)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipe.fit(bundle.X_train, bundle.y_train)
    fit_time_s = time.perf_counter() - t0
    preds = pipe.predict(bundle.X_test)
    return {
        "test_accuracy": float(accuracy_score(bundle.y_test, preds)),
        "test_f1_macro": float(f1_score(bundle.y_test, preds, average="macro")),
        "fit_time_s": float(fit_time_s),
    }


def evaluate_default_baseline(
    bundle: DatasetBundle,
    cv_folds: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate default MLPClassifier on CV (X_train) and final hold-out X_test."""
    n_splits = cv_folds if cv_folds is not None else bundle.default_cv_folds
    if bundle.cv_splits is not None:
        if cv_folds is not None and cv_folds != len(bundle.cv_splits):
            raise ValueError(
                f"Dataset '{bundle.name}' defines {len(bundle.cv_splits)} fixed temporal CV splits; "
                f"cannot override with cv_folds={cv_folds}."
            )
        cv: int | list[tuple[np.ndarray, np.ndarray]] = list(bundle.cv_splits)
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        cv = list(skf.split(bundle.X_train, bundle.y_train))
    base_pipe = build_default_mlp_pipeline(bundle, random_state=seed)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv_scores = cross_val_score(
            clone(base_pipe),
            bundle.X_train,
            bundle.y_train,
            cv=cv,
            scoring="accuracy",
            n_jobs=1,
        )
        t0 = time.perf_counter()
        base_pipe.fit(bundle.X_train, bundle.y_train)
        fit_time_s = time.perf_counter() - t0

    preds = base_pipe.predict(bundle.X_test)
    val_acc = float(np.mean(cv_scores))
    return {
        "val_accuracy": val_acc,
        "val_error": float(1.0 - val_acc),
        "test_accuracy": float(accuracy_score(bundle.y_test, preds)),
        "test_f1_macro": float(f1_score(bundle.y_test, preds, average="macro")),
        "fit_time_s": float(fit_time_s),
    }
