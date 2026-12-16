"""Parallel multi-run benchmark runner, summary aggregation, and Wilcoxon tests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from pso_hpo.datasets import DATA_DIR, DatasetName, load_dataset
from pso_hpo.evaluation import HPOObjective, evaluate_default_baseline, evaluate_on_test
from pso_hpo.optimizers import OPTIMIZERS
from pso_hpo.search_space import MLP_SEARCH_SPACE


def _run_single_task(
    dataset_name: DatasetName,
    method: str,
    seed: int,
    max_evals: int,
    n_particles: int,
) -> dict[str, Any]:
    """Execute one independent (dataset, method, seed) HPO run and evaluate on X_test."""
    with threadpool_limits(limits=1):
        os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        bundle = load_dataset(dataset_name)
        objective = HPOObjective(bundle, MLP_SEARCH_SPACE)
        opt_fn = OPTIMIZERS[method]

        if method in ("pso", "pso_ls_stagnation", "pso_final_polish", "hybrid"):
            res = opt_fn(objective, MLP_SEARCH_SPACE, max_evals=max_evals, n_particles=n_particles, seed=seed)
        else:
            res = opt_fn(objective, MLP_SEARCH_SPACE, max_evals=max_evals, seed=seed)

        test_metrics = evaluate_on_test(bundle, res.best_params, seed=42)

    record: dict[str, Any] = {
        "dataset": dataset_name,
        "method": method,
        "seed": seed,
        "best_score": float(res.best_score),
        "best_val_accuracy": float(1.0 - res.best_score),
        "best_params": res.best_params,
        "eval_history": [float(v) for v in res.eval_history],
        "diversity_history": res.diversity_history,
        "local_search_events": res.local_search_events,
        "elapsed_s": float(res.elapsed_s),
        "n_evals": int(res.n_evals),
        "unique_evals": int(res.unique_evals),
        **test_metrics,
    }
    # Store full 2D/5D exploration trace on seed 0 for landscape plots without bloating JSON.
    if seed == 0:
        record["all_points"] = res.all_points
    return record


def _pad_histories(histories: Sequence[Sequence[float]]) -> np.ndarray:
    """Pad variable-length best-so-far curves with their final value to form a dense 2D array."""
    max_len = max(len(h) for h in histories)
    padded = [list(h) + [h[-1]] * (max_len - len(h)) for h in histories]
    return np.asarray(padded, dtype=float)


def _safe_wilcoxon(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test guarding zero-difference edge cases."""
    diffs = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if len(diffs) < 2 or np.allclose(diffs, 0.0):
        return 0.0, 1.0
    stat, p_val = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    return float(stat), float(p_val)


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values in their original order."""
    values = np.asarray(p_values, dtype=float)
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must be between 0 and 1")
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()


def _bootstrap_mean_ci(
    differences: Sequence[float],
    rng: np.random.Generator,
    n_resamples: int = 10_000,
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=float)
    if len(values) < 2:
        mean = float(np.mean(values))
        return mean, mean
    samples = rng.choice(values, size=(n_resamples, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def _experiment_metadata(
    datasets: Sequence[DatasetName],
    methods: Sequence[str],
    max_evals: int,
    n_runs: int,
    n_particles: int,
    n_jobs: int,
) -> dict[str, Any]:
    data_files = {
        "vehicle": "vehicle_silhouettes.csv",
        "car": "car_evaluation.csv",
        "f1": "f1_points_2018_2024.csv",
    }
    packages = ("numpy", "pandas", "scikit-learn", "scipy", "optuna", "joblib")
    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "datasets": {
            dataset: {
                "file": data_files[dataset],
                "sha256": hashlib.sha256(
                    (DATA_DIR / data_files[dataset]).read_bytes()
                ).hexdigest(),
            }
            for dataset in datasets
        },
        "methods": list(methods),
        "max_evals": max_evals,
        "n_runs": n_runs,
        "seed_values": list(range(n_runs)),
        "n_particles": n_particles,
        "n_jobs": n_jobs,
        "p_value_adjustment": "Holm across all hybrid-vs-comparator tests in this campaign",
        "paired_ci": "95% percentile bootstrap over matched seeds",
        "objective": {"metric": "accuracy", "eval_seed": 42, "mlp_max_iter": 100},
        "pso_parameters": {
            "inertia_start": 0.9,
            "inertia_end": 0.4,
            "cognitive": 1.5,
            "social": 1.5,
            "max_velocity": 0.25,
        },
        "hybrid_parameters": {
            "stagnation_patience": 2,
            "stagnation_local_budget": 12,
            "final_polish_budget": 16,
        },
    }


def run_benchmark(
    datasets: Sequence[DatasetName] = ("vehicle", "car", "f1"),
    methods: Sequence[str] = ("random", "pso", "hybrid", "optuna"),
    max_evals: int = 120,
    n_runs: int = 10,
    n_particles: int = 12,
    n_jobs: int = -2,
    out_dir: Path = Path("results"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run fair multi-seed benchmark across datasets and export JSON/CSV summaries."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    wilcoxon_rows: list[dict[str, Any]] = []
    metadata = _experiment_metadata(datasets, methods, max_evals, n_runs, n_particles, n_jobs)

    for ds_name in datasets:
        bundle = load_dataset(ds_name)
        baseline = evaluate_default_baseline(bundle)
        print(
            f"[{ds_name}] baseline default MLP -> "
            f"val_acc={baseline['val_accuracy']:.4f}, test_acc={baseline['test_accuracy']:.4f} "
            f"(running {len(methods)} methods x {n_runs} runs @ {max_evals} evals)..."
        )

        t_ds = time.perf_counter()
        tasks = [
            (ds_name, method, seed)
            for method in methods
            for seed in range(n_runs)
        ]
        runs: list[dict[str, Any]] = Parallel(n_jobs=n_jobs)(
            delayed(_run_single_task)(ds, m, s, max_evals, n_particles) for ds, m, s in tasks
        )
        print(f"[{ds_name}] completed {len(runs)} runs in {time.perf_counter() - t_ds:.1f}s")

        ds_dir = out_dir / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": ds_name,
            "description": bundle.description,
            "split_strategy": bundle.split_strategy,
            "cv_strategy": bundle.cv_strategy,
            "cv_validation_years": bundle.cv_validation_years,
            "n_train": len(bundle.X_train),
            "n_test": len(bundle.X_test),
            "cv_folds": bundle.default_cv_folds,
            "baseline": baseline,
            "max_evals": int(max_evals),
            "n_runs": int(n_runs),
            "experiment": metadata,
            "runs": runs,
        }
        (ds_dir / "runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
        for r in runs:
            by_method[r["method"]].append(r)

        for method in methods:
            m_runs = by_method[method]
            val_errs = np.array([r["best_score"] for r in m_runs], dtype=float)
            test_accs = np.array([r["test_accuracy"] for r in m_runs], dtype=float)
            times = np.array([r["elapsed_s"] for r in m_runs], dtype=float)
            calls = np.array([r["n_evals"] for r in m_runs], dtype=float)
            uniqs = np.array([r["unique_evals"] for r in m_runs], dtype=float)
            histories = _pad_histories([r["eval_history"] for r in m_runs])
            # Normalized area under best-so-far validation error curve (lower = faster convergence).
            conv_auc = float(np.mean(histories))

            f1_macros = [
                float(r["test_f1_macro"]) for r in m_runs if "test_f1_macro" in r
            ]
            mean_test_f1_macro = float(np.mean(f1_macros)) if f1_macros else float("nan")
            std_test_f1_macro = (
                float(np.std(f1_macros, ddof=1)) if len(f1_macros) > 1 else 0.0
            )
            baseline_test_f1_macro = (
                float(baseline["test_f1_macro"]) if "test_f1_macro" in baseline else float("nan")
            )

            q25, q75 = np.percentile(val_errs, [25, 75])
            summary_rows.append({
                "dataset": ds_name,
                "method": method,
                "cv_strategy": bundle.cv_strategy,
                "n_runs": len(m_runs),
                "max_evals": max_evals,
                "best_val_err": float(np.min(val_errs)),
                "mean_val_err": float(np.mean(val_errs)),
                "std_val_err": float(np.std(val_errs, ddof=1)) if len(val_errs) > 1 else 0.0,
                "median_val_err": float(np.median(val_errs)),
                "iqr_val_err": float(q75 - q25),
                "mean_val_acc": float(1.0 - np.mean(val_errs)),
                "best_val_acc": float(1.0 - np.min(val_errs)),
                "mean_test_acc": float(np.mean(test_accs)),
                "std_test_acc": float(np.std(test_accs, ddof=1)) if len(test_accs) > 1 else 0.0,
                "best_test_acc": float(np.max(test_accs)),
                "mean_test_f1_macro": mean_test_f1_macro,
                "std_test_f1_macro": std_test_f1_macro,
                "baseline_val_acc": float(baseline["val_accuracy"]),
                "baseline_test_acc": float(baseline["test_accuracy"]),
                "baseline_test_f1_macro": baseline_test_f1_macro,
                "mean_time_s": float(np.mean(times)),
                "mean_n_evals": float(np.mean(calls)),
                "mean_unique_evals": float(np.mean(uniqs)),
                "convergence_auc": conv_auc,
            })

        if "hybrid" in by_method:
            hybrid_runs = {r["seed"]: r for r in by_method["hybrid"]}
            ds_comparisons: list[dict[str, Any]] = []
            rng = np.random.default_rng(20261215)
            for other in methods:
                if other == "hybrid":
                    continue
                other_runs = {r["seed"]: r for r in by_method[other]}
                common_seeds = sorted(hybrid_runs.keys() & other_runs.keys())
                hybrid_errs = [hybrid_runs[s]["best_score"] for s in common_seeds]
                other_errs = [other_runs[s]["best_score"] for s in common_seeds]
                stat, p_val = _safe_wilcoxon(hybrid_errs, other_errs)
                diffs = np.asarray(hybrid_errs, dtype=float) - np.asarray(other_errs, dtype=float)
                hybrid_wins = int(np.sum(diffs < -1e-12))
                ties = int(np.sum(np.abs(diffs) <= 1e-12))
                other_wins = int(np.sum(diffs > 1e-12))
                n_nonzero = hybrid_wins + other_wins
                delta_acc = (np.asarray(other_errs) - np.asarray(hybrid_errs)) * 100.0
                ci_low, ci_high = _bootstrap_mean_ci(delta_acc, rng)
                ds_comparisons.append({
                    "dataset": ds_name,
                    "comparison": f"hybrid_vs_{other}",
                    "n_pairs": len(common_seeds),
                    "n_nonzero": n_nonzero,
                    "hybrid_wins": hybrid_wins,
                    "ties": ties,
                    "other_wins": other_wins,
                    "hybrid_mean_err": float(np.mean(hybrid_errs)),
                    "other_mean_err": float(np.mean(other_errs)),
                    "hybrid_minus_other_accuracy_pp": float(np.mean(delta_acc)),
                    "delta_accuracy_ci95_low_pp": ci_low,
                    "delta_accuracy_ci95_high_pp": ci_high,
                    "statistic": stat,
                    "p_value": p_val,
                    "significant_0_05": bool(p_val < 0.05),
                })
            wilcoxon_rows.extend(ds_comparisons)

        pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False)

    adjusted = _holm_adjust([row["p_value"] for row in wilcoxon_rows])
    for row, adjusted_p in zip(wilcoxon_rows, adjusted, strict=True):
        row["holm_p_value"] = adjusted_p
        row["holm_significant_0_05"] = bool(adjusted_p < 0.05)
    if wilcoxon_rows:
        pd.DataFrame(wilcoxon_rows).to_csv(out_dir / "wilcoxon.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    wilcoxon_df = pd.DataFrame(wilcoxon_rows)
    return summary_df, wilcoxon_df
