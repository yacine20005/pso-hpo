"""Command-line interface for pso-hpo."""

from __future__ import annotations

import argparse
from pathlib import Path

from pso_hpo.benchmark import run_benchmark
from pso_hpo.datasets import load_dataset
from pso_hpo.evaluation import HPOObjective, evaluate_default_baseline, evaluate_on_test
from pso_hpo.optimizers import OPTIMIZERS
from pso_hpo.plots import generate_all_plots
from pso_hpo.search_space import MLP_SEARCH_SPACE

PSO_METHODS = ("pso", "pso_ls_stagnation", "pso_final_polish", "hybrid")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pso-hpo",
        description="Memetic Hybrid PSO + Pattern Search for ML Hyperparameter Optimization",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare-data
    sub.add_parser("prepare-data", help="Download and prepare the 3 automotive/F1 datasets.")

    # run (single run)
    p_run = sub.add_parser("run", help="Run a single HPO experiment on one dataset.")
    p_run.add_argument("--dataset", choices=["vehicle", "car", "f1"], default="vehicle")
    p_run.add_argument("--method", choices=list(OPTIMIZERS.keys()), default="hybrid")
    p_run.add_argument("--max-evals", type=int, default=60)
    p_run.add_argument("--n-particles", type=int, default=12)
    p_run.add_argument("--seed", type=int, default=0)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run multi-seed benchmark across datasets.")
    p_bench.add_argument("--quick", action="store_true", help="Fast smoke preset (30 evals x 3 runs).")
    p_bench.add_argument("--datasets", nargs="+", choices=["vehicle", "car", "f1"], default=["vehicle", "car", "f1"])
    p_bench.add_argument(
        "--methods",
        nargs="+",
        choices=list(OPTIMIZERS.keys()),
        default=[
            "random",
            "pso",
            "pso_ls_stagnation",
            "pso_final_polish",
            "hybrid",
            "optuna",
        ],
    )
    p_bench.add_argument("--max-evals", type=int, default=120)
    p_bench.add_argument("--runs", type=int, default=10)
    p_bench.add_argument("--n-particles", type=int, default=12)
    p_bench.add_argument("--n-jobs", type=int, default=-2)
    p_bench.add_argument("--out-dir", type=Path, default=Path("results"))

    # plot
    p_plot = sub.add_parser("plot", help="Generate benchmark figures from saved results.")
    p_plot.add_argument("--results-dir", type=Path, default=Path("results"))

    args = parser.parse_args(argv)

    if args.command == "prepare-data":
        import sys
        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root))
        from scripts.prepare_data import prepare_all
        prepare_all()
        return 0

    if args.command == "run":
        if args.max_evals <= 0:
            p_run.error("--max-evals must be greater than 0")
        if args.method in PSO_METHODS and args.n_particles <= 0:
            p_run.error("--n-particles must be greater than 0")

        bundle = load_dataset(args.dataset)
        baseline = evaluate_default_baseline(bundle)
        objective = HPOObjective(bundle, MLP_SEARCH_SPACE)
        opt_fn = OPTIMIZERS[args.method]
        if args.method in PSO_METHODS:
            res = opt_fn(
                objective,
                MLP_SEARCH_SPACE,
                max_evals=args.max_evals,
                n_particles=args.n_particles,
                seed=args.seed,
            )
        else:
            res = opt_fn(objective, MLP_SEARCH_SPACE, max_evals=args.max_evals, seed=args.seed)

        test_metrics = evaluate_on_test(bundle, res.best_params)
        print(f"Dataset       : {bundle.description} ({bundle.split_strategy})")
        print(f"Method        : {res.method} (evals={res.n_evals}, unique={res.unique_evals}, time={res.elapsed_s:.2f}s)")
        print(f"Best CV Acc   : {1.0 - res.best_score:.4f} (Z={res.best_score:.4f}) vs Default CV {baseline['val_accuracy']:.4f}")
        print(f"Test Acc      : {test_metrics['test_accuracy']:.4f} vs Default Test {baseline['test_accuracy']:.4f}")
        print(f"Best Params   : {res.best_params}")
        return 0

    if args.command == "benchmark":
        max_evals = 30 if args.quick else args.max_evals
        n_runs = 3 if args.quick else args.runs
        if max_evals <= 0:
            p_bench.error("--max-evals must be greater than 0")
        if n_runs <= 0:
            p_bench.error("--runs must be greater than 0")
        if args.n_jobs == 0:
            p_bench.error("--n-jobs must not be 0")
        if any(method in PSO_METHODS for method in args.methods) and args.n_particles <= 0:
            p_bench.error("--n-particles must be greater than 0")

        summary_df, wilcoxon_df = run_benchmark(
            datasets=args.datasets,
            methods=args.methods,
            max_evals=max_evals,
            n_runs=n_runs,
            n_particles=args.n_particles,
            n_jobs=args.n_jobs,
            out_dir=args.out_dir,
        )
        print("\n=== Summary ===")
        print(summary_df[["dataset", "method", "best_val_acc", "mean_val_acc", "mean_test_acc", "baseline_test_acc", "mean_time_s"]].to_string(index=False))
        if not wilcoxon_df.empty:
            print("\n=== Wilcoxon Paired Tests ===")
            print(wilcoxon_df.to_string(index=False))
        return 0

    if args.command == "plot":
        paths = generate_all_plots(args.results_dir)
        for p in paths:
            print(f"Generated {p}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
