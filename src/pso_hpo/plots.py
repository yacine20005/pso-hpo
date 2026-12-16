"""Publication-grade Matplotlib visualizations for HPO benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pso_hpo.benchmark import _pad_histories
from pso_hpo.search_space import MLP_SEARCH_SPACE

METHOD_LABELS = {
    "random": "Random Search",
    "pso": "PSO",
    "pso_ls_stagnation": "PSO + local search on stagnation",
    "pso_final_polish": "PSO + final polish",
    "hybrid": "Hybrid PSO + Pattern Search",
    "optuna": "Optuna (TPE)",
}

METHOD_SHORT_LABELS = {
    "random": "Random",
    "pso": "PSO",
    "pso_ls_stagnation": "PSO + LS stall",
    "pso_final_polish": "PSO + polish",
    "hybrid": "Hybrid",
    "optuna": "Optuna",
}

# Colorblind-friendly Okabe-Ito palette.
METHOD_COLORS = {
    "random": "#7F7F7F",
    "pso": "#0072B2",
    "pso_ls_stagnation": "#E69F00",
    "pso_final_polish": "#CC79A7",
    "hybrid": "#D55E00",
    "optuna": "#009E73",
}

DATASET_TITLES = {
    "vehicle": "Vehicle Silhouettes (UCI)",
    "car": "Car Evaluation (UCI)",
    "f1": "Formula 1 Top-10 Points (2018–2024)",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "figure.dpi": 150,
    })


def _load_dataset_runs(results_dir: Path, dataset: str) -> dict[str, Any] | None:
    path = results_dir / dataset / "runs.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_convergence(payload: dict[str, Any], fig_dir: Path) -> Path:
    """Plot mean best validation error +/- 1 std across evaluations."""
    ds = payload["dataset"]
    runs = payload["runs"]
    baseline_err = payload["baseline"]["val_error"]
    methods = list(dict.fromkeys(r["method"] for r in runs))

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for method in methods:
        m_runs = [r for r in runs if r["method"] == method]
        hist = _pad_histories([r["eval_history"] for r in m_runs])
        evals = np.arange(1, hist.shape[1] + 1)
        mean = hist.mean(axis=0)
        std = hist.std(axis=0, ddof=1) if hist.shape[0] > 1 else np.zeros_like(mean)
        color = METHOD_COLORS.get(method, "#333333")
        label = METHOD_LABELS.get(method, method)
        ax.plot(evals, mean, label=label, color=color, linewidth=2.2)
        ax.fill_between(evals, mean - std, mean + std, color=color, alpha=0.14)

    ax.axhline(
        baseline_err,
        color="#222222",
        linestyle=":",
        linewidth=1.5,
        label=f"Default MLP baseline ({baseline_err:.4f})",
    )
    ax.set_title(f"Convergence Curve — {DATASET_TITLES.get(ds, ds)}")
    ax.set_xlabel("Objective Evaluations")
    ax.set_ylabel("Best Validation Error Z(x) = 1 - Acc_CV")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()

    out = fig_dir / f"convergence_{ds}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_boxplots(all_payloads: list[dict[str, Any]], fig_dir: Path) -> Path:
    """Plot 3-panel boxplots + individual run dots of final validation error."""
    fig, axes = plt.subplots(1, len(all_payloads), figsize=(4.6 * len(all_payloads), 4.5))
    if len(all_payloads) == 1:
        axes = [axes]

    rng = np.random.default_rng(0)
    for ax, payload in zip(axes, all_payloads):
        ds = payload["dataset"]
        runs = payload["runs"]
        methods = list(dict.fromkeys(r["method"] for r in runs))
        data = [[r["best_score"] for r in runs if r["method"] == m] for m in methods]
        labels = [METHOD_SHORT_LABELS.get(m, m) for m in methods]

        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.52, showfliers=False)
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(METHOD_COLORS.get(m, "#999999"))
            patch.set_alpha(0.35)
        for median in bp["medians"]:
            median.set_color("#111111")
            median.set_linewidth(1.8)

        for idx, (vals, m) in enumerate(zip(data, methods), start=1):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                color=METHOD_COLORS.get(m, "#333333"),
                s=22,
                alpha=0.85,
                zorder=3,
            )

        ax.axhline(
            payload["baseline"]["val_error"],
            color="#222222",
            linestyle=":",
            linewidth=1.3,
            label=f"Default MLP ({payload['baseline']['val_error']:.4f})",
        )
        ax.set_title(DATASET_TITLES.get(ds, ds))
        ax.set_ylabel("Final Validation Error Z(x)")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("Final Validation Error Distribution Across Independent Runs", y=1.02, fontsize=12)
    fig.tight_layout()
    out = fig_dir / "boxplots_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_exploration_exploitation(payload: dict[str, Any], fig_dir: Path) -> Path | None:
    """Plot swarm diversity vs best validation error with local search events for Hybrid PSO+LS."""
    ds = payload["dataset"]
    hybrid_runs = [r for r in payload["runs"] if r["method"] == "hybrid"]
    if not hybrid_runs:
        return None

    # Pick median-performing hybrid run as representative trace.
    hybrid_sorted = sorted(hybrid_runs, key=lambda r: r["best_score"])
    rep = hybrid_sorted[len(hybrid_sorted) // 2]
    div_hist = rep.get("diversity_history", [])
    if not div_hist:
        return None

    evals_div = [pt[0] for pt in div_hist]
    divs = [pt[1] for pt in div_hist]
    evals_err = np.arange(1, len(rep["eval_history"]) + 1)

    fig, ax_div = plt.subplots(figsize=(7.6, 4.5))
    ax_err = ax_div.twinx()
    ax_err.spines["top"].set_visible(False)

    l1 = ax_div.plot(
        evals_div,
        divs,
        color="#0072B2",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="Swarm Diversity (Exploration)",
    )
    l2 = ax_err.plot(
        evals_err,
        rep["eval_history"],
        color="#D55E00",
        linewidth=2.2,
        label="Best Validation Error Z(x) (Exploitation)",
    )

    ls_improved_plotted = False
    ls_noop_plotted = False
    for ev in rep.get("local_search_events", []):
        end_idx = int(ev["eval_idx"])
        used = max(1, int(ev.get("evals_used", 1)))
        start_idx = max(1, end_idx - used + 1)
        if ev.get("improved"):
            span_lbl = "Local search episode (improved gbest)" if not ls_improved_plotted else None
            ax_div.axvspan(start_idx, end_idx, color="#009E73", alpha=0.14, label=span_lbl)
            ax_div.axvline(end_idx, color="#009E73", linestyle="--", alpha=0.8, linewidth=1.3)
            ls_improved_plotted = True
        else:
            span_lbl = "Local search episode (no improvement)" if not ls_noop_plotted else None
            ax_div.axvspan(start_idx, end_idx, color="#6B7280", alpha=0.14, label=span_lbl)
            ls_noop_plotted = True

    ax_div.set_xlabel("Objective Evaluations")
    ax_div.set_ylabel("Mean Particle Distance to Centroid in [0, 1]^d", color="#0072B2")
    ax_err.set_ylabel("Best Validation Error Z(x)", color="#D55E00")
    ax_div.set_title(
        f"Exploration vs Exploitation (Hybrid seed={rep['seed']}) — {DATASET_TITLES.get(ds, ds)}",
        fontsize=10.5,
    )

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    wanted = {
        "Local search episode (improved gbest)",
        "Local search episode (no improvement)",
    }
    handles, h_labels = ax_div.get_legend_handles_labels()
    for h, hl in zip(handles, h_labels):
        if hl in wanted and hl not in labels:
            lines.append(h)
            labels.append(hl)
    ax_div.legend(lines, labels, loc="upper right", fontsize=8.2)
    fig.tight_layout()

    out = fig_dir / f"exploration_exploitation_{ds}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_landscape(payload: dict[str, Any], fig_dir: Path) -> Path | None:
    """Compare explored (log10 lr, log10 alpha) regions for Random Search vs Hybrid PSO+LS."""
    ds = payload["dataset"]
    runs = payload["runs"]
    rand_run = next((r for r in runs if r["method"] == "random" and "all_points" in r), None)
    hyb_run = next((r for r in runs if r["method"] == "hybrid" and "all_points" in r), None)
    if rand_run is None or hyb_run is None:
        return None

    def _extract_xy_acc(run: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lrs, alphas, accs = [], [], []
        for u, score in run["all_points"]:
            params = MLP_SEARCH_SPACE.decode(np.asarray(u, dtype=float))
            lrs.append(np.log10(float(params["learning_rate_init"])))
            alphas.append(np.log10(float(params["alpha"])))
            accs.append(1.0 - float(score))
        return np.array(lrs), np.array(alphas), np.array(accs)

    rx, ry, racc = _extract_xy_acc(rand_run)
    hx, hy, hacc = _extract_xy_acc(hyb_run)
    vmin = float(min(racc.min(), hacc.min()))
    vmax = float(max(racc.max(), hacc.max()))

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharex=True, sharey=True)
    sc = None
    for ax, x, y, acc, title in [
        (axes[0], rx, ry, racc, f"Random Search (best={racc.max():.4f})"),
        (axes[1], hx, hy, hacc, f"Hybrid PSO+LS (best={hacc.max():.4f})"),
    ]:
        sc = ax.scatter(x, y, c=acc, cmap="viridis", vmin=vmin, vmax=vmax, s=34, alpha=0.85, edgecolors="white", linewidths=0.4)
        best_i = int(np.argmax(acc))
        ax.scatter([x[best_i]], [y[best_i]], marker="*", s=160, color="#D55E00", edgecolors="black", linewidths=0.8, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("log10(learning_rate_init)")
    axes[0].set_ylabel("log10(alpha L2)")

    if sc is not None:
        fig.colorbar(sc, ax=axes, label="CV Accuracy", shrink=0.92)
    fig.suptitle(f"2D Hyperparameter Exploration (seed=0) — {DATASET_TITLES.get(ds, ds)}", y=1.02, fontsize=11.5)
    out = fig_dir / f"landscape_{ds}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_test_generalization(summary_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Grouped bar chart of final X_test accuracy across all datasets and methods."""
    datasets = list(dict.fromkeys(summary_df["dataset"]))
    methods = list(dict.fromkeys(summary_df["method"]))

    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    n_groups = len(datasets)
    n_bars = len(methods) + 1  # include default MLP baseline
    width = 0.8 / n_bars
    x = np.arange(n_groups)

    # Bar 0: Default MLP baseline
    base_vals = [
        float(summary_df[summary_df["dataset"] == d]["baseline_test_acc"].iloc[0]) for d in datasets
    ]
    ax.bar(x - 0.4 + width * 0.5, base_vals, width=width, color="#222222", alpha=0.75, label="Default MLP")

    for idx, method in enumerate(methods, start=1):
        means, stds = [], []
        for d in datasets:
            row = summary_df[(summary_df["dataset"] == d) & (summary_df["method"] == method)].iloc[0]
            means.append(float(row["mean_test_acc"]))
            stds.append(float(row["std_test_acc"]))
        ax.bar(
            x - 0.4 + width * (idx + 0.5),
            means,
            yerr=stds,
            capsize=3,
            width=width,
            color=METHOD_COLORS.get(method, "#666666"),
            alpha=0.9,
            label=METHOD_SHORT_LABELS.get(method, method),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_TITLES.get(d, d) for d in datasets])
    ax.set_ylabel("Untouched X_test Accuracy")
    min_acc = min(
        float(summary_df["mean_test_acc"].min()),
        float(summary_df["baseline_test_acc"].min()),
    )
    ax.set_ylim(max(0.5, min_acc - 0.06), 1.04)
    ax.set_title("Generalization Performance on Untouched Test Sets (Mean ± 1 Std)", pad=28)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        fontsize=8.2,
    )
    fig.tight_layout()

    out = fig_dir / "test_generalization.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def generate_all_plots(results_dir: Path = Path("results")) -> list[Path]:
    """Generate all benchmark figures from saved JSON/CSV results."""
    _configure_style()
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}. Run benchmark first.")
    summary_df = pd.read_csv(summary_path)

    generated: list[Path] = []
    payloads: list[dict[str, Any]] = []
    for ds in dict.fromkeys(summary_df["dataset"]):
        payload = _load_dataset_runs(results_dir, str(ds))
        if payload is not None:
            payloads.append(payload)
            generated.append(plot_convergence(payload, fig_dir))
            ee = plot_exploration_exploitation(payload, fig_dir)
            if ee is not None:
                generated.append(ee)
            ls = plot_landscape(payload, fig_dir)
            if ls is not None:
                generated.append(ls)

    if payloads:
        generated.append(plot_boxplots(payloads, fig_dir))
    generated.append(plot_test_generalization(summary_df, fig_dir))
    return generated
