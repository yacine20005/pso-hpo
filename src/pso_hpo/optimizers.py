"""Optimization algorithms: Random Search, PSO, Adaptive Pattern Search, Hybrid PSO+LS, Optuna."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optuna

from pso_hpo.search_space import SearchSpace

ObjectiveFn = Callable[[np.ndarray], float]


@dataclass
class OptimizationResult:
    """Structured trace and outcome from a single optimization run."""

    method: str
    best_u: np.ndarray
    best_params: dict[str, float | int]
    best_score: float
    eval_history: list[float]
    all_points: list[tuple[list[float], float]]
    diversity_history: list[tuple[int, float]]
    local_search_events: list[dict[str, float | int | bool]]
    elapsed_s: float
    n_evals: int
    unique_evals: int


def _unique_evals_of(objective: ObjectiveFn) -> int:
    return int(getattr(objective, "unique_evals", 0))


def _validate_budget(max_evals: int) -> None:
    if max_evals <= 0:
        raise ValueError(f"max_evals must be greater than 0 (got {max_evals})")


def _validate_particle_count(n_particles: int) -> None:
    if (
        isinstance(n_particles, bool)
        or not isinstance(n_particles, (int, np.integer))
        or n_particles <= 0
    ):
        raise ValueError(f"n_particles must be a positive integer (got {n_particles!r})")


def run_random_search(
    objective: ObjectiveFn,
    space: SearchSpace,
    max_evals: int = 120,
    seed: int = 0,
) -> OptimizationResult:
    """Uniform random search over [0, 1]^d with strict evaluation budget."""
    _validate_budget(max_evals)
    t0 = time.perf_counter()
    rng = np.random.default_rng(np.random.PCG64(seed))

    best_u = np.zeros(space.dim, dtype=float)
    best_score = float("inf")
    eval_history: list[float] = []
    all_points: list[tuple[list[float], float]] = []

    for _ in range(max_evals):
        u = rng.uniform(0.0, 1.0, size=space.dim)
        score = float(objective(u))
        if score < best_score:
            best_score = score
            best_u = u.copy()
        eval_history.append(best_score)
        all_points.append((u.tolist(), score))

    return OptimizationResult(
        method="random",
        best_u=best_u,
        best_params=space.decode(best_u),
        best_score=best_score,
        eval_history=eval_history,
        all_points=all_points,
        diversity_history=[],
        local_search_events=[],
        elapsed_s=time.perf_counter() - t0,
        n_evals=len(eval_history),
        unique_evals=_unique_evals_of(objective) or len(eval_history),
    )


def run_pso(
    objective: ObjectiveFn,
    space: SearchSpace,
    max_evals: int = 120,
    n_particles: int = 12,
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 1.5,
    c2: float = 1.5,
    v_max: float = 0.25,
    seed: int = 0,
) -> OptimizationResult:
    """Standard Linear Inertia-Decay PSO in [0, 1]^d (Shi & Eberhart, 1998)."""
    _validate_budget(max_evals)
    _validate_particle_count(n_particles)
    t0 = time.perf_counter()
    rng = np.random.default_rng(np.random.PCG64(seed))
    dim = space.dim
    n_p = min(n_particles, max_evals)

    X = rng.uniform(0.0, 1.0, size=(n_p, dim))
    V = rng.uniform(-v_max * 0.5, v_max * 0.5, size=(n_p, dim))
    pbest_X = X.copy()
    pbest_scores = np.full(n_p, float("inf"))

    gbest_X = X[0].copy()
    gbest_score = float("inf")
    eval_history: list[float] = []
    all_points: list[tuple[list[float], float]] = []
    diversity_history: list[tuple[int, float]] = []

    def _record_diversity(eval_idx: int) -> None:
        centroid = X.mean(axis=0)
        div = float(np.mean(np.linalg.norm(X - centroid, axis=1)))
        diversity_history.append((eval_idx, div))

    # Initial swarm evaluation.
    for i in range(n_p):
        if len(eval_history) >= max_evals:
            break
        score = float(objective(X[i]))
        pbest_scores[i] = score
        if score < gbest_score:
            gbest_score = score
            gbest_X = X[i].copy()
        eval_history.append(gbest_score)
        all_points.append((X[i].tolist(), score))
    _record_diversity(len(eval_history))

    # Main velocity/position loop.
    while len(eval_history) < max_evals:
        progress = len(eval_history) / max(1, max_evals)
        w = w_max - (w_max - w_min) * progress

        for i in range(n_p):
            if len(eval_history) >= max_evals:
                break
            r1 = rng.uniform(0.0, 1.0, size=dim)
            r2 = rng.uniform(0.0, 1.0, size=dim)
            V[i] = w * V[i] + c1 * r1 * (pbest_X[i] - X[i]) + c2 * r2 * (gbest_X - X[i])
            V[i] = np.clip(V[i], -v_max, v_max)

            X_raw = X[i] + V[i]
            hit_bound = (X_raw < 0.0) | (X_raw > 1.0)
            X[i] = np.clip(X_raw, 0.0, 1.0)
            V[i][hit_bound] = 0.0

            score = float(objective(X[i]))
            if score < pbest_scores[i]:
                pbest_scores[i] = score
                pbest_X[i] = X[i].copy()
            if score < gbest_score:
                gbest_score = score
                gbest_X = X[i].copy()
            eval_history.append(gbest_score)
            all_points.append((X[i].tolist(), score))

        _record_diversity(len(eval_history))

    return OptimizationResult(
        method="pso",
        best_u=gbest_X,
        best_params=space.decode(gbest_X),
        best_score=gbest_score,
        eval_history=eval_history,
        all_points=all_points,
        diversity_history=diversity_history,
        local_search_events=[],
        elapsed_s=time.perf_counter() - t0,
        n_evals=len(eval_history),
        unique_evals=_unique_evals_of(objective) or len(eval_history),
    )


def pattern_search_local(
    eval_fn: Callable[[np.ndarray], float],
    space: SearchSpace,
    start_u: np.ndarray,
    start_score: float,
    max_local_evals: int,
    init_step: float = 0.12,
    min_step: float = 0.015,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, int]:
    """Opportunistic coordinate pattern search adapted for mixed continuous/discrete spaces."""
    if rng is None:
        rng = np.random.default_rng()

    current_u = start_u.copy()
    current_score = float(start_score)
    delta = init_step
    evals_used = 0
    dim = space.dim

    while evals_used < max_local_evals and delta >= min_step:
        improved_in_cycle = False
        coords = rng.permutation(dim)

        for j in coords:
            if evals_used >= max_local_evals:
                break
            step_j = max(delta, space.step_size_unit(int(j)))
            directions = [1.0, -1.0] if rng.random() < 0.5 else [-1.0, 1.0]

            for sign in directions:
                if evals_used >= max_local_evals:
                    break
                cand_u = current_u.copy()
                cand_u[j] = float(np.clip(current_u[j] + sign * step_j, 0.0, 1.0))
                if abs(cand_u[j] - current_u[j]) < 1e-12:
                    continue

                cand_score = float(eval_fn(cand_u))
                evals_used += 1
                if cand_score < current_score:
                    current_u = cand_u
                    current_score = cand_score
                    improved_in_cycle = True
                    break

        if not improved_in_cycle:
            delta *= 0.5

    return current_u, current_score, evals_used


def run_hybrid_pso_ls(
    objective: ObjectiveFn,
    space: SearchSpace,
    max_evals: int = 120,
    n_particles: int = 12,
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 1.5,
    c2: float = 1.5,
    v_max: float = 0.25,
    stagnation_patience: int | None = 2,
    ls_budget: int = 12,
    final_polish_budget: int = 16,
    seed: int = 0,
) -> OptimizationResult:
    """Memetic Hybrid PSO + Adaptive Pattern Search with Lamarckian reinjection."""
    _validate_budget(max_evals)
    _validate_particle_count(n_particles)
    if stagnation_patience is not None and stagnation_patience <= 0:
        raise ValueError("stagnation_patience must be positive or None")
    if ls_budget <= 0:
        raise ValueError("ls_budget must be greater than 0")
    if final_polish_budget < 0:
        raise ValueError("final_polish_budget must not be negative")
    t0 = time.perf_counter()
    rng = np.random.default_rng(np.random.PCG64(seed))
    dim = space.dim
    n_p = min(n_particles, max_evals)
    polish_reserve = min(final_polish_budget, max(0, max_evals - n_p))
    main_budget = max_evals - polish_reserve

    X = rng.uniform(0.0, 1.0, size=(n_p, dim))
    V = rng.uniform(-v_max * 0.5, v_max * 0.5, size=(n_p, dim))
    pbest_X = X.copy()
    pbest_scores = np.full(n_p, float("inf"))

    gbest_X = X[0].copy()
    gbest_score = float("inf")
    eval_history: list[float] = []
    all_points: list[tuple[list[float], float]] = []
    diversity_history: list[tuple[int, float]] = []
    ls_events: list[dict[str, float | int | bool]] = []

    def _record_diversity() -> None:
        centroid = X.mean(axis=0)
        div = float(np.mean(np.linalg.norm(X - centroid, axis=1)))
        diversity_history.append((len(eval_history), div))

    def _tracked_eval(u: np.ndarray) -> float:
        nonlocal gbest_X, gbest_score
        score = float(objective(u))
        if score < gbest_score:
            gbest_score = score
            gbest_X = u.copy()
        eval_history.append(gbest_score)
        all_points.append((u.tolist(), score))
        return score

    # Initial swarm evaluation.
    for i in range(n_p):
        if len(eval_history) >= main_budget:
            break
        score = _tracked_eval(X[i])
        pbest_scores[i] = score
    _record_diversity()

    stagnation_count = 0

    while len(eval_history) < main_budget:
        progress = len(eval_history) / max(1, max_evals)
        w = w_max - (w_max - w_min) * progress
        iter_start_best = gbest_score

        for i in range(n_p):
            if len(eval_history) >= main_budget:
                break
            r1 = rng.uniform(0.0, 1.0, size=dim)
            r2 = rng.uniform(0.0, 1.0, size=dim)
            V[i] = w * V[i] + c1 * r1 * (pbest_X[i] - X[i]) + c2 * r2 * (gbest_X - X[i])
            V[i] = np.clip(V[i], -v_max, v_max)

            X_raw = X[i] + V[i]
            hit_bound = (X_raw < 0.0) | (X_raw > 1.0)
            X[i] = np.clip(X_raw, 0.0, 1.0)
            V[i][hit_bound] = 0.0

            score = _tracked_eval(X[i])
            if score < pbest_scores[i]:
                pbest_scores[i] = score
                pbest_X[i] = X[i].copy()

        _record_diversity()

        if gbest_score < iter_start_best - 1e-12:
            stagnation_count = 0
        else:
            stagnation_count += 1

        remaining_main = main_budget - len(eval_history)
        if (
            stagnation_patience is not None
            and stagnation_count >= stagnation_patience
            and remaining_main > 0
        ):
            budget_here = min(ls_budget, remaining_main)
            before_score = gbest_score
            refined_u, refined_score, used = pattern_search_local(
                _tracked_eval,
                space,
                gbest_X,
                gbest_score,
                max_local_evals=budget_here,
                init_step=0.08,
                min_step=0.01,
                rng=rng,
            )
            improved = refined_score < before_score - 1e-12
            if improved:
                # Lamarckian reinjection into the worst particle so the swarm tracks the refined peak.
                worst_idx = int(np.argmax(pbest_scores))
                X[worst_idx] = refined_u.copy()
                V[worst_idx] = 0.0
                pbest_X[worst_idx] = refined_u.copy()
                pbest_scores[worst_idx] = refined_score
                _record_diversity()

            ls_events.append({
                "eval_idx": len(eval_history),
                "score_before": before_score,
                "score_after": gbest_score,
                "improved": improved,
                "evals_used": used,
                "phase": "memetic",
            })
            stagnation_count = 0

    # Final local polish on remaining reserved budget.
    remaining_total = max_evals - len(eval_history)
    if remaining_total > 0:
        before_score = gbest_score
        _, refined_score, used = pattern_search_local(
            _tracked_eval,
            space,
            gbest_X,
            gbest_score,
            max_local_evals=remaining_total,
            init_step=0.04,
            min_step=0.005,
            rng=rng,
        )
        ls_events.append({
            "eval_idx": len(eval_history),
            "score_before": before_score,
            "score_after": gbest_score,
            "improved": refined_score < before_score - 1e-12,
            "evals_used": used,
            "phase": "final_polish",
        })

    return OptimizationResult(
        method="hybrid",
        best_u=gbest_X,
        best_params=space.decode(gbest_X),
        best_score=gbest_score,
        eval_history=eval_history,
        all_points=all_points,
        diversity_history=diversity_history,
        local_search_events=ls_events,
        elapsed_s=time.perf_counter() - t0,
        n_evals=len(eval_history),
        unique_evals=_unique_evals_of(objective) or len(eval_history),
    )


def run_pso_with_stagnation_search(
    objective: ObjectiveFn,
    space: SearchSpace,
    max_evals: int = 120,
    n_particles: int = 12,
    w_max: float = 0.9,
    w_min: float = 0.4,
    seed: int = 0,
) -> OptimizationResult:
    """PSO with local search on stagnation, without the terminal polish."""
    result = run_hybrid_pso_ls(
        objective,
        space,
        max_evals=max_evals,
        n_particles=n_particles,
        w_max=w_max,
        w_min=w_min,
        final_polish_budget=0,
        seed=seed,
    )
    result.method = "pso_ls_stagnation"
    return result


def run_pso_with_final_polish(
    objective: ObjectiveFn,
    space: SearchSpace,
    max_evals: int = 120,
    n_particles: int = 12,
    w_max: float = 0.9,
    w_min: float = 0.4,
    seed: int = 0,
) -> OptimizationResult:
    """PSO with the terminal local polish, without local search on stagnation."""
    result = run_hybrid_pso_ls(
        objective,
        space,
        max_evals=max_evals,
        n_particles=n_particles,
        w_max=w_max,
        w_min=w_min,
        stagnation_patience=None,
        seed=seed,
    )
    result.method = "pso_final_polish"
    return result


def run_optuna_tpe(
    objective: ObjectiveFn,
    space: SearchSpace,
    max_evals: int = 120,
    seed: int = 0,
) -> OptimizationResult:
    """Bayesian Optimization (Optuna TPE) over the identical [0, 1]^d space and budget."""
    _validate_budget(max_evals)
    t0 = time.perf_counter()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    best_u = np.zeros(space.dim, dtype=float)
    best_score = float("inf")
    eval_history: list[float] = []
    all_points: list[tuple[list[float], float]] = []

    def _optuna_obj(trial: optuna.Trial) -> float:
        nonlocal best_u, best_score
        u = np.array(
            [trial.suggest_float(f"u_{j}", 0.0, 1.0) for j in range(space.dim)],
            dtype=float,
        )
        score = float(objective(u))
        if score < best_score:
            best_score = score
            best_u = u.copy()
        eval_history.append(best_score)
        all_points.append((u.tolist(), score))
        return score

    study.optimize(_optuna_obj, n_trials=max_evals)

    return OptimizationResult(
        method="optuna",
        best_u=best_u,
        best_params=space.decode(best_u),
        best_score=best_score,
        eval_history=eval_history,
        all_points=all_points,
        diversity_history=[],
        local_search_events=[],
        elapsed_s=time.perf_counter() - t0,
        n_evals=len(eval_history),
        unique_evals=_unique_evals_of(objective) or len(eval_history),
    )


OPTIMIZERS = {
    "random": run_random_search,
    "pso": run_pso,
    "pso_ls_stagnation": run_pso_with_stagnation_search,
    "pso_final_polish": run_pso_with_final_polish,
    "hybrid": run_hybrid_pso_ls,
    "optuna": run_optuna_tpe,
}
