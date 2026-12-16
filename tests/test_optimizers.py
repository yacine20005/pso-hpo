"""Tests for optimizer convergence on Sphere/Rastrigin, budget caps, and determinism."""

import numpy as np
import pytest

from pso_hpo.optimizers import OPTIMIZERS
from pso_hpo.search_space import ParamSpec, SearchSpace


def _unit_space(dim: int = 5) -> SearchSpace:
    return SearchSpace(
        tuple(ParamSpec(name=f"x{i}", kind="float", low=-5.12, high=5.12) for i in range(dim))
    )


def _sphere_5d(space: SearchSpace):
    def _fn(u: np.ndarray) -> float:
        p = space.decode(u)
        x = np.array([p[f"x{i}"] for i in range(space.dim)], dtype=float)
        return float(np.sum(x**2))

    return _fn


def _rastrigin_5d(space: SearchSpace):
    def _fn(u: np.ndarray) -> float:
        p = space.decode(u)
        x = np.array([p[f"x{i}"] for i in range(space.dim)], dtype=float)
        return float(10.0 * len(x) + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))

    return _fn


def test_hybrid_converges_on_sphere_5d() -> None:
    space = _unit_space(5)
    fn = _sphere_5d(space)
    rand_res = OPTIMIZERS["random"](fn, space, max_evals=120, seed=42)
    hyb_120 = OPTIMIZERS["hybrid"](fn, space, max_evals=120, n_particles=12, seed=42)
    hyb_300 = OPTIMIZERS["hybrid"](fn, space, max_evals=300, n_particles=12, seed=42)

    assert hyb_120.best_score < rand_res.best_score
    assert hyb_120.best_score < 0.5
    assert hyb_300.best_score < 0.05


def test_hybrid_beats_random_on_rastrigin_5d() -> None:
    space = _unit_space(5)
    fn = _rastrigin_5d(space)
    rand_res = OPTIMIZERS["random"](fn, space, max_evals=150, seed=7)
    hyb_res = OPTIMIZERS["hybrid"](fn, space, max_evals=150, n_particles=12, seed=7)

    assert hyb_res.best_score < rand_res.best_score


@pytest.mark.parametrize(
    "method",
    ["random", "pso", "pso_ls_stagnation", "pso_final_polish", "hybrid", "optuna"],
)
@pytest.mark.parametrize("budget", [1, 25, 50, 120])
def test_strict_evaluation_budget_cap(method: str, budget: int) -> None:
    space = _unit_space(4)
    fn = _sphere_5d(space)
    calls = 0

    def _counted(u: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return fn(u)

    res = OPTIMIZERS[method](_counted, space, max_evals=budget, seed=1)
    assert 0 < calls <= budget
    assert res.n_evals == calls
    assert len(res.eval_history) == calls


def _unexpected_evaluation(_u: np.ndarray) -> float:
    pytest.fail("invalid inputs should be rejected before evaluation")


@pytest.mark.parametrize("method", list(OPTIMIZERS))
@pytest.mark.parametrize("budget", [0, -1])
def test_rejects_nonpositive_evaluation_budget(method: str, budget: int) -> None:
    with pytest.raises(ValueError, match="max_evals must be greater than 0"):
        OPTIMIZERS[method](_unexpected_evaluation, _unit_space(), max_evals=budget)


@pytest.mark.parametrize("method", ["pso", "pso_ls_stagnation", "pso_final_polish", "hybrid"])
@pytest.mark.parametrize("n_particles", [0, -1, 1.5, True])
def test_rejects_invalid_particle_count(method: str, n_particles: float) -> None:
    with pytest.raises(ValueError, match="n_particles must be a positive integer"):
        OPTIMIZERS[method](_unexpected_evaluation, _unit_space(), max_evals=1, n_particles=n_particles)


@pytest.mark.parametrize(
    ("method", "expected_phase"),
    [
        ("pso_ls_stagnation", "memetic"),
        ("pso_final_polish", "final_polish"),
        ("hybrid", None),
    ],
)
def test_hybrid_ablation_variants_are_distinguishable(method: str, expected_phase: str | None) -> None:
    space = SearchSpace(
        tuple(ParamSpec(name=f"x{i}", kind="int", low=0, high=10, step=1) for i in range(3))
    )

    def _discrete_fn(u: np.ndarray) -> float:
        p = space.decode(u)
        return float(sum((p[f"x{i}"] - 5) ** 2 for i in range(3)))

    result = OPTIMIZERS[method](
        _discrete_fn, space, max_evals=60, n_particles=8, seed=13
    )

    assert result.method == method
    assert result.n_evals <= 60
    phases = {str(event["phase"]) for event in result.local_search_events}
    if expected_phase == "memetic":
        assert "memetic" in phases
        assert "final_polish" not in phases
    elif expected_phase == "final_polish":
        assert "memetic" not in phases
        assert "final_polish" in phases
    else:
        assert phases <= {"memetic", "final_polish"}


def test_rejects_nonpositive_ls_budget() -> None:
    with pytest.raises(ValueError, match="ls_budget must be greater than 0"):
        OPTIMIZERS["hybrid"](_unexpected_evaluation, _unit_space(), max_evals=10, ls_budget=0)


@pytest.mark.parametrize(
    "method",
    ["random", "pso", "pso_ls_stagnation", "pso_final_polish", "hybrid", "optuna"],
)
def test_determinism_same_seed(method: str) -> None:
    space = _unit_space(4)
    fn = _sphere_5d(space)
    r1 = OPTIMIZERS[method](fn, space, max_evals=40, seed=123)
    r2 = OPTIMIZERS[method](fn, space, max_evals=40, seed=123)

    assert r1.best_score == r2.best_score
    assert r1.eval_history == r2.eval_history
