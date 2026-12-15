"""Tests for normalized search space decoding and grid stepping."""

import numpy as np

from pso_hpo.search_space import MLP_SEARCH_SPACE, ParamSpec, SearchSpace


def test_decode_bounds_and_clamping() -> None:
    low_params = MLP_SEARCH_SPACE.decode(np.array([-0.5, 0.0, 0.0, 0.0, -1.0]))
    high_params = MLP_SEARCH_SPACE.decode(np.array([1.5, 1.0, 1.0, 1.0, 2.0]))

    assert np.isclose(low_params["learning_rate_init"], 1e-4)
    assert np.isclose(low_params["alpha"], 1e-5)
    assert low_params["n_layers"] == 1
    assert low_params["n_neurons"] == 16
    assert low_params["batch_size"] == 16

    assert np.isclose(high_params["learning_rate_init"], 1e-1)
    assert np.isclose(high_params["alpha"], 1e-1)
    assert high_params["n_layers"] == 3
    assert high_params["n_neurons"] == 128
    assert high_params["batch_size"] == 256


def test_log_float_midpoint_is_geometric_mean() -> None:
    spec = ParamSpec(name="lr", kind="log_float", low=1e-4, high=1e-2)
    assert np.isclose(spec.decode(0.5), 1e-3)


def test_int_step_snapping_and_unit_step() -> None:
    space = SearchSpace((ParamSpec(name="units", kind="int", low=16, high=128, step=8),))
    rng = np.random.default_rng(0)
    for u in rng.uniform(0.0, 1.0, size=100):
        val = space.decode(np.array([u]))["units"]
        assert isinstance(val, int)
        assert 16 <= val <= 128
        assert (val - 16) % 8 == 0

    step = space.step_size_unit(0)
    v0 = space.decode(np.array([0.0]))["units"]
    v1 = space.decode(np.array([step]))["units"]
    assert v1 - v0 == 8
