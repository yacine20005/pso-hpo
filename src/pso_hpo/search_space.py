"""Normalized [0, 1]^d hyperparameter search space with log and discrete decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    """Specification for a single hyperparameter dimension."""

    name: str
    kind: Literal["float", "log_float", "int"]
    low: float
    high: float
    step: int | None = None

    def decode(self, u: float) -> float | int:
        """Map a scalar u in [0, 1] to the concrete hyperparameter value."""
        u_clamped = float(np.clip(u, 0.0, 1.0))
        if self.kind == "log_float":
            log_low = np.log10(self.low)
            log_high = np.log10(self.high)
            return float(10.0 ** (log_low + u_clamped * (log_high - log_low)))
        if self.kind == "float":
            return float(self.low + u_clamped * (self.high - self.low))
        if self.kind == "int":
            raw = self.low + u_clamped * (self.high - self.low)
            if self.step is not None and self.step > 1:
                snapped = self.low + round((raw - self.low) / self.step) * self.step
            else:
                snapped = round(raw)
            return int(np.clip(snapped, int(self.low), int(self.high)))
        raise ValueError(f"Unsupported param kind: {self.kind}")

    def unit_step(self) -> float:
        """Minimum step in [0, 1] guaranteed to advance a discrete parameter by one grid step."""
        if self.kind != "int":
            return 0.0
        span = self.high - self.low
        if span <= 0:
            return 0.0
        increment = self.step if (self.step is not None and self.step > 0) else 1
        return float(increment / span)


class SearchSpace:
    """Model-agnostic search space mapping [0, 1]^d vectors to hyperparameter dicts."""

    def __init__(self, specs: tuple[ParamSpec, ...]) -> None:
        if not specs:
            raise ValueError("SearchSpace requires at least one ParamSpec.")
        self.specs = specs

    @property
    def dim(self) -> int:
        return len(self.specs)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    def decode(self, u: np.ndarray) -> dict[str, float | int]:
        """Decode a vector u in [0, 1]^d into a concrete hyperparameter dictionary."""
        if len(u) != self.dim:
            raise ValueError(f"Expected vector of length {self.dim}, got {len(u)}.")
        return {spec.name: spec.decode(float(val)) for spec, val in zip(self.specs, u)}

    def step_size_unit(self, j: int) -> float:
        """Return minimum meaningful normalized step size for coordinate j."""
        return self.specs[j].unit_step()

    def config_key(self, params: dict[str, float | int]) -> tuple[float | int, ...]:
        """Build a deterministic hashable cache key for a decoded configuration."""
        key: list[float | int] = []
        for spec in self.specs:
            val = params[spec.name]
            if spec.kind == "int":
                key.append(int(val))
            else:
                key.append(float(f"{float(val):.6g}"))
        return tuple(key)


MLP_SEARCH_SPACE = SearchSpace(
    specs=(
        ParamSpec(name="learning_rate_init", kind="log_float", low=1e-4, high=1e-1),
        ParamSpec(name="alpha", kind="log_float", low=1e-5, high=1e-1),
        ParamSpec(name="n_layers", kind="int", low=1, high=3, step=1),
        ParamSpec(name="n_neurons", kind="int", low=16, high=128, step=8),
        ParamSpec(name="batch_size", kind="int", low=16, high=256, step=16),
    )
)
