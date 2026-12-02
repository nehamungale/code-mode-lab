"""The hidden ground truth: a synthetic tablet-dissolution experiment.

A toy response surface with a main peak, a decoy peak and an interaction term. It is
not a model of any real formulation. The agent may only ever see `run()` output.
"""

import hashlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize


class Formulation(BaseModel):
    """Inputs to one experiment. Out-of-range, NaN or unknown fields are rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    polymer_pct: float = Field(ge=5, le=40, description="Polymer, % w/w")
    surfactant_pct: float = Field(ge=0, le=5, description="Surfactant, % w/w")
    compression_kn: float = Field(ge=5, le=25, description="Compression force, kN")

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in NAMES], dtype=float)

    @classmethod
    def from_array(cls, x: np.ndarray) -> "Formulation":
        x = np.clip(x, BOUNDS[:, 0], BOUNDS[:, 1])
        return cls(**dict(zip(NAMES, map(float, x), strict=True)))


def _bounds(name: str) -> tuple[float, float]:
    prop = Formulation.model_json_schema()["properties"][name]
    return prop["minimum"], prop["maximum"]


# Derived from the model so validation and optimisation can't drift apart.
NAMES = tuple(Formulation.model_fields)
BOUNDS = np.array([_bounds(n) for n in NAMES], dtype=float)


def to_unit(x: np.ndarray) -> np.ndarray:
    return (x - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])


def from_unit(u: np.ndarray) -> np.ndarray:
    return BOUNDS[:, 0] + u * (BOUNDS[:, 1] - BOUNDS[:, 0])


def _response(u: np.ndarray) -> float:
    """Noise-free % dissolved at 30 min, for inputs scaled to [0, 1]."""
    main = 55 * np.exp(-np.sum(((u - [0.35, 0.65, 0.40]) / [0.22, 0.25, 0.30]) ** 2))
    decoy = 35 * np.exp(-np.sum(((u - [0.80, 0.20, 0.75]) / [0.25, 0.25, 0.25]) ** 2))
    interaction = 8 * u[1] * (1 - u[2])
    return float(25 + main + decoy + interaction)


@dataclass(frozen=True)
class Measurement:
    formulation: Formulation
    dissolution_pct: float
    replicate: int


class Oracle:
    """Runs experiments. Noise depends on (seed, formulation, replicate), not call order.

    So a given experiment reads the same in every run mode, however calls are ordered,
    while repeating a formulation still gives a fresh, independent reading.
    """

    def __init__(self, seed: int, noise_sd: float = 1.5):
        self.seed = seed
        self.noise_sd = noise_sd
        self.history: list[Measurement] = []
        self._replicates: dict[str, int] = {}

    def run(self, formulation: Formulation) -> Measurement:
        key = formulation.model_dump_json()
        replicate = self._replicates.get(key, 0)
        self._replicates[key] = replicate + 1
        digest = hashlib.sha256(f"{self.seed}|{key}|{replicate}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        value = self.true_value(formulation) + rng.normal(0, self.noise_sd)
        m = Measurement(formulation, float(np.clip(value, 0, 100)), replicate)
        self.history.append(m)
        return m

    # --- Grading only. Never expose anything below as a tool. ---

    def true_value(self, formulation: Formulation) -> float:
        return _response(to_unit(formulation.to_array()))

    @cached_property
    def optimum(self) -> float:
        """Best achievable noise-free value (grid search, then local refinement)."""
        axis = np.linspace(0, 1, 21)
        grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
        best = sorted(grid, key=_response, reverse=True)[:10]
        fits = [minimize(lambda u: -_response(u), b, bounds=[(0, 1)] * 3) for b in best]
        return max(-float(f.fun) for f in fits)

    def regret(self, formulation: Formulation) -> float:
        return self.optimum - self.true_value(formulation)
