"""Gaussian-process surrogate over measurements, plus expected-improvement proposals."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .oracle import BOUNDS, NAMES, Formulation, Measurement, from_unit, to_unit

MIN_POINTS = 3


@dataclass(frozen=True)
class Prediction:
    mean: float
    sd: float  # uncertainty in the underlying response, excluding measurement noise


class Surrogate:
    """Matern-5/2 GP on unit-scaled inputs. One length scale per input (ARD)."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._gp: GaussianProcessRegressor | None = None
        self._x: np.ndarray | None = None

    def fit(self, data: list[Measurement]) -> "Surrogate":
        if len(data) < MIN_POINTS:
            raise ValueError(f"need at least {MIN_POINTS} measurements, got {len(data)}")
        x = np.array([to_unit(m.formulation.to_array()) for m in data])
        y = np.array([m.dissolution_pct for m in data])
        kernel = ConstantKernel(1.0, (0.05, 20)) * Matern(
            np.full(len(NAMES), 0.5), (0.05, 5), nu=2.5
        ) + WhiteKernel(0.01, (1e-5, 0.5))
        gp = GaussianProcessRegressor(
            kernel, normalize_y=True, n_restarts_optimizer=4, random_state=self.seed
        )
        with warnings.catch_warnings():
            # With few points, hyperparameters landing on a bound is expected.
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(x, y)
        self._gp, self._x = gp, x
        return self

    def predict(self, formulation: Formulation) -> Prediction:
        mean, sd = self._predict(to_unit(formulation.to_array())[None, :])
        return Prediction(float(mean[0]), float(sd[0]))

    def length_scales(self) -> dict[str, float]:
        """Short = the response changes quickly along that input."""
        scales = self._fitted().kernel_.k1.k2.length_scale
        return dict(zip(NAMES, map(float, scales), strict=True))

    def noise_sd(self) -> float:
        """Fitted measurement noise, in % dissolved."""
        gp = self._fitted()
        return float(np.sqrt(gp.kernel_.k2.noise_level) * gp._y_train_std)

    def propose(self, n_candidates: int = 2048, xi: float = 0.01) -> Formulation:
        """Candidate with the highest expected improvement (maximising)."""
        u = qmc.Sobol(len(NAMES), seed=self.seed).random(n_candidates)
        mean, sd = self._predict(u)
        # Best posterior mean, not best reading: a lucky noisy reading would inflate it.
        incumbent = self._predict(self._x)[0].max()
        gain = mean - incumbent - xi
        z = gain / sd
        ei = gain * norm.cdf(z) + sd * norm.pdf(z)
        return Formulation.from_array(from_unit(u[int(np.argmax(ei))]))

    def _fitted(self) -> GaussianProcessRegressor:
        if self._gp is None:
            raise RuntimeError("surrogate not fitted: call fit() first")
        return self._gp

    def _predict(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gp = self._fitted()
        mean, sd = gp.predict(u, return_std=True)
        # sklearn's sd includes the WhiteKernel noise; subtract it, in y's units.
        noise_var = gp.kernel_.k2.noise_level * gp._y_train_std**2
        return mean, np.sqrt(np.maximum(sd**2 - noise_var, 1e-12))


def initial_design(n: int, seed: int) -> list[Formulation]:
    """Space-filling starting points (Latin hypercube)."""
    u = qmc.LatinHypercube(len(BOUNDS), seed=seed).random(n)
    return [Formulation.from_array(from_unit(row)) for row in u]
