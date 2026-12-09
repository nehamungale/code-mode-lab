"""The lab as the model sees it: five tools over one session's oracle and GP.

Each tool takes a validated pydantic model and returns a JSON-ready dict.
Errors come in two kinds, and the loop treats them differently:
  - ToolError, pydantic.ValidationError: the model's fault, and it can fix them.
  - anything else: a bug on our side.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .oracle import NAMES, Formulation, Oracle
from .surrogate import MIN_POINTS, Surrogate


class ToolError(Exception):
    """A mistake the model can fix. The message is written for the model to read."""


class NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Report(Formulation):
    expected_dissolution_pct: float = Field(
        ge=0, le=100, description="Your estimate of the true (noise-free) % dissolved"
    )


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[[Any], dict | str]  # a str result is sent to the model as plain text

    def api_spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": _strip_titles(self.input_model.model_json_schema()),
        }


class Session(Protocol):
    """What an agent loop needs from a session. LabSession is one; codemode wraps one."""

    budget: int
    tools: dict[str, Tool]

    def api_tools(self) -> list[dict]: ...

    def outcome(self) -> dict: ...


class LabSession:
    """One run's lab: the oracle, the experiment budget, the latest GP fit, the report."""

    def __init__(self, seed: int, budget: int):
        self.oracle = Oracle(seed)
        self.budget = budget
        self.surrogate: Surrogate | None = None
        self.fitted_on = 0
        self.report: Report | None = None
        self.tools: dict[str, Tool] = {
            t.name: t
            for t in [
                Tool("run_experiment", RUN_DESC, Formulation, self.run_experiment),
                Tool("fit_gp", FIT_DESC, NoInput, self.fit_gp),
                Tool("predict", PREDICT_DESC, Formulation, self.predict),
                Tool("propose", PROPOSE_DESC, NoInput, self.propose),
                Tool("report_result", REPORT_DESC, Report, self.report_result),
            ]
        }

    def api_tools(self) -> list[dict]:
        return [t.api_spec() for t in self.tools.values()]

    # --- tools ---

    def run_experiment(self, f: Formulation) -> dict:
        used = len(self.oracle.history)
        if used >= self.budget:
            raise ToolError(f"No experiments left ({used}/{self.budget} used). Call report_result.")
        m = self.oracle.run(f)
        return {
            "dissolution_pct": round(m.dissolution_pct, 2),
            "replicate": m.replicate,
            "experiments_used": used + 1,
            "experiments_remaining": self.budget - used - 1,
        }

    def fit_gp(self, _: NoInput) -> dict:
        data = self.oracle.history
        if len(data) < MIN_POINTS:
            raise ToolError(f"fit_gp needs at least {MIN_POINTS} experiments; have {len(data)}.")
        self.surrogate = Surrogate(seed=len(data)).fit(data)
        self.fitted_on = len(data)
        best = max(data, key=lambda m: self.surrogate.predict(m.formulation).mean)
        return {
            "fitted_on_experiments": len(data),
            "length_scales": {k: round(v, 3) for k, v in self.surrogate.length_scales().items()},
            "noise_sd_pct": round(self.surrogate.noise_sd(), 2),
            "best_tested": {
                **best.formulation.model_dump(),
                **self._prediction(best.formulation),
            },
        }

    def predict(self, f: Formulation) -> dict:
        return self._prediction(f) | {"fitted_on_experiments": self._require_fit()}

    def propose(self, _: NoInput) -> dict:
        n = self._require_fit()
        f = self.surrogate.propose()
        return {
            **{k: round(v, 3) for k, v in f.model_dump().items()},
            **self._prediction(f),
            "fitted_on_experiments": n,
        }

    def report_result(self, r: Report) -> dict:
        self.report = r
        return {"recorded": True}

    # --- grading (never a tool) ---

    def outcome(self) -> dict:
        data = self.oracle.history
        regret = self.oracle.regret
        best = max(data, key=lambda m: m.dissolution_pct) if data else None
        reported = None
        if self.report is not None:
            f = Formulation(**self.report.model_dump(include=set(NAMES)))
            reported = {**self.report.model_dump(), "regret": regret(f)}
        return {
            "experiments_used": len(data),
            "budget": self.budget,
            "stopped_early": self.report is not None and len(data) < self.budget,
            "reported": reported,
            "best_measured": None
            if best is None
            else {
                **best.formulation.model_dump(),
                "dissolution_pct": best.dissolution_pct,
                "regret": regret(best.formulation),
            },
            "best_tested_regret": min((regret(m.formulation) for m in data), default=None),
            "optimum_pct": self.oracle.optimum,
        }

    def _require_fit(self) -> int:
        if self.surrogate is None:
            have = len(self.oracle.history)
            if have < MIN_POINTS:
                raise ToolError(
                    f"No GP fitted yet, and fit_gp needs {MIN_POINTS} experiments (have "
                    f"{have}). Run {MIN_POINTS - have} more with run_experiment first."
                )
            raise ToolError("No GP fitted yet. Call fit_gp first.")
        return self.fitted_on

    def _prediction(self, f: Formulation) -> dict:
        self._require_fit()
        p = self.surrogate.predict(f)
        return {"predicted_mean_pct": round(p.mean, 2), "predicted_sd_pct": round(p.sd, 2)}


def _strip_titles(schema: dict) -> dict:
    """pydantic adds 'title' everywhere; the model doesn't need it and it costs tokens."""
    out = {k: v for k, v in schema.items() if k != "title"}
    if "properties" in out:
        out["properties"] = {k: _strip_titles(v) for k, v in out["properties"].items()}
    return out


RUN_DESC = (
    "Run one physical experiment on a tablet formulation and measure % of drug dissolved "
    "at 30 minutes (higher is better). Uses 1 experiment from your budget. Measurements "
    "are noisy: repeating the same formulation gives a fresh, slightly different reading. "
    "Returns: dissolution_pct, replicate (how many times this exact formulation was run "
    "before), experiments_used, experiments_remaining."
)
FIT_DESC = (
    "Fit a Gaussian-process model to all experiments so far (needs at least 3). Returns "
    "length scales per input (short = response changes quickly along that input), the "
    "estimated measurement noise, and the tested formulation with the best predicted value. "
    "predict and propose use the latest fit; refit after new experiments. Returns: "
    "fitted_on_experiments, length_scales (one per input), noise_sd_pct, best_tested "
    "(polymer_pct, surfactant_pct, compression_kn, predicted_mean_pct, predicted_sd_pct)."
)
PREDICT_DESC = (
    "Predict % dissolved for a formulation using the latest GP fit, without running it. "
    "Returns the mean and standard deviation of the true (noise-free) value. Free: does "
    "not use the experiment budget. Returns: predicted_mean_pct, predicted_sd_pct, "
    "fitted_on_experiments."
)
PROPOSE_DESC = (
    "Suggest the next formulation to test, chosen by expected improvement on the latest GP "
    "fit. Balances exploring uncertain regions with exploiting good ones. Free: does not "
    "run the experiment. Returns: polymer_pct, surfactant_pct, compression_kn, "
    "predicted_mean_pct, predicted_sd_pct, fitted_on_experiments."
)
REPORT_DESC = (
    "Report your final answer: the formulation you believe has the highest true % dissolved, "
    "which need not be your highest single noisy reading. Calling this ends the run. "
    "Returns: recorded."
)
