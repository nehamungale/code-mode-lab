import pytest
from pydantic import ValidationError

from code_mode_lab.lab.tools import LabSession, NoInput, ToolError

F = {"polymer_pct": 20, "surfactant_pct": 2, "compression_kn": 12}


def call(s: LabSession, name: str, inp: dict) -> dict:
    tool = s.tools[name]
    return tool.fn(tool.input_model.model_validate(inp))


def test_budget_is_enforced_by_the_lab():
    s = LabSession(seed=0, budget=2)
    assert call(s, "run_experiment", F)["experiments_remaining"] == 1
    call(s, "run_experiment", F)
    with pytest.raises(ToolError, match="report_result"):
        call(s, "run_experiment", F)


def test_gp_tools_need_data_and_a_fit():
    s = LabSession(seed=0, budget=10)
    with pytest.raises(ToolError):
        call(s, "fit_gp", {})
    with pytest.raises(ToolError, match="fit_gp"):
        call(s, "propose", {})
    for p in (10, 20, 30):
        call(s, "run_experiment", {**F, "polymer_pct": p})
    fit = call(s, "fit_gp", {})
    assert fit["fitted_on_experiments"] == 3
    assert set(call(s, "propose", {})) >= {"polymer_pct", "predicted_mean_pct"}


def test_bad_inputs_raise_validation_errors():
    s = LabSession(seed=0, budget=10)
    with pytest.raises(ValidationError):
        s.tools["run_experiment"].input_model.model_validate({**F, "polymer_pct": 60})
    with pytest.raises(ValidationError):
        NoInput.model_validate({"surprise": 1})


def test_outcome_scores_reported_and_measured_separately():
    s = LabSession(seed=0, budget=10)
    call(s, "run_experiment", F)
    call(s, "report_result", {**F, "polymer_pct": 15, "expected_dissolution_pct": 70})
    out = s.outcome()
    assert out["stopped_early"] is True
    assert out["reported"]["polymer_pct"] == 15
    assert out["best_measured"]["polymer_pct"] == 20
    assert out["reported"]["regret"] != out["best_measured"]["regret"]


def test_api_specs_are_flat_and_closed():
    for spec in LabSession(seed=0, budget=1).api_tools():
        schema = spec["input_schema"]
        assert schema["type"] == "object"
        assert schema.get("additionalProperties") is False
        assert "$defs" not in schema and "title" not in schema


def test_no_fit_error_names_the_step_that_will_work():
    """FAILURES.md #6: 'call fit_gp first' with 0 experiments sent the model in circles."""
    s = LabSession(seed=0, budget=10)
    with pytest.raises(ToolError, match="Run 3 more with run_experiment"):
        call(s, "propose", {})
    for p in (10, 20, 30):
        call(s, "run_experiment", {**F, "polymer_pct": p})
    with pytest.raises(ToolError, match="Call fit_gp first"):
        call(s, "propose", {})


def test_documented_return_fields_match_what_tools_return():
    """FAILURES.md #7: in code mode the model writes result['key'] before seeing a result,
    so the description must list the real keys. This stops the docs drifting."""
    s = LabSession(seed=0, budget=10)
    outputs = {"run_experiment": call(s, "run_experiment", F)}
    for p in (10, 30):
        call(s, "run_experiment", {**F, "polymer_pct": p})
    outputs["fit_gp"] = call(s, "fit_gp", {})
    outputs["predict"] = call(s, "predict", F)
    outputs["propose"] = call(s, "propose", {})
    outputs["report_result"] = call(s, "report_result", {**F, "expected_dissolution_pct": 50})
    for name, out in outputs.items():
        returns = s.tools[name].description.split("Returns:")[1]
        for key in out:
            assert key in returns, f"{name} returns {key!r} but its description doesn't say so"
