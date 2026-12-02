import pytest

from code_mode_lab.telemetry.pricing import cost_usd
from code_mode_lab.telemetry.trajectory import Trajectory, read

USAGE = {
    "input_tokens": 1_000_000,
    "output_tokens": 1_000_000,
    "cache_creation_input_tokens": 1_000_000,
    "cache_read_input_tokens": 1_000_000,
}


def test_cost_counts_every_bucket():
    assert cost_usd("claude-opus-5-5", USAGE) == pytest.approx(4 + 20 + 5 + 0.20)
    one_hour = {**USAGE, "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000}}
    assert cost_usd("claude-opus-5-5", one_hour) == pytest.approx(4 + 20 + 8 + 0.20)


def test_unknown_cost_is_none_not_zero():
    assert cost_usd("some-other-model", USAGE) is None
    assert cost_usd("claude-haiku-5-5", USAGE) is None  # over the 100K-prompt tier


def test_round_trip(tmp_path):
    with Trajectory("direct", {"seed": 1}, tmp_path) as t:
        t.log("tool_call", name="run_experiment", input={"polymer_pct": 20})
        t.llm_response({"model": "claude-opus-5-5", "usage": USAGE}, latency_s=0.5)
    events = read(t.path)
    assert [e["seq"] for e in events] == [0, 1, 2]
    assert [e["type"] for e in events] == ["run_start", "tool_call", "llm_response"]
    assert events[2]["data"]["cost_usd"] > 0


def test_crash_is_logged_and_truncated_tail_is_tolerated(tmp_path):
    with pytest.raises(RuntimeError), Trajectory("direct", {}, tmp_path) as t:
        raise RuntimeError("boom")
    with t.path.open("a") as f:
        f.write('{"run_id": "trunc')
    assert [e["type"] for e in read(t.path)] == ["run_start", "error"]


def test_nan_fails_loudly(tmp_path):
    with Trajectory("direct", {}, tmp_path) as t, pytest.raises(ValueError):
        t.log("tool_result", value=float("nan"))
