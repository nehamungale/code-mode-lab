"""The spec for direct/loop.py:run, written as tests. They fail until the loop exists."""

import copy
import dataclasses

import httpx
import pytest

from code_mode_lab.direct.loop import run
from code_mode_lab.lab.tools import LabSession
from code_mode_lab.llm import APIError
from code_mode_lab.telemetry.trajectory import Trajectory, read

F = {"polymer_pct": 20, "surfactant_pct": 2, "compression_kn": 12}
USAGE = {"input_tokens": 100, "output_tokens": 20}


def tool_use(id, name, input):
    return {"type": "tool_use", "id": id, "name": name, "input": input}


def text(s):
    return {"type": "text", "text": s}


def reply(*blocks, stop_reason="tool_use"):
    return {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": list(blocks),
        "stop_reason": stop_reason,
        "usage": dict(USAGE),
    }


class FakeModel:
    """Plays back scripted responses; keeps a copy of each request it was sent."""

    def __init__(self, *responses, repeat_last=False):
        self.responses, self.repeat_last, self.requests = list(responses), repeat_last, []

    def __call__(self, request):
        self.requests.append(copy.deepcopy(request))
        if len(self.responses) == 1 and self.repeat_last:
            return copy.deepcopy(self.responses[0])
        out = self.responses.pop(0)
        if isinstance(out, Exception):  # script an API failure (after retries gave up)
            raise out
        return out


def go(fake, tmp_path, budget=5, **kw):
    session = LabSession(seed=0, budget=budget)
    with Trajectory("direct", {}, tmp_path) as traj:
        result = run(session, traj, call_model=fake, **kw)
    return result, read(traj.path), session


def last_tool_results(request):
    msg = request["messages"][-1]
    assert msg["role"] == "user"
    return msg["content"]


def test_happy_path_ends_on_report_without_another_call(tmp_path):
    thinking = {"type": "thinking", "thinking": "", "signature": "sig"}
    fake = FakeModel(
        reply(thinking, text("trying one"), tool_use("t1", "run_experiment", F)),
        reply(tool_use("t2", "report_result", {**F, "expected_dissolution_pct": 50})),
    )
    result, _, _ = go(fake, tmp_path)
    assert result["stop_reason"] == "reported"
    assert len(fake.requests) == 2
    # The assistant message goes back exactly as received, thinking block included.
    assert fake.requests[1]["messages"][1]["content"][0] == thinking
    [r] = last_tool_results(fake.requests[1])
    assert r["tool_use_id"] == "t1" and not r.get("is_error")


def test_run_end_is_logged_once_with_totals(tmp_path):
    fake = FakeModel(
        reply(tool_use("t1", "run_experiment", F)),
        reply(tool_use("t2", "report_result", {**F, "expected_dissolution_pct": 50})),
    )
    result, events, _ = go(fake, tmp_path)
    ends = [e for e in events if e["type"] == "run_end"]
    assert len(ends) == 1 and ends[0]["data"] == result
    assert result["turns"] == 2
    assert result["input_tokens"] == 200 and result["output_tokens"] == 40
    assert result["cost_usd"] > 0
    assert result["experiments_used"] == 1 and result["stopped_early"] is True
    types = {e["type"] for e in events}
    assert {"llm_request", "llm_response", "tool_call", "tool_result"} <= types


@pytest.mark.parametrize(
    "call",
    [
        tool_use("t1", "run_experiment", {**F, "polymer_pct": 60}),  # out of range
        tool_use("t1", "run_experiment", {"polymer_pct": 20}),  # missing fields
        tool_use("t1", "make_coffee", {}),  # no such tool
        tool_use("t1", "propose", {}),  # ToolError: no fit yet
    ],
)
def test_model_fixable_errors_go_back_to_the_model(tmp_path, call):
    fake = FakeModel(
        reply(call),
        reply(tool_use("t2", "report_result", {**F, "expected_dissolution_pct": 50})),
    )
    result, _, _ = go(fake, tmp_path)
    assert result["stop_reason"] == "reported"
    [r] = last_tool_results(fake.requests[1])
    assert r["tool_use_id"] == "t1" and r["is_error"] is True
    assert isinstance(r["content"], str) and r["content"]


def test_bad_report_is_sent_back_not_accepted(tmp_path):
    fake = FakeModel(
        reply(
            tool_use(
                "t1", "report_result", {**F, "polymer_pct": 99, "expected_dissolution_pct": 50}
            )
        ),
        reply(text("ok, giving up"), stop_reason="end_turn"),
    )
    result, _, _ = go(fake, tmp_path)
    assert last_tool_results(fake.requests[1])[0]["is_error"] is True
    assert result["stop_reason"] == "no_report"
    assert result["reported"] is None


def test_parallel_calls_return_in_one_message_in_order(tmp_path):
    fake = FakeModel(
        reply(
            tool_use("a", "run_experiment", F),
            tool_use("b", "run_experiment", {**F, "polymer_pct": 30}),
        ),
        reply(tool_use("c", "report_result", {**F, "expected_dissolution_pct": 50})),
    )
    go(fake, tmp_path)
    second = fake.requests[1]["messages"]
    assert len(second) == 3  # task, assistant, ONE user message with both results
    assert [r["tool_use_id"] for r in last_tool_results(fake.requests[1])] == ["a", "b"]


def test_harness_bug_stops_the_run(tmp_path):
    def broken(_):
        raise ZeroDivisionError("bug in our code")

    fake = FakeModel(reply(tool_use("t1", "fit_gp", {})))
    session = LabSession(seed=0, budget=5)
    session.tools["fit_gp"] = dataclasses.replace(session.tools["fit_gp"], fn=broken)
    with Trajectory("direct", {}, tmp_path) as traj:
        result = run(session, traj, call_model=fake)
    assert result["stop_reason"] == "harness_error"
    assert len(fake.requests) == 1
    assert any(e["type"] == "error" for e in read(traj.path))


def test_turn_ceiling(tmp_path):
    fake = FakeModel(reply(tool_use("t", "predict", F)), repeat_last=True)
    result, _, _ = go(fake, tmp_path, max_turns=3)
    assert result["stop_reason"] == "max_turns"
    assert len(fake.requests) == 3


@pytest.mark.parametrize(
    "stop, expected",
    [("end_turn", "no_report"), ("max_tokens", "truncated"), ("refusal", "refusal")],
)
def test_other_endings(tmp_path, stop, expected):
    fake = FakeModel(reply(text("hmm"), stop_reason=stop))
    result, _, _ = go(fake, tmp_path)
    assert result["stop_reason"] == expected
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    "failure",
    [
        APIError(529, "overloaded_error", "busy", httpx.Headers()),
        httpx.ConnectError("connection refused"),
    ],
    ids=["api_error", "network_error"],
)
def test_api_failure_ends_the_run_cleanly(tmp_path, failure):
    """Retries happen inside call_model; if it still raises, the run ends, it doesn't crash."""
    fake = FakeModel(reply(tool_use("t1", "run_experiment", F)), failure)
    result, events, _ = go(fake, tmp_path)
    assert result["stop_reason"] == "api_error"
    assert result["turns"] == 2  # the failed call was still a model call
    assert result["experiments_used"] == 1  # work before the failure is kept and scored
    assert result["input_tokens"] == 100  # only the call that answered is counted
    [err] = [e for e in events if e["type"] == "error"]
    assert err["data"]["kind"] == type(failure).__name__
    assert sum(e["type"] == "run_end" for e in events) == 1
