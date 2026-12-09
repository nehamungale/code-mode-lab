"""Code mode through the unchanged direct loop, and the spec for format_result."""

import json

from test_direct_loop import F, FakeModel, go, reply, tool_use

from code_mode_lab.codemode import sandbox
from code_mode_lab.codemode.bridge import ExecResult
from code_mode_lab.codemode.session import (
    MAX_VALUE_CHARS,
    CodeModeSession,
    SandboxFailure,
    format_result,
)
from code_mode_lab.lab.tools import LabSession

# --- format_result: what the model reads ---


def test_ok_shows_status_and_value_as_json():
    text = format_result(ExecResult("ok", value={"best": 61.2, "n": 3}))
    assert text.splitlines()[0] == "status: ok"
    assert json.dumps({"best": 61.2, "n": 3}) in text
    assert "output" not in text and "error" not in text  # empty parts are left out


def test_output_is_included_when_there_is_some():
    text = format_result(ExecResult("ok", value=1, output="step 1\nstep 2\n"))
    assert "step 1\nstep 2" in text


def test_long_values_are_cut_with_a_note():
    big = list(range(5000))
    text = format_result(ExecResult("ok", value=big))
    assert len(text) < MAX_VALUE_CHARS + 300
    assert "cut" in text.lower()


def test_returning_nothing_gets_a_hint():
    text = format_result(ExecResult("ok", value=None))
    assert "last" in text.lower() and "expression" in text.lower()


def test_no_hint_when_the_program_printed_something():
    text = format_result(ExecResult("ok", value=None, output="did it\n"))
    assert "expression" not in text.lower()


def test_failures_show_status_error_and_output_but_no_value():
    tb = 'Traceback (most recent call last):\n  File "<program>", line 2\nZeroDivisionError'
    text = format_result(ExecResult("error", error=tb, output="trying...\n"))
    assert text.splitlines()[0] == "status: error"
    assert tb in text and "trying..." in text
    assert "value" not in text


def test_timeout_says_so_and_leaves_out_bookkeeping():
    text = format_result(ExecResult("timeout", error="Stopped after 30s", calls=7, duration_s=30.1))
    assert text.startswith("status: timeout") and "Stopped after 30s" in text
    assert "30.1" not in text and "calls" not in text  # for the log, not the model


# --- code mode through the direct loop (local runner, no Docker) ---


def code_session(budget=5, **kw):
    events = []
    s = CodeModeSession(
        LabSession(seed=0, budget=budget),
        start=sandbox.local,
        on_event=lambda type, data: events.append((type, data)),
        **kw,
    )
    return s, events


def run_loop(fake, session, tmp_path):
    from code_mode_lab.direct.loop import run
    from code_mode_lab.telemetry.trajectory import Trajectory, read

    with Trajectory("code", {}, tmp_path) as traj:
        result = run(session, traj, call_model=fake)
    return result, read(traj.path)


REPORT = {**F, "expected_dissolution_pct": 50}


def test_tool_set_is_execute_plus_the_same_report_result():
    s, _ = code_session()
    names = [t["name"] for t in s.api_tools()]
    assert names == ["execute", "report_result"]
    desc = s.tools["execute"].description
    assert "run_experiment(polymer_pct: float" in desc and "_call" not in desc
    assert "already defined" in desc and "Never define, replace or simulate" in desc
    assert s.tools["report_result"] is s.lab.tools["report_result"]


def test_execute_then_report(tmp_path):
    s, events = code_session()
    code = "for p in (10, 20, 30):\n    run_experiment(p, 2, 12)\nfit_gp()['best_tested']"
    fake = FakeModel(
        reply(tool_use("t1", "execute", {"code": code})),
        reply(tool_use("t2", "report_result", REPORT)),
    )
    result, _ = run_loop(fake, s, tmp_path)
    assert result["stop_reason"] == "reported" and result["experiments_used"] == 3
    [r] = fake.requests[1]["messages"][-1]["content"]
    assert not r["is_error"] and r["content"].startswith("status: ok")  # plain text, not JSON
    assert [t for t, _ in events].count("sandbox_tool_call") == 4
    assert ("execution", {"status": "ok", "calls": 4}) == (
        events[-1][0],
        {k: events[-1][1][k] for k in ("status", "calls")},
    )


def test_a_failed_execution_goes_back_to_the_model(tmp_path):
    s, _ = code_session()
    fake = FakeModel(
        reply(tool_use("t1", "execute", {"code": "run_experiment(99, 2, 12)"})),
        reply(tool_use("t2", "report_result", REPORT)),
    )
    result, _ = run_loop(fake, s, tmp_path)
    [r] = fake.requests[1]["messages"][-1]["content"]
    assert r["is_error"] and r["content"].startswith("status: error")
    assert "polymer_pct" in r["content"]
    assert result["stop_reason"] == "reported"


def test_a_broken_sandbox_stops_the_run(tmp_path):
    s, _ = code_session()
    s._start = lambda: sandbox.Process(["python3", "-c", "print('garbage', flush=True)"])
    fake = FakeModel(reply(tool_use("t1", "execute", {"code": "1"})))
    result, log = run_loop(fake, s, tmp_path)
    assert result["stop_reason"] == "harness_error"
    [err] = [e for e in log if e["type"] == "error"]
    assert err["data"]["kind"] == SandboxFailure.__name__
    assert "protocol_error" in err["data"]["error"]


def test_go_helper_is_still_direct_mode(tmp_path):
    """Sanity: the direct arm is untouched by the loop changes."""
    fake = FakeModel(reply(tool_use("t1", "report_result", REPORT)))
    result, _, _ = go(fake, tmp_path)
    assert result["stop_reason"] == "reported"


DONE = [
    {"tool": "run_experiment", "args": {"polymer_pct": 15, "surfactant_pct": 0,
     "compression_kn": 15}, "value": {"dissolution_pct": 23.34}},
]  # fmt: skip


def test_failure_lists_completed_calls_so_they_are_not_rerun():
    text = format_result(ExecResult("error", error="KeyError: 'value'", completed=DONE))
    assert "still count" in text
    assert "run_experiment(polymer_pct=15, surfactant_pct=0, compression_kn=15)" in text
    assert "23.34" in text


def test_success_does_not_repeat_the_calls():
    text = format_result(ExecResult("ok", value=1, completed=DONE))
    assert "run_experiment(" not in text  # the program's own return value is the summary


def test_many_completed_calls_are_capped():
    many = DONE * 100
    text = format_result(ExecResult("timeout", error="Stopped", completed=many))
    assert text.count("run_experiment(") == 30 and "70 earlier calls not shown" in text


def test_execute_description_warns_about_side_effects():
    s, _ = code_session()
    assert "still count" in s.tools["execute"].description


def test_a_simulated_lab_is_refused_and_logged(tmp_path):
    """FAILURES.md #9, the exact shape qwen wrote: a mock pointed at the tool name."""
    s, events = code_session()
    code = (
        "def mock_run_experiment(a, b, c):\n    return {}\nrun_experiment = mock_run_experiment\n1"
    )
    fake = FakeModel(
        reply(tool_use("t1", "execute", {"code": code})),
        reply(tool_use("t2", "report_result", REPORT)),
    )
    run_loop(fake, s, tmp_path)
    [r] = fake.requests[1]["messages"][-1]["content"]
    assert r["is_error"] and "real lab tool" in r["content"]
    [ex] = [d for t, d in events if t == "execution"]
    assert ex["rejected"] == "redefines_tool" and ex["calls"] == 0
