"""The spec for bridge.execute, as tests. They run the real runner as a local process."""

import dataclasses
import sys

import pytest

from code_mode_lab.codemode import sandbox
from code_mode_lab.codemode.bridge import MAX_LINE_CHARS, run_code
from code_mode_lab.lab.tools import LabSession

ALLOWED = ["run_experiment", "fit_gp", "predict", "propose"]  # report_result is not exposed
REPORT_ARGS = "{'polymer_pct': 20, 'surfactant_pct': 2, 'compression_kn': 12, " \
              "'expected_dissolution_pct': 50}"  # fmt: skip


def fake(script):
    """A 'sandbox' that runs `script` instead of the runner: for misbehaving senders."""
    return lambda: sandbox.Process([sys.executable, "-c", script])


def go(code, *, session=None, allowed=ALLOWED, start=sandbox.local, **kw):
    session = session or LabSession(seed=0, budget=10)
    procs, events = [], []

    def tracked():
        p = start()
        procs.append(p)
        return p

    result = run_code(
        session,
        code,
        allowed=allowed,
        start=tracked,
        on_event=lambda type, data: events.append((type, data)),
        **kw,
    )
    assert all(p.returncode is not None for p in procs), "a sandbox was left running"
    return result, session, events, procs


def test_returns_last_expression_and_runs_the_real_tool():
    r, session, _, _ = go("m = run_experiment(20, 2, 12)\nm['dissolution_pct']")
    assert r.status == "ok", r.error
    assert isinstance(r.value, float)
    assert len(session.oracle.history) == 1 and r.calls == 1
    assert r.duration_s > 0


def test_prints_are_returned_separately():
    r, *_ = go("print('thinking...')\n7")
    assert r.status == "ok" and r.value == 7 and r.output == "thinking...\n"


def test_tool_errors_are_exceptions_the_program_can_catch():
    r, *_ = go("try:\n    fit_gp()\nexcept ToolError as e:\n    msg = str(e)\nmsg")
    assert r.status == "ok" and "needs at least 3" in r.value


def test_bad_arguments_fail_the_program_with_a_traceback():
    r, session, _, _ = go("x = 1\nrun_experiment(99, 2, 12)")
    assert r.status == "error"
    assert "ToolError" in r.error and "polymer_pct" in r.error
    assert "run_experiment(99, 2, 12)" in r.error  # points at the model's own line
    assert session.oracle.history == []


@pytest.mark.parametrize("tool", ["report_result", "delete_everything"])
def test_tools_outside_the_allowed_set_are_refused(tool):
    r, session, _, _ = go(f"_call({tool!r}, {REPORT_ARGS})")  # bypassing the stubs
    assert r.status == "error" and "ToolError" in r.error
    assert session.report is None


def test_syntax_error_never_starts_a_sandbox():
    r, _, _, procs = go("def (")
    assert r.status == "error" and "SyntaxError" in r.error
    assert procs == []


def test_runtime_error_in_the_program():
    r, *_ = go("1 / 0")
    assert r.status == "error" and "ZeroDivisionError" in r.error


def test_call_cap_kills_a_runaway_loop():
    code = "while True:\n    try:\n        fit_gp()\n    except ToolError:\n        pass"
    r, _, _, procs = go(code, max_calls=5, timeout_s=20)
    assert r.status == "call_limit"
    assert r.calls == 5
    assert r.duration_s < 10  # killed, not left to hit the timeout
    assert procs[0].killed


@pytest.mark.parametrize("code", ["while True:\n    pass", "import time\ntime.sleep(60)"])
def test_watchdog_kills_a_program_that_never_finishes(code):
    r, _, _, procs = go(code, timeout_s=1)
    assert r.status == "timeout"
    assert 1 <= r.duration_s < 5
    assert procs[0].killed


def test_fast_program_is_not_killed_later_by_a_leftover_timer():
    r, _, _, procs = go("1", timeout_s=0.5)
    assert r.status == "ok"
    import time

    time.sleep(0.8)  # past the timeout: a timer that wasn't cancelled would fire now
    assert not procs[0].killed


@pytest.mark.parametrize(
    "script",
    [
        "print('not json at all', flush=True)",
        'print(\'{"type": "call"}\', flush=True)',  # missing fields
        'print(\'{"type": "call", "id": 1, "tool": "fit_gp", "args": [1]}\', flush=True)',
        'print(\'{"type": "shell", "cmd": "ls"}\', flush=True)',  # unknown type
        f"print('x' * {MAX_LINE_CHARS + 10}, flush=True)",  # oversized line
    ],
    ids=["not_json", "missing_fields", "args_not_object", "unknown_type", "oversized"],
)
def test_malformed_messages_stop_with_protocol_error(script):
    r, _, _, procs = go("1", start=fake(script + "\nimport time\ntime.sleep(60)"), timeout_s=20)
    assert r.status == "protocol_error"
    assert r.duration_s < 10  # killed at once, not left to hit the timeout
    assert procs[0].killed
    assert len(r.error) <= 300  # evidence, trimmed


def test_sandbox_dying_without_a_report_is_crashed():
    r, *_ = go("1", start=fake("import sys; sys.exit(0)"))
    assert r.status == "crashed"


def test_harness_bug_stops_with_harness_error():
    session = LabSession(seed=0, budget=10)

    def boom(_):
        raise RuntimeError("bug in our tool")

    session.tools["fit_gp"] = dataclasses.replace(session.tools["fit_gp"], fn=boom)
    r, _, _, procs = go("fit_gp()", session=session)
    assert r.status == "harness_error"
    assert "RuntimeError" in r.error and "bug in our tool" in r.error
    assert procs[0].killed


def test_tool_calls_are_logged_like_direct_mode():
    _, _, events, _ = go(
        "run_experiment(20, 2, 12)\ntry:\n    fit_gp()\nexcept ToolError:\n    pass"
    )
    assert [t for t, _ in events] == ["tool_call", "tool_result", "tool_call", "tool_result"]
    call, result = events[0][1], events[1][1]
    assert call["name"] == "run_experiment" and call["input"]["polymer_pct"] == 20
    assert result["id"] == call["id"] and result["is_error"] is False
    assert '"dissolution_pct"' in result["content"]  # JSON, as in direct mode
    assert events[3][1]["is_error"] is True


def test_completed_calls_are_kept_when_the_program_fails_later():
    """FAILURES.md #8: side effects before a crash stand, so the result must list them."""
    r, *_ = go("run_experiment(20, 2, 12)\ntry:\n    fit_gp()\nexcept ToolError:\n    pass\n1 / 0")
    assert r.status == "error"
    assert [c["tool"] for c in r.completed] == ["run_experiment"]  # the refused call isn't
    assert r.completed[0]["args"]["polymer_pct"] == 20
    assert "dissolution_pct" in r.completed[0]["value"]
