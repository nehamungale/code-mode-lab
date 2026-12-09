"""Code mode as a tool set, so the direct loop runs it unchanged.

Same loop, same prompt, same report_result, same scoring. The only difference between the
two arms is the tools: direct mode gets the five lab tools; code mode gets `execute` (a
program that calls four of them in a sandbox) plus report_result.
"""

import json
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from ..lab.tools import LabSession, Tool, ToolError
from . import sandbox
from .bridge import ExecResult, OnEvent, run_code
from .runner import MAX_OUTPUT_CHARS
from .stubs import api_reference

ALLOWED = ("run_experiment", "fit_gp", "predict", "propose")  # not report_result: design (a)
MAX_VALUE_CHARS = 4000
MAX_COMPLETED_LINES = 30  # most recent calls, if more
MAX_CALL_CHARS = 300


class ExecuteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(description="A Python program. Its last expression is returned to you.")


class SandboxFailure(Exception):
    """protocol_error or harness_error inside an execution. Not the model's to fix: the
    loop's generic exception path stops the run with "harness_error"."""


def execute_description(lab: LabSession, timeout_s: float, max_calls: int) -> str:
    reference = api_reference(lab.tools[name] for name in ALLOWED)
    return f"""Run a Python program in a sandbox. These functions are already defined in the \
program and act on the real lab: call them directly. Never define, replace or simulate \
them; results only count if they come from these calls. run_experiment uses your budget.

{reference}

Rules:
- The value of the program's last expression is returned to you. Return a compact summary,
  not raw dumps: results longer than {MAX_VALUE_CHARS} characters are cut.
- print() output is shown too (last {MAX_OUTPUT_CHARS} characters).
- Each execute starts fresh: variables do not persist between executions.
- A tool that rejects a call raises ToolError, which your program can catch.
- If a program fails, tool calls that completed before the error still count (experiments
  use budget). They are listed in the error result: reuse those values, don't re-run them.
- Limits: {timeout_s:g} seconds, {max_calls} tool calls. Standard library only, no network,
  only /tmp is writable.
- report_result is not available inside the program: call it as a separate tool."""


class CodeModeSession:
    """Looks like a LabSession to the loop (budget, tools, api_tools, outcome)."""

    def __init__(
        self,
        lab: LabSession,
        *,
        start: Callable[[], sandbox.Process] = sandbox.docker,
        timeout_s: float = 30.0,
        max_calls: int = 200,
        on_event: OnEvent | None = None,
    ):
        self.lab = lab
        self.budget = lab.budget
        self._start, self._timeout_s, self._max_calls = start, timeout_s, max_calls
        self._log = on_event or (lambda type, data: None)
        self.tools = {
            "execute": Tool(
                "execute",
                execute_description(lab, timeout_s, max_calls),
                ExecuteInput,
                self.execute,
            ),
            "report_result": lab.tools["report_result"],
        }

    def api_tools(self) -> list[dict]:
        return [t.api_spec() for t in self.tools.values()]

    def outcome(self) -> dict:
        return self.lab.outcome()

    def execute(self, inp: ExecuteInput) -> str:
        r = run_code(
            self.lab,
            inp.code,
            allowed=ALLOWED,
            start=self._start,
            timeout_s=self._timeout_s,
            max_calls=self._max_calls,
            on_event=lambda type, data: self._log(f"sandbox_{type}", data),
            unavailable=("report_result",),
        )
        # For the chart, not the model: every execution's cost and outcome.
        self._log("execution", {"status": r.status, "calls": r.calls, "rejected": r.rejected,
                                "duration_s": round(r.duration_s, 3)})  # fmt: skip
        if r.status in ("protocol_error", "harness_error"):
            raise SandboxFailure(f"{r.status}: {r.error}")
        text = format_result(r)
        if r.status != "ok":
            raise ToolError(text)  # -> is_error: true, and the run goes on
        return text


def format_result(r: ExecResult) -> str:
    """What the model reads after an execution: plain text, compact, resent every turn.

    Your design, as agreed:
      - first line "status: <status>" (ok / error / timeout / call_limit / crashed), so
        the model knows which kind of fix is needed
      - "value:" the return value as JSON, cut to MAX_VALUE_CHARS with a note saying it
        was cut, so the model learns to return summaries. Only when status is ok.
      - "output:" the captured prints (already trimmed by the runner), only if non-empty
      - "error:" the traceback or reason, only if there is one
      - if status is ok, value is None and there is no output, add a hint that the last
        line must be an expression for its value to be returned
      - leave out calls and duration_s: they're logged for the chart, not for the model

    Check yourself with `uv run pytest tests/test_codemode_session.py`.
    """
    lines = [f"status: {r.status}"]

    if r.status == "ok":
        value = json.dumps(r.value)
        if len(value) > MAX_VALUE_CHARS:
            # Keep the START: JSON opens with its structure (keys, first items); a tail
            # of a cut JSON value is unreadable without its beginning.
            cut = len(value) - MAX_VALUE_CHARS
            value = value[:MAX_VALUE_CHARS] + f" [... cut {cut} chars; return a summary instead]"
        lines.append(f"value: {value}")

    output = r.output.rstrip()
    if output:
        lines.append(f"output:\n{output}")
    if r.error:
        lines.append(f"error:\n{r.error.rstrip()}")
    if r.status != "ok" and r.completed:
        lines.append(_completed_section(r.completed))

    if r.status == "ok" and r.value is None and not output:
        lines.append(
            "(Nothing was returned. The value of the program's last line is returned only "
            "if that line is an expression, e.g. `results` rather than `x = results`.)"
        )
    return "\n".join(lines)


def _completed_section(completed: list[dict]) -> str:
    """Calls whose side effects stand although the program failed (FAILURES.md #8)."""
    shown = completed[-MAX_COMPLETED_LINES:]
    header = "completed before the error (these still count; reuse, don't re-run):"
    if len(shown) < len(completed):
        header += f"\n[{len(completed) - len(shown)} earlier calls not shown]"
    rows = []
    for c in shown:
        args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
        row = f"{c['tool']}({args}) -> {json.dumps(c['value'])}"
        rows.append(row if len(row) <= MAX_CALL_CHARS else row[:MAX_CALL_CHARS] + " [...]")
    return header + "\n" + "\n".join(rows)
