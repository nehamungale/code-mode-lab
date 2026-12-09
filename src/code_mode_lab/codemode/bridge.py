"""The host side of code mode: run one program in a sandbox, answering its tool calls.

The host is the trust boundary. Every line from the sandbox is untrusted input: it is
parsed against the protocol, checked against the allowed tools, and validated against the
tool's input model before anything runs. See runner.py for the protocol itself.
"""

import json
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..lab.tools import LabSession, ToolError
from .normalize import CodeError, normalize
from .sandbox import Process
from .stubs import stub_source

MAX_LINE_CHARS = 1_000_000

Status = Literal[
    "ok",  # the program returned a value
    "error",  # it raised (incl. ToolError it didn't catch), or didn't parse: model can fix
    "crashed",  # the sandbox died without reporting (e.g. out of memory): model can fix
    "timeout",  # killed by the watchdog: model can fix
    "call_limit",  # killed for making too many tool calls: model can fix
    "protocol_error",  # a malformed message: can't trust the sandbox, STOP the run
    "harness_error",  # one of OUR tools raised something unexpected: STOP the run
]
OnEvent = Callable[[str, dict], None]  # (event type, data), e.g. Trajectory.log-shaped


@dataclass
class ExecResult:
    status: Status
    value: Any = None
    error: str | None = None  # traceback or reason, written for the model to read
    output: str = ""  # the program's captured prints (trimmed)
    calls: int = 0  # tool calls the host answered
    duration_s: float = 0.0
    # Calls that succeeded, in order: {"tool", "args", "value"}. Their side effects
    # stand even if the program failed later, so the model must be told about them.
    completed: list[dict] = field(default_factory=list)
    rejected: str | None = None  # CodeError rule if refused before running, e.g. "redefines_tool"


# --- the messages the sandbox may send; anything else is a protocol error ---


class CallMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["call"]
    id: int
    tool: str
    args: dict[str, Any]


class DoneMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["done"]
    ok: bool
    value: Any = None
    error: str | None = None
    output: str = ""


Incoming = TypeAdapter(Annotated[CallMsg | DoneMsg, Field(discriminator="type")])
# Incoming.validate_json(line) -> CallMsg | DoneMsg, or raises pydantic.ValidationError


def send(proc: Process, msg: dict) -> None:
    """Write one protocol message. Raises OSError (BrokenPipeError) if the sandbox is gone."""
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()


def run_code(
    session: LabSession,
    source: str,
    *,
    allowed: Collection[str],
    start: Callable[[], Process],
    timeout_s: float = 30.0,
    max_calls: int = 200,
    on_event: OnEvent | None = None,
    unavailable: Collection[str] = (),
) -> ExecResult:
    """What the code-mode loop calls: normalise and check the model's code, then execute it."""
    try:
        program = normalize(source, protected=allowed, unavailable=unavailable)
    except CodeError as e:  # no sandbox needed to refuse it
        return ExecResult("error", error=str(e), rejected=e.rule)
    stubs = stub_source(session.tools[name] for name in allowed)
    return execute(
        session,
        program,
        stubs,
        allowed=set(allowed),
        start=start,
        timeout_s=timeout_s,
        max_calls=max_calls,
        on_event=on_event,
    )


def execute(
    session: LabSession,
    program: str,
    stubs: str,
    *,
    allowed: set[str],
    start: Callable[[], Process],
    timeout_s: float,
    max_calls: int,
    on_event: OnEvent | None = None,
) -> ExecResult:
    """Start a sandbox, run `program` in it, answer its tool calls, return how it ended.

    Your design, as agreed:
      Start      proc = start(); send {"type": "exec", "stubs": stubs, "code": program}.
      Watchdog   a threading.Timer(timeout_s, ...) that FIRST sets a threading.Event, THEN
                 calls proc.kill(). The kill closes the pipe, so a blocked readline()
                 returns "" by itself. Cancel the timer however execute() ends.
      Read loop  line = proc.stdout.readline(MAX_LINE_CHARS), then:
                   ""                         -> the sandbox is gone: "timeout" if the event
                                                 is set, else "crashed"
                   no "\n" at the end         -> over the size limit: kill, "protocol_error"
                   Incoming.validate_json fails -> kill, "protocol_error" (error: first
                                                 200 chars of the line, as evidence)
                   DoneMsg                    -> "ok" if msg.ok else "error", with its
                                                 value/error/output
                   CallMsg, already max_calls answered -> kill, "call_limit"
                   CallMsg otherwise          -> answer it (below), go round again
      A call     the same rule as your direct loop. on_event("tool_call", {"id", "name",
                 "input"}) first. Then:
                   tool not in `allowed` or not in session.tools, ToolError,
                   ValidationError from the tool's input model
                       -> reply {"type": "error", "id", "message": str(e)}
                   success -> reply {"type": "result", "id", "value": output}
                   any other exception -> kill, "harness_error" (error: "Type: message")
                 then on_event("tool_result", {"id", "content", "is_error"}) with content
                 json.dumps(output) or the error message, as in direct mode.
                 If send() raises OSError the sandbox died; carry on, the next readline
                 returns "" and the loop reports it.
      Always     proc.close() when finished, whatever happened (try/finally), so no
                 container is ever left running. ExecResult.calls = calls answered;
                 duration_s = wall time from start to finish.

    Note: a ValidationError means two different things here. From Incoming it's a broken
    message (protocol_error, stop); from a tool's input model it's a bad argument the
    model can fix (error reply). Keep the two try blocks apart.

    Check yourself with `uv run pytest tests/test_bridge.py`.
    """
    log = on_event or (lambda type, data: None)
    started = time.monotonic()
    calls = 0
    completed: list[dict] = []

    def result(status: Status, **fields: Any) -> ExecResult:
        elapsed = time.monotonic() - started
        return ExecResult(status, calls=calls, duration_s=elapsed, completed=completed, **fields)

    proc = start()

    # Watchdog. Set the flag BEFORE killing: the kill wakes the reader, which must then
    # be able to tell "timed out" from "crashed".
    timed_out = threading.Event()

    def on_timeout() -> None:
        timed_out.set()
        proc.kill()

    timer = threading.Timer(timeout_s, on_timeout)
    timer.daemon = True  # never keeps the host process alive on exit
    timer.start()

    try:
        try:
            send(proc, {"type": "exec", "stubs": stubs, "code": program})
        except OSError:
            pass  # died at start-up; the readline below sees EOF and reports "crashed"

        while True:
            line = proc.stdout.readline(MAX_LINE_CHARS)

            # 1. End of stream: the sandbox is gone.
            if not line:
                if timed_out.is_set():
                    return result("timeout", error=f"Stopped after {timeout_s:g}s (time limit).")
                return result("crashed", error="The sandbox exited without finishing "
                              "(e.g. it ran out of memory).")  # fmt: skip

            # 2. Is it a well-formed protocol message? If not, trust nothing further.
            if not line.endswith("\n"):
                proc.kill()
                return result("protocol_error", error=f"Line over {MAX_LINE_CHARS} chars.")
            try:
                msg = Incoming.validate_json(line)
            except ValidationError:
                proc.kill()
                return result("protocol_error", error=f"Malformed message: {line[:200]!r}")

            # 3. The program finished (successfully or with its own exception).
            if isinstance(msg, DoneMsg):
                status: Status = "ok" if msg.ok else "error"
                return result(status, value=msg.value, error=msg.error, output=msg.output)

            # 4. A tool call. Over the cap? Kill: an exception could be caught and ignored.
            if calls >= max_calls:
                proc.kill()
                return result("call_limit", error=f"Stopped after {max_calls} tool calls.")

            log("tool_call", {"id": msg.id, "name": msg.tool, "input": msg.args})
            tool = session.tools.get(msg.tool) if msg.tool in allowed else None
            try:
                if tool is None:
                    raise ToolError(f"Unknown tool {msg.tool!r}. Available: {sorted(allowed)}")
                output = tool.fn(tool.input_model.model_validate(msg.args))
                reply = {"type": "result", "id": msg.id, "value": output}
                content, is_error = json.dumps(output), False
                completed.append({"tool": msg.tool, "args": msg.args, "value": output})
            except (ToolError, ValidationError) as e:  # the model's mistake: tell its code
                reply = {"type": "error", "id": msg.id, "message": str(e)}
                content, is_error = str(e), True
            except Exception as e:  # noqa: BLE001 (any other error is our bug)
                proc.kill()
                return result("harness_error", error=f"{type(e).__name__}: {e}")

            calls += 1
            log("tool_result", {"id": msg.id, "content": content, "is_error": is_error})
            try:
                send(proc, reply)
            except OSError:
                pass  # died mid-call; the next readline sees EOF and reports it
    finally:
        timer.cancel()  # a leftover timer must never kill a later execution
        proc.close()  # always: no container is ever left running
