"""Runs inside the sandbox. Standard library only: the image contains nothing else.

Protocol: one JSON object per line.
  host   -> runner  {"type": "exec", "stubs": str, "code": str}             once, first
  runner -> host    {"type": "call", "id": int, "tool": str, "args": dict}  per tool call
  host   -> runner  {"type": "result", "id": int, "value": ...}             the reply,
                    {"type": "error", "id": int, "message": str}            or this
  runner -> host    {"type": "done", "ok": bool, "value": ..., "error": str | None,
                     "output": str}                                         once, last

The program's prints must never land on the protocol channel. Before running it, the
runner keeps private copies of stdin and stdout, then points file descriptors 0, 1 and 2
at /dev/null and a capture file. That works at the OS level, so it also catches os.write,
C extensions and subprocesses. It stops accidents, not attacks: the program runs in this
process and could find the copies. The host treats every line as untrusted.
"""

import json
import linecache
import os
import sys
import tempfile
import traceback

ENTRY = "_main"  # must match normalize.ENTRY
PROGRAM, STUBS = "<program>", "<tools>"
MAX_OUTPUT_CHARS = 4000


def main() -> None:
    proto_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
    proto_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    # In /tmp, the only writable place in the container. Lives as long as the process.
    capture = tempfile.TemporaryFile()  # noqa: SIM115
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)  # input() gets EOF, not protocol messages
    os.dup2(capture.fileno(), 1)
    os.dup2(capture.fileno(), 2)

    def send(msg: dict) -> None:
        proto_out.write(json.dumps(msg) + "\n")
        proto_out.flush()

    def receive() -> dict:
        line = proto_in.readline()
        if not line:
            raise SystemExit("host closed the channel")
        return json.loads(line)

    request = receive()
    namespace: dict = {"__name__": "__program__"}
    calls = 0

    def _call(tool: str, args: dict):
        nonlocal calls
        calls += 1
        send({"type": "call", "id": calls, "tool": tool, "args": args})
        reply = receive()
        if reply.get("type") == "error":
            raise namespace["ToolError"](reply["message"])
        return reply["value"]

    namespace["_call"] = _call
    try:
        _run(request["stubs"], STUBS, namespace)
        _run(request["code"], PROGRAM, namespace)
        value = namespace[ENTRY]()
        try:
            json.dumps(value)
        except (TypeError, ValueError) as e:
            raise TypeError(f"The return value must be JSON-serialisable: {e}") from None
        done = {"ok": True, "value": value, "error": None}
    except BaseException as e:  # noqa: BLE001 (incl. SystemExit: always report back)
        done = {"ok": False, "value": None, "error": _format(e)}

    sys.stdout.flush()
    sys.stderr.flush()
    capture.seek(0)
    output = capture.read().decode("utf-8", errors="replace")
    send({"type": "done", **done, "output": _tail(output)})


def _run(source: str, filename: str, namespace: dict) -> None:
    # Register the source so tracebacks can show the failing line, not just its number.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 (the point of the sandbox)


def _format(e: BaseException) -> str:
    """The traceback, minus the runner's own frames: the model only needs its code's lines."""
    te = traceback.TracebackException.from_exception(e)
    te.stack = traceback.StackSummary.from_list(
        [f for f in te.stack if f.filename in (PROGRAM, STUBS)]
    )
    return "".join(te.format())


def _tail(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    cut = len(text) - MAX_OUTPUT_CHARS
    return f"[... {cut} earlier characters cut]\n" + text[-MAX_OUTPUT_CHARS:]


if __name__ == "__main__":
    main()
