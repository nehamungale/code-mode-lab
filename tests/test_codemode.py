"""normalize, stubs and the runner's side of the protocol (as a local process, no Docker)."""

import json

import pytest

from code_mode_lab.codemode import normalize as norm
from code_mode_lab.codemode import runner, sandbox
from code_mode_lab.codemode.stubs import api_reference, stub_source
from code_mode_lab.lab.tools import LabSession

# --- normalize ---


def run_normalized(source):
    ns = {}
    exec(norm.normalize(source), ns)  # noqa: S102 (trusted test input)
    return ns[norm.ENTRY]()


@pytest.mark.parametrize(
    "source, expected",
    [
        ("x = 2\nx * 3", 6),
        ("```python\nx = 2\nx * 3\n```", 6),
        ("Here you go:\n```\n[1, 2]\n```\nThat's it.", [1, 2]),
        ("    a = 1\n    a + 1", 2),  # indented as a block
        ("x = 1", None),  # no final expression
        ("return 5", 5),  # top-level return works once wrapped
        ("", None),
        ("def f(n):\n    return n + 1\nf(1)", 2),
    ],
)
def test_normalize(source, expected):
    assert run_normalized(source) == expected


def test_syntax_errors_are_model_readable():
    with pytest.raises(norm.CodeError, match=r"SyntaxError: .*line 2"):
        norm.normalize("x = 1\ndef (")


def test_runner_and_normalize_agree_on_the_entry_point():
    assert runner.ENTRY == norm.ENTRY


# --- stubs ---


def test_api_reference_is_documentation_not_stubs_to_implement():
    """FAILURES.md #9: `def f(...): ...` read as 'implement me', and the model faked the lab."""
    s = LabSession(seed=0, budget=3)
    ref = api_reference(s.tools.values())
    assert "run_experiment(polymer_pct: float, surfactant_pct: float, " in ref
    assert "fit_gp() -> dict" in ref and "(5 to 40)" in ref and "ToolError" in ref
    assert "Returns: dissolution_pct" in ref
    assert "def " not in ref and "..." not in ref and "_call" not in ref


def test_stub_bodies_forward_to_call():
    s = LabSession(seed=0, budget=3)
    ns, seen = {}, []
    ns["_call"] = lambda tool, args: seen.append((tool, args)) or {"ok": 1}
    exec(stub_source([s.tools["run_experiment"]]), ns)  # noqa: S102 (our own stubs)
    assert ns["run_experiment"](20, 2, 12) == {"ok": 1}
    assert seen == [
        ("run_experiment", {"polymer_pct": 20, "surfactant_pct": 2, "compression_kn": 12})
    ]


# --- runner, spoken to directly ---

STUBS = stub_source([LabSession(seed=0, budget=3).tools["fit_gp"]])


class Raw:
    """Drive a local runner by hand: send exec, then read and answer messages."""

    def __init__(self, source):
        self.p = sandbox.local()
        self.send({"type": "exec", "stubs": STUBS, "code": norm.normalize(source)})

    def send(self, msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def read(self):
        return json.loads(self.p.stdout.readline())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.p.close()


def test_done_carries_value_and_captured_output():
    with Raw("print('hello')\nimport os\nos.write(1, b'raw\\n')\n41 + 1") as r:
        done = r.read()
    assert done["type"] == "done" and done["ok"] and done["value"] == 42
    assert done["output"] == "hello\nraw\n"


def test_tool_call_round_trip_and_error_reply():
    code = "a = fit_gp()\ntry:\n    fit_gp()\nexcept ToolError as e:\n    b = str(e)\n[a, b]"
    with Raw(code) as r:
        call = r.read()
        assert call == {"type": "call", "id": 1, "tool": "fit_gp", "args": {}}
        r.send({"type": "result", "id": 1, "value": {"fitted": True}})
        assert r.read()["id"] == 2
        r.send({"type": "error", "id": 2, "message": "needs 3 experiments"})
        done = r.read()
    assert done["value"] == [{"fitted": True}, "needs 3 experiments"]


def test_traceback_shows_program_lines_not_runner_internals():
    with Raw("x = 1\n1 / 0") as r:
        done = r.read()
    assert not done["ok"]
    assert "ZeroDivisionError" in done["error"] and "1 / 0" in done["error"]
    assert "runner.py" not in done["error"]


def test_program_cannot_read_protocol_messages_from_stdin():
    with Raw("try:\n    input()\n    r = 'read'\nexcept EOFError:\n    r = 'eof'\nr") as r:
        assert r.read()["value"] == "eof"


def test_unserialisable_return_value_is_an_error_not_a_crash():
    with Raw("{1, 2}") as r:
        done = r.read()
    assert not done["ok"] and "JSON-serialisable" in done["error"]


def test_exit_from_program_still_reports_back():
    with Raw("import sys\nsys.exit(3)") as r:
        done = r.read()
    assert not done["ok"] and "SystemExit" in done["error"]


def test_long_output_keeps_the_tail():
    with Raw("for i in range(5000):\n    print(i)") as r:
        out = r.read()["output"]
    assert out.startswith("[...") and out.endswith("4999\n")
    assert len(out) < runner.MAX_OUTPUT_CHARS + 100


# --- the tool-name guard (FAILURES.md #9) ---

TOOLS = ("run_experiment", "fit_gp")


@pytest.mark.parametrize(
    "source",
    [
        "def run_experiment(a, b, c):\n    return {}",
        "run_experiment = lambda *a: {}",
        "def mock(*a):\n    return {}\nrun_experiment = mock",
        "from random import random as fit_gp",
        "def helper(run_experiment):\n    return run_experiment(1, 2, 3)",
        "for fit_gp in range(3):\n    pass",
        "class run_experiment:\n    pass",
    ],
    ids=["def", "lambda", "reassign", "import_as", "parameter", "loop_var", "class"],
)
def test_redefining_a_tool_is_refused(source):
    with pytest.raises(norm.CodeError, match="real lab tool") as e:
        norm.normalize(source, protected=TOOLS)
    assert e.value.rule == "redefines_tool"


def test_calling_and_wrapping_tools_is_fine():
    ok = "def run_exp(p):\n    return run_experiment(p, 2, 12)\nr = [run_exp(p) for p in (10, 20)]\nr"
    norm.normalize(ok, protected=TOOLS)  # no error


def test_unavailable_tool_is_refused_with_a_pointer():
    with pytest.raises(norm.CodeError, match="separate tool") as e:
        norm.normalize(
            "report_result(20, 2, 12, 50)", protected=TOOLS, unavailable=["report_result"]
        )
    assert e.value.rule == "unavailable_tool"
