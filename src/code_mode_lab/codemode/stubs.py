"""The tool API inside the sandbox, generated from the tool schemas.

Two renderings of the same tools:
  stub_source    Python for the runner: each function forwards to _call(), which the
                 runner injects. The model never sees this.
  api_reference  documentation for the model's prompt. Deliberately NOT written as
                 `def f(...): ...` stubs: an empty body reads as "implement me", and a model
                 did exactly that, simulating the lab instead of using it (FAILURES.md #9).

Generated, not hand-written, so both arms describe the tools with the same words.
"""

import textwrap
from collections.abc import Iterable

from ..lab.tools import Tool

HEADER = '''class ToolError(Exception):
    """A tool refused the call (bad input, or not possible yet). The message says why."""'''

_TYPES = {"number": "float", "integer": "int", "string": "str", "boolean": "bool"}


def stub_source(tools: Iterable[Tool]) -> str:
    """Python source for the runner."""
    return "\n\n\n".join([HEADER, *(_stub(t) for t in tools)]) + "\n"


def api_reference(tools: Iterable[Tool]) -> str:
    """Documentation for the model: signatures and descriptions, no bodies."""
    parts = [
        (
            "ToolError\n    The exception a tool raises when it refuses a call (bad input, or "
            "not possible yet). The message says why. Catch it with `except ToolError`."
        )
    ]
    for t in tools:
        props = _props(t)
        lines = textwrap.wrap(t.description, 84)
        if props:
            lines += ["Args:"] + [f"    {name}: {_describe(p)}" for name, p in props.items()]
        body = "\n".join(f"    {line}".rstrip() for line in lines)
        parts.append(f"{t.name}({_params(props)}) -> dict\n{body}")
    return "\n\n".join(parts)


def _stub(tool: Tool) -> str:
    props = _props(tool)
    args = ", ".join(f"{name!r}: {name}" for name in props)
    return (
        f"def {tool.name}({_params(props)}) -> dict:\n    return _call({tool.name!r}, {{{args}}})"
    )


def _props(tool: Tool) -> dict:
    return tool.input_model.model_json_schema().get("properties", {})


def _params(props: dict) -> str:
    return ", ".join(f"{name}: {_TYPES[p['type']]}" for name, p in props.items())


def _describe(prop: dict) -> str:
    text = prop.get("description", "")
    if "minimum" in prop and "maximum" in prop:
        text += f" ({prop['minimum']:g} to {prop['maximum']:g})"
    return text
