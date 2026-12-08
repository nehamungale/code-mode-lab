"""Typed Python stubs generated from the tool schemas: the only API the program sees.

Generated, not hand-written, so code mode and direct mode always describe the same tools
with the same words and ranges. Two forms:
  bodies=True   sent to the runner; each stub forwards to _call(), which the runner injects
  bodies=False  shown to the model in the prompt; signatures and docstrings only
"""

import textwrap
from collections.abc import Iterable

from ..lab.tools import Tool

HEADER = '''class ToolError(Exception):
    """A tool refused the call (bad input, or not possible yet). The message says why."""'''

_TYPES = {"number": "float", "integer": "int", "string": "str", "boolean": "bool"}


def stub_source(tools: Iterable[Tool], *, bodies: bool = True) -> str:
    return "\n\n\n".join([HEADER, *(_stub(t, bodies) for t in tools)]) + "\n"


def _stub(tool: Tool, bodies: bool) -> str:
    props = tool.input_model.model_json_schema().get("properties", {})
    params = ", ".join(f"{name}: {_TYPES[p['type']]}" for name, p in props.items())
    doc = textwrap.wrap(tool.description, 84)
    if props:
        doc += ["", "Args:"] + [f"    {name}: {_describe(p)}" for name, p in props.items()]
    doc_block = "\n".join(f"    {line}".rstrip() for line in doc)
    if bodies:
        args = ", ".join(f"{name!r}: {name}" for name in props)
        body = f"    return _call({tool.name!r}, {{{args}}})"
    else:
        body = "    ..."
    return f'def {tool.name}({params}) -> dict:\n    """\n{doc_block}\n    """\n{body}'


def _describe(prop: dict) -> str:
    text = prop.get("description", "")
    if "minimum" in prop and "maximum" in prop:
        text += f" ({prop['minimum']:g} to {prop['maximum']:g})"
    return text
