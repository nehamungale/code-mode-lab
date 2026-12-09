"""Turn the model's code into a program the runner can call.

Models answer with fences, prose, or bare code, and expect the last line to be "the answer"
the way a notebook shows it. Normalising gives every program the same shape:

    def _main():
        <their code>
        return <their last expression>

It also refuses two things before anything runs (FAILURES.md #9):
  - defining, assigning, importing over or shadowing a tool name: the tools are the real
    lab, and a program that replaces them is simulating results instead of measuring
  - using a tool that exists but isn't available in the sandbox (report_result)
Both come back to the model as a CodeError naming the rule, and are logged.

Known limit: `global` inside the model's own functions refers to the module, not to
variables at the top level of their code (which are now locals of _main).
"""

import ast
import re
import textwrap
from collections.abc import Collection

ENTRY = "_main"  # runner.py calls this; test_codemode checks the two agree
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


class CodeError(Exception):
    """The code can't run as written. The message is written for the model."""

    def __init__(self, message: str, rule: str):
        super().__init__(message)
        self.rule = rule  # "syntax" | "redefines_tool" | "unavailable_tool", for the log


def normalize(
    source: str, *, protected: Collection[str] = (), unavailable: Collection[str] = ()
) -> str:
    fenced = _FENCE.search(source)
    text = textwrap.dedent(fenced.group(1) if fenced else source)
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise CodeError(f"SyntaxError: {e.msg} (line {e.lineno})", "syntax") from None
    _check_tool_names(tree, set(protected), set(unavailable))
    body = tree.body or [ast.Pass()]
    if isinstance(body[-1], ast.Expr):
        body[-1] = ast.Return(value=body[-1].value)
    fn = ast.FunctionDef(
        name=ENTRY,
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=body,
        decorator_list=[],
        returns=None,
        type_params=[],
    )
    module = ast.Module(body=[fn], type_ignores=[])
    return ast.unparse(ast.fix_missing_locations(module))


def _check_tool_names(tree: ast.Module, protected: set[str], unavailable: set[str]) -> None:
    for node in ast.walk(tree):
        bound: list[str] = []
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.append(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bound.append(node.id)
        elif isinstance(node, ast.arg):
            bound.append(node.arg)
        elif isinstance(node, ast.alias):
            bound.append(node.asname or node.name.split(".")[0])
        for name in bound:
            if name in protected:
                raise CodeError(
                    f"Line {getattr(node, 'lineno', '?')}: `{name}` is the real lab tool and is "
                    "already defined. Call it; don't define, replace or simulate it.",
                    "redefines_tool",
                )
        if isinstance(node, ast.Name) and node.id in unavailable:
            raise CodeError(
                f"Line {node.lineno}: `{node.id}` isn't available inside programs. Call it "
                "as a separate tool, after you have read this program's results.",
                "unavailable_tool",
            )
