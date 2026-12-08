"""Turn the model's code into a program the runner can call.

Models answer with fences, prose, or bare code, and expect the last line to be "the answer"
the way a notebook shows it. Normalising gives every program the same shape:

    def _main():
        <their code>
        return <their last expression>

Known limit: `global` inside the model's own functions refers to the module, not to
variables at the top level of their code (which are now locals of _main).
"""

import ast
import re
import textwrap

ENTRY = "_main"  # runner.py calls this; test_codemode checks the two agree
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


class CodeError(Exception):
    """The code can't run as written. The message is written for the model."""


def normalize(source: str) -> str:
    fenced = _FENCE.search(source)
    text = textwrap.dedent(fenced.group(1) if fenced else source)
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise CodeError(f"SyntaxError: {e.msg} (line {e.lineno})") from None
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
