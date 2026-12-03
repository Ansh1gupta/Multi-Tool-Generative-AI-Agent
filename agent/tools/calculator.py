"""Safe calculator tool.

We parse the expression with Python's `ast` module and only evaluate a
whitelist of node types / operators. This lets us support real math
without ever running arbitrary code (never `eval()` a raw string).
"""

import ast
import math
import operator

from .registry import tool

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "e": math.e,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numeric literals are allowed")
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"operator not allowed: {type(node.op).__name__}")
        return op(_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("unary operator not allowed")
        return op(_eval(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ValueError("function not allowed")
        args = [_eval(a) for a in node.args]
        return _FUNCS[node.func.id](*args)
    if isinstance(node, ast.Name):
        if node.id in ("pi", "e"):
            return _FUNCS[node.id]
        raise ValueError("bare variable not allowed")
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


@tool()
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely. Supports + - * / // % **, parentheses, and functions like sqrt(), sin(), cos(), log(), abs(). Examples: '2 + 3 * 4', 'sqrt(144)', '(10 - 4) / 2'."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval(tree)
        return f"{expression} = {result}"
    except Exception as e:  # noqa: BLE001 - surface any evaluation error to the model
        return f"Error evaluating '{expression}': {e}"
