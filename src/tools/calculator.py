import ast
import operator as op


ALLOWED_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
    ast.Mod: op.mod,
}


class CalculatorError(ValueError):
    pass


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise CalculatorError("Only numeric constants are allowed.")

    if isinstance(node, ast.BinOp):
        operator_type = type(node.op)
        if operator_type not in ALLOWED_OPERATORS:
            raise CalculatorError(f"Operator {operator_type.__name__} is not allowed.")

        left = _eval_node(node.left)
        right = _eval_node(node.right)

        if isinstance(node.op, ast.Div) and right == 0:
            raise CalculatorError("Division by zero.")

        return float(ALLOWED_OPERATORS[operator_type](left, right))

    if isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)
        if operator_type not in ALLOWED_OPERATORS:
            raise CalculatorError(f"Unary operator {operator_type.__name__} is not allowed.")

        operand = _eval_node(node.operand)
        return float(ALLOWED_OPERATORS[operator_type](operand))

    raise CalculatorError(f"Unsupported expression: {type(node).__name__}")


def calculator(expr: str) -> dict:
    """
    Safely evaluate a simple arithmetic expression.

    Examples:
        calculator("120000000 * 0.07")
        calculator("(35000000 - 8400000) / 35000000")
    """
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_node(tree.body)

        return {
            "tool": "calculator",
            "expr": expr,
            "result": result,
            "error": None,
        }

    except Exception as exc:
        return {
            "tool": "calculator",
            "expr": expr,
            "result": None,
            "error": str(exc),
        }