"""
计算工具。
"""
from __future__ import annotations

import ast
import operator

from langchain.agents import Tool


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Num):
        return node.n
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](
            _safe_eval(node.left),
            _safe_eval(node.right),
        )
    raise ValueError("仅支持基础四则运算和幂运算。")


def calculate(expression: str) -> str:
    """安全计算数学表达式。"""
    try:
        parsed = ast.parse(expression, mode="eval")
        value = _safe_eval(parsed.body)
    except Exception as exc:
        return f"计算错误：{exc}"
    return f"计算结果：{value}"


def build_calculator_tool() -> Tool:
    """导出计算工具。"""
    return Tool(
        name="Calculator",
        func=calculate,
        description="用于计算数学表达式，例如 25 * 4 + 10。",
    )
