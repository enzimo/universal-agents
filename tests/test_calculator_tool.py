"""The calculator tool: its math, the checks that keep expressions from running code, its limits, and its catalog entry.

The tool runs inside agent processes, so the security tests matter most: the
expression reaches Python ``eval`` through SymPy's parser, and every escape
the original strands_tools calculator blocked must stay blocked here.
"""

from __future__ import annotations

import json
import threading

import pytest

from custom_tools import calculator_parsing
from custom_tools.calculator import calculator
from custom_tools.calculator_parsing import CalculatorInputError, parse_expression


def calc(expression: str, **arguments):
    result = calculator(expression=expression, **arguments)
    return result["status"], json.loads(result["content"][0]["text"])


def refused(expression: str, **arguments) -> str:
    status, payload = calc(expression, **arguments)
    assert status == "error", payload
    return payload["error"]


# -- math --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "arguments", "expected"),
    [
        ("2 * sin(pi/4) + log(e**2)", {}, {"result": "sqrt(2) + 2", "numeric": "3.414213562"}),
        ("sin(pi/6)", {}, {"result": "1/2", "numeric": "0.5000000000"}),
        ("2^10", {}, {"result": "1024"}),
        ("(x + 1)(x - 1)", {}, {"result": "x**2 - 1"}),
        ("N(pi, 30)", {}, {"result": "3.14159265358979323846264338328"}),
        ("sqrt(2)", {"precision": 20}, {"numeric": "1.4142135623730950488"}),
        ("x**2 + 1", {"force_numeric": True, "variables": {"x": "1/3"}}, {"result": "1.111111111"}),
        ("a*x + b", {"variables": {"a": 2, "b": "pi/4", "x": 1}}, {"result": "pi/4 + 2"}),
        ("integrate(x**2, (x, 0, 1))", {}, {"result": "1/3"}),
        ("1.0001**100000", {}, {"result": "22015.456"}),  # a decimal base is not limited
    ],
)
def test_evaluate(expression, arguments, expected):
    status, payload = calc(expression, **arguments)
    assert status == "success", payload
    for key, value in expected.items():
        assert payload[key].startswith(value) if key == "result" and "." in value else payload[key] == value


# -- code execution is refused ----------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "solve.__globals__['__builtins__']['__import__']('os').system('id')",  # attribute access
        "(1).__class__",
        "Matrix([[1]])[0]",  # subscript
        "lambda: 1",
        "[x for x in (1, 2)]",
        "__import__('os')",  # underscore names never reach the namespace
        "_bounded_power(2, 3)",
        "import os",
        "N('__import__(\"os\").system(\"id\")')",  # strings re-parsed by sympify with full builtins
        "simplify('1+1')",
        "symbols('x', cls=N)",  # cls reroutes symbols through sympify
        "Symbol('x', **{'cls': N})",
        "f(x)",  # unknown names cannot be called
        "{1: 2}",
    ],
)
def test_expressions_that_could_run_code_are_refused(expression):
    with pytest.raises(CalculatorInputError):
        parse_expression(expression)


def test_the_code_sympy_generates_is_checked_too(monkeypatch):
    """Everything SymPy's parser outputs passes the same checks before it runs."""

    checked: list[str] = []
    original = calculator_parsing.check_syntax
    monkeypatch.setattr(calculator_parsing, "check_syntax", lambda tree: (checked.append(type(tree).__name__), original(tree))[1])
    parse_expression("x + 1")
    assert checked == ["Expression", "Expression"]


# -- size and time limits -------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("9**9**9", "Exponents above"),
        ("2**factorial(20)", "Exponents above"),  # a computed exponent counts too
        ("Rational(1, 2)**(10**6)", "Exponents above"),
        ("(x + 1)**20000", "Exponents above"),
        ("factorial(10**6)", "factorial() is refused"),
        ("binomial(10**9, 5*10**8)", "binomial() is refused"),
        ("gamma(10**7)", "gamma() is refused"),
        ("N(pi, 5000)", "N() is refused"),
        ("Float(1, 5000)", "Float() is refused"),
        ("symbols('x:100000000')", "ranges"),
        ("[0]*10**8", "arithmetic on lists"),
        ("x" * 2001, "longer than 2000"),
    ],
)
def test_oversized_calculations_are_refused_before_they_run(expression, message):
    assert message in refused(expression)


def _calculator_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "calculator"]


# -- catalog and tool lists -------------------------------------------------------------
