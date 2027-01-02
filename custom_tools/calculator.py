"""The ``calculator`` tool every agent has. The math itself is in ``custom_tools.calculator_engine``.

Adapted from ``strands_tools/calculator.py`` in strands-agents-tools 0.8.9.
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved. Licensed
under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0). ``calculator_engine`` lists what
changed.

This module only describes the tool to the model, so that an agent process can
offer it without loading SymPy.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Union

from strands import tool

DEFAULT_PRECISION = 10

CalculatorMode = Literal["evaluate", "solve", "derive", "integrate", "limit", "series", "matrix"]


@tool
def calculator(
    expression: str,
    mode: CalculatorMode = "evaluate",
    precision: int = DEFAULT_PRECISION,
    force_numeric: bool = False,
    variables: Optional[Dict[str, Union[str, int, float]]] = None,
    wrt: Optional[str] = None,
    point: Optional[str] = None,
    order: Optional[int] = None,
) -> Dict[str, Any]:
    """Calculate with SymPy: arithmetic, algebra, equations, calculus and matrices, exactly or numerically.

    Write the expression in Python syntax with explicit operators and SymPy
    names: "2*x + 1", "sin(pi/6)", "factorial(5)", "Abs(x)", "Eq(x**2, 4)",
    "det(Matrix([[1, 2], [3, 4]]))". `^` also means power. Use pi, e (or E), I
    and oo (infinity). Quoted text is accepted only as Symbol('x'),
    symbols('x y'), Rational('1/3'), Integer('5') or Float('3.14'), optionally
    with true/false assumptions such as Symbol('x', positive=True).

    Modes:
    - "evaluate" (default): simplified exact result, plus "numeric" to
      `precision` significant digits when it is a number. With symbols the
      result stays symbolic unless force_numeric is true.
    - "solve": solve an equation (an expression means "= 0", or use Eq(a, b))
      or a system written as "x + y - 10, x - y - 2". Returns every solution
      as {variable: value}, exact, plus "numeric" when all values are numbers.
      With several variables in one equation, name the unknown in wrt.
    - "derive": derivative of order `order` (default 1) with respect to wrt.
    - "integrate": indefinite integral with respect to wrt (no constant
      added). For a definite integral use evaluate with
      "integrate(x**2, (x, 0, 1))".
    - "limit": limit as wrt approaches `point` (default 0; "oo" is infinity).
    - "series": series of `order` terms (default 5) around `point` (default 0).
    - "matrix": the matrix expression's exact value and shape.

    wrt may be left out when the expression has exactly one variable.

    Limits: expressions up to 2,000 characters; exact powers up to exponent
    10,000 (use a decimal base such as 2.0**n beyond that); factorial,
    binomial and gamma up to 10,000; precision up to 1,000 digits; order up to
    100; 10 seconds per calculation.

    Args:
        expression: The math to calculate, in Python syntax.
        mode: evaluate, solve, derive, integrate, limit, series or matrix.
        precision: Significant digits for numeric results (default 10).
        force_numeric: Return a decimal approximation even when an exact
            value exists (evaluate and matrix modes).
        variables: Values to substitute before calculating, for example
            {"a": 2, "b": "pi/4"}.
        wrt: The variable to differentiate, integrate, take the limit or
            expand in; for solve, the unknowns ("x" or "x, y").
        point: Where the limit is taken or the series is centred, as an
            expression such as "0", "pi/2" or "oo".
        order: Derivative order (derive) or number of series terms (series).

    Returns:
        A result whose text is JSON: "mode", "expression" and "result" (or
        "solutions"), plus "numeric", "wrt", "point", "order" or "shape" where
        they apply. On failure the status is error and "error" says why.
    """

    # Loaded here, not at the top: SymPy is large and most agents never calculate.
    # It loads before the calculation's own time limit starts.
    from custom_tools.calculator_engine import CalculationRequest, run_calculation

    request = CalculationRequest(
        expression=str(expression or ""),
        mode=str(mode or "evaluate"),
        precision=int(precision if precision is not None else DEFAULT_PRECISION),
        force_numeric=bool(force_numeric),
        variables=dict(variables or {}),
        wrt=wrt,
        point=point,
        order=order,
    )
    return run_calculation(request)


__all__ = ["DEFAULT_PRECISION", "CalculatorMode", "calculator"]
