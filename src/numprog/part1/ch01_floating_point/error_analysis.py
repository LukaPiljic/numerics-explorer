"""Chapter 1: rounding error analysis: forward and backward error, epsilon calculus.

Two questions decide whether a computed result can be trusted. How much
does the problem amplify a relative change of its input (condition)? And
how much error does the algorithm add on top (stability)? This module
answers both with first-order bookkeeping.

Forward and backward error. Horner's scheme evaluates a polynomial with
n multiplications and n additions. Every rounded operation can be pushed
back onto a coefficient, so the computed value is the exact value of a
polynomial whose coefficients are off by at most gamma_2n = 2nu / (1 - 2nu)
in relative terms: a small backward error, always. The forward error is
that backward error times the condition number sum |a_i x^i| / |p(x)|,
which is huge near a multiple root.

Epsilon calculus. Each operation of an algorithm returns its exact result
times (1 + eps_i) with |eps_i| <= u. Dropping products eps_i eps_j, the
computed result is f(x) (1 + c_0 eps_0 + c_1 eps_1 + ... + c_n eps_n),
where eps_0 is the rounding of the input. c_0 is the (signed) relative
condition number of f, the same for every algorithm; c_1, ..., c_n belong
to the algorithm. epsilon_analysis computes all of them, exactly for
rational inputs, by running the algorithm on numbers that carry their
coefficients along. A stable algorithm keeps sum |c_i| (i >= 1) of the
order of |c_0| + 1.

Contents:
    polynomials       horner, polynomial_condition, horner_error_bound,
                      polynomial_backward_error
    epsilon calculus  EpsilonAnalysis, epsilon_analysis,
                      evaluate_in_precision (the same algorithm in t-bit
                      arithmetic, to compare the prediction with)
    a geometric case  line_intersection, intersection_slope_condition

Conventions:
    Polynomial coefficients are in increasing order, a_0 + a_1 x + ... +
    a_n x^n (as numpy.polynomial). An algorithm for epsilon_analysis is a
    function algorithm(x, ops) written with + - * / ** (integer powers)
    and ops.sqrt, ops.exp, ops.log; numbers in it are exact constants.
    u = 2^-53 is the unit roundoff of double precision.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch01_floating_point.formats import FloatSystem

U_DOUBLE = 2.0**-53

# --------------------------------------------------------------------------
# Polynomials: Horner, condition, forward and backward error
# --------------------------------------------------------------------------


def _coefficients(coeffs: ArrayLike) -> NDArray[np.float64]:
    a = np.array(coeffs, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("coeffs must be a non-empty 1-D sequence a_0, ..., a_n")
    if not np.all(np.isfinite(a)):
        raise ValueError("coeffs must be finite")
    return a


def horner(coeffs: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """p(x) = a_0 + a_1 x + ... + a_n x^n by Horner's scheme.

    y = a_n, then y = y * x + a_i for i = n - 1, ..., 0: n multiplications
    and n additions instead of the about 2n multiplications of summing the
    powers. Works elementwise on an array x.

    Raises:
        ValueError: if coeffs is empty or not finite.

    Cost: 2n flops per point.
    """
    a = _coefficients(coeffs)
    x = np.asarray(x, dtype=np.float64)
    y = np.full(x.shape, a[-1])
    for coefficient in a[-2::-1]:
        y = y * x + coefficient
    return y


def _exact_values(a: NDArray[np.float64], x: NDArray[np.float64]) -> list[Fraction]:
    """p(x) with Fractions: no rounding at all (floats are exact rationals)."""
    exact_a = [Fraction(float(v)) for v in a]
    out = []
    for xi in x.ravel():
        xf, y = Fraction(float(xi)), Fraction(0)
        for coefficient in reversed(exact_a):
            y = y * xf + coefficient
        out.append(y)
    return out


def _abs_sum(a: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
    """sum |a_i| |x|^i, the size of p(x) if nothing cancelled."""
    return horner(np.abs(a), np.abs(x))


def polynomial_condition(coeffs: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Relative condition of p(x) with respect to the coefficients.

    If every a_i changes by a relative amount of at most eta, p(x) changes
    by at most eta * sum |a_i x^i|, so relative to p(x) the change is
    eta * cond with cond = sum |a_i x^i| / |p(x)|. cond = 1 when no terms
    cancel (all a_i x^i of one sign) and grows without bound near a root.
    p(x) is evaluated exactly.

    Returns:
        Array of the shape of x; inf where p(x) = 0.

    Raises:
        ValueError: if coeffs is empty or not finite.

    Cost: O(n) Fraction operations per point (exact p(x)).
    """
    a = _coefficients(coeffs)
    x = np.asarray(x, dtype=np.float64)
    exact = np.array([abs(float(v)) for v in _exact_values(a, x)]).reshape(x.shape)
    with np.errstate(divide="ignore"):
        return _abs_sum(a, x) / exact


def horner_error_bound(
    coeffs: ArrayLike, x: ArrayLike, u: float = U_DOUBLE
) -> NDArray[np.float64]:
    """A priori bound |horner(x) - p(x)| <= gamma_2n * sum |a_i| |x|^i.

    Backward analysis of Horner's scheme: step i rounds a product and a
    sum, so the computed value is sum a_i (1 + theta_i) x^i with
    |theta_i| <= gamma_2n = 2nu / (1 - 2nu). Multiply by |a_i x^i| and sum.

    Raises:
        ValueError: if coeffs is empty or not finite, or 2nu >= 1.
    """
    a = _coefficients(coeffs)
    n = a.size - 1
    if 2 * n * u >= 1:
        raise ValueError(f"2 n u = {2 * n * u} must be < 1")
    gamma = 2 * n * u / (1 - 2 * n * u)
    return gamma * _abs_sum(a, np.asarray(x, dtype=np.float64))


def polynomial_backward_error(
    coeffs: ArrayLike, x: ArrayLike, y: ArrayLike
) -> NDArray[np.float64]:
    """Smallest relative change of the coefficients that makes y exact.

    eta = |y - p(x)| / sum |a_i| |x|^i: changing every a_i by at most
    eta |a_i| (in the direction of sign(a_i x^i) (y - p(x))) moves p(x)
    exactly to y, and no smaller relative change can. The forward error
    relative to p(x) is then eta * polynomial_condition. For Horner's
    scheme eta <= gamma_2n (horner_error_bound).

    Raises:
        ValueError: if coeffs is empty or not finite, or x and y differ in
            shape.

    Cost: O(n) Fraction operations per point (exact p(x)).
    """
    a = _coefficients(coeffs)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape}, {y.shape}")
    exact = _exact_values(a, x)
    gap = np.array(
        [
            abs(float(Fraction(float(v)) - p))
            for v, p in zip(y.ravel(), exact, strict=True)
        ]
    ).reshape(x.shape)
    return gap / _abs_sum(a, x)


# --------------------------------------------------------------------------
# Epsilon calculus
# --------------------------------------------------------------------------

Value = Fraction | float


class _Recorder:
    """Numbers the operations of one run and remembers what each one did."""

    def __init__(self) -> None:
        self.steps: list[str] = []
        self.values: list[Value] = []

    def new(self, text: str, value: Value) -> tuple[int, str]:
        self.steps.append(text)
        self.values.append(value)
        k = len(self.steps)
        return k, f"v{k}"


class _Traced:
    """A computed value: exact value, and its relative error as {i: c_i}.

    The computed number is value * (1 + sum c_i eps_i) to first order.
    """

    __slots__ = ("name", "rec", "terms", "value")

    def __init__(self, value: Value, terms: dict[int, Value], name: str, rec) -> None:
        self.value = value
        self.terms = terms
        self.name = name
        self.rec = rec

    def _wrap(self, other: Any) -> "_Traced":
        if isinstance(other, _Traced):
            return other
        if isinstance(other, int | float | Fraction):
            # Fraction(0.5) is exact: a float constant is a binary fraction
            return _Traced(Fraction(other), {}, _constant_name(other), self.rec)
        raise TypeError(f"cannot combine a traced number with {type(other).__name__}")

    def _result(self, value: Value, terms: dict[int, Value], text: str) -> "_Traced":
        k, name = self.rec.new(text, value)
        terms = {i: c for i, c in terms.items() if c != 0}
        terms[k] = terms.get(k, 0) + 1  # this operation rounds: + eps_k
        return _Traced(value, terms, name, self.rec)

    def _sum(self, other: "_Traced", sign: int, text: str) -> "_Traced":
        total = self.value + sign * other.value
        if total == 0:
            raise ValueError(
                f"{text} is exactly 0: its relative error is undefined "
                "(complete cancellation)"
            )
        keys = set(self.terms) | set(other.terms)
        terms = {
            i: (
                self.value * self.terms.get(i, 0)
                + sign * other.value * other.terms.get(i, 0)
            )
            / total
            for i in keys
        }
        return self._result(total, terms, text)

    def __add__(self, other: Any) -> "_Traced":
        o = self._wrap(other)
        return self._sum(o, 1, f"{self.name} + {o.name}")

    def __radd__(self, other: Any) -> "_Traced":
        return self._wrap(other).__add__(self)

    def __sub__(self, other: Any) -> "_Traced":
        o = self._wrap(other)
        return self._sum(o, -1, f"{self.name} - {o.name}")

    def __rsub__(self, other: Any) -> "_Traced":
        return self._wrap(other).__sub__(self)

    def __mul__(self, other: Any) -> "_Traced":
        o = self._wrap(other)
        keys = set(self.terms) | set(o.terms)
        terms = {i: self.terms.get(i, 0) + o.terms.get(i, 0) for i in keys}
        return self._result(self.value * o.value, terms, f"{self.name} * {o.name}")

    def __rmul__(self, other: Any) -> "_Traced":
        return self._wrap(other).__mul__(self)

    def __truediv__(self, other: Any) -> "_Traced":
        o = self._wrap(other)
        if o.value == 0:
            raise ZeroDivisionError(f"{self.name} / {o.name}: division by 0")
        keys = set(self.terms) | set(o.terms)
        terms = {i: self.terms.get(i, 0) - o.terms.get(i, 0) for i in keys}
        return self._result(self.value / o.value, terms, f"{self.name} / {o.name}")

    def __rtruediv__(self, other: Any) -> "_Traced":
        return self._wrap(other).__truediv__(self)

    def __neg__(self) -> "_Traced":
        # changing the sign is exact: no new eps, same relative error
        return _Traced(-self.value, dict(self.terms), f"(-{self.name})", self.rec)

    def __pow__(self, n: int) -> "_Traced":
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"only positive integer powers are supported, got {n!r}")
        terms = {i: n * c for i, c in self.terms.items()}
        return self._result(self.value**n, terms, f"{self.name}^{n}")

    def apply(self, g: Callable[[float], float], kappa: Value, label: str) -> "_Traced":
        """g(self), rounded once; the relative error grows by kappa_g."""
        terms = {i: kappa * c for i, c in self.terms.items()}
        return self._result(g(float(self.value)), terms, f"{label}({self.name})")


def _constant_name(c: int | float | Fraction) -> str:
    return str(Fraction(c)) if not isinstance(c, float) else repr(c)


class _TracedOps:
    """ops.sqrt, ops.exp, ops.log for traced numbers."""

    @staticmethod
    def sqrt(v: _Traced) -> _Traced:
        if v.value <= 0:
            raise ValueError(f"sqrt needs a positive argument, got {v.value}")
        return v.apply(math.sqrt, Fraction(1, 2), "sqrt")

    @staticmethod
    def exp(v: _Traced) -> _Traced:
        return v.apply(math.exp, v.value, "exp")  # x e^x / e^x = x

    @staticmethod
    def log(v: _Traced) -> _Traced:
        if v.value <= 0 or v.value == 1:
            raise ValueError(
                f"log needs a positive argument other than 1, got {v.value}"
            )
        return v.apply(math.log, 1 / math.log(float(v.value)), "log")


@dataclass(frozen=True)
class EpsilonAnalysis:
    """First-order relative error of an algorithm: f(x) (1 + sum c_i eps_i).

    Attributes:
        value: the exact result f(x).
        input_factor: c_0, the factor of the input rounding eps_0. It is
            the signed relative condition number x f'(x) / f(x) of the
            problem, whatever the algorithm.
        factors: (c_1, ..., c_n), one per rounded operation, in order.
        steps: what operation i computed, e.g. "v2 = v1 - 1".
        values: the exact value of each step.
    """

    value: Value
    input_factor: Value
    factors: tuple[Value, ...]
    steps: tuple[str, ...]
    values: tuple[Value, ...]

    @property
    def amplification(self) -> Value:
        """sum |c_i| for i >= 1: the algorithm's error is at most this times u."""
        return sum((abs(c) for c in self.factors), Fraction(0))

    @property
    def condition(self) -> Value:
        """|c_0|, the relative condition number of the problem."""
        return abs(self.input_factor)


def epsilon_analysis(
    algorithm: Callable[[Any, Any], Any], x: int | float | Fraction
) -> EpsilonAnalysis:
    """Run algorithm(x, ops) on a traced x and collect the error factors.

    Rules, to first order (products of eps dropped), for computed values
    a(1 + r_a) and b(1 + r_b) and a new rounding error eps:

        a * b  ->  r_a + r_b + eps        a / b  ->  r_a - r_b + eps
        a +- b ->  (a r_a +- b r_b) / (a +- b) + eps
        g(a)   ->  kappa_g(a) r_a + eps,   kappa_g(a) = a g'(a) / g(a)

    The sum rule shows cancellation: if a +- b is much smaller than a and
    b, the errors r_a and r_b are amplified. The input itself is rounded
    first, x(1 + eps_0). Every operation gets its own eps, also one that
    happens to be exact (like 2 * x in binary); the analysis is a bound.

    Args:
        algorithm: function (x, ops) -> result, see the module docstring.
        x: the input, an int, float or Fraction (a float is converted
            exactly). With only + - * / ** and int, float or Fraction
            constants, every factor is an exact Fraction; ops.sqrt, exp and
            log make the values after them floats.

    Returns:
        EpsilonAnalysis.

    Raises:
        ValueError: if an intermediate sum is exactly 0 (relative error
            undefined) or a function gets an invalid argument.
        ZeroDivisionError: if the algorithm divides by 0.
        TypeError: if the algorithm does not return a traced number.

    Cost: one run of the algorithm, O(n) bookkeeping per operation.
    """
    rec = _Recorder()
    traced = _Traced(Fraction(x), {0: Fraction(1)}, "x", rec)
    result = algorithm(traced, _TracedOps())
    if not isinstance(result, _Traced):
        raise TypeError("the algorithm must return a value computed from x")
    n = len(rec.steps)
    return EpsilonAnalysis(
        value=result.value,
        input_factor=result.terms.get(0, Fraction(0)),
        factors=tuple(result.terms.get(i, Fraction(0)) for i in range(1, n + 1)),
        steps=tuple(f"v{i} = {text}" for i, text in enumerate(rec.steps, start=1)),
        values=tuple(rec.values),
    )


class _Rounded:
    """A number whose every operation is rounded to the given system."""

    __slots__ = ("system", "value")

    def __init__(self, value: Fraction, system: FloatSystem) -> None:
        self.value = value
        self.system = system

    def _r(self, v: Value) -> "_Rounded":
        return _Rounded(self.system.round(Fraction(v)), self.system)

    def _v(self, other: Any) -> Fraction:
        return other.value if isinstance(other, _Rounded) else Fraction(other)

    def __add__(self, o: Any) -> "_Rounded":
        return self._r(self.value + self._v(o))

    def __radd__(self, o: Any) -> "_Rounded":
        return self._r(self._v(o) + self.value)

    def __sub__(self, o: Any) -> "_Rounded":
        return self._r(self.value - self._v(o))

    def __rsub__(self, o: Any) -> "_Rounded":
        return self._r(self._v(o) - self.value)

    def __mul__(self, o: Any) -> "_Rounded":
        return self._r(self.value * self._v(o))

    def __rmul__(self, o: Any) -> "_Rounded":
        return self._r(self._v(o) * self.value)

    def __truediv__(self, o: Any) -> "_Rounded":
        return self._r(self.value / self._v(o))

    def __rtruediv__(self, o: Any) -> "_Rounded":
        return self._r(self._v(o) / self.value)

    def __neg__(self) -> "_Rounded":
        return _Rounded(-self.value, self.system)

    def __pow__(self, n: int) -> "_Rounded":
        return self._r(self.value**n)


class _RoundedOps:
    """ops.sqrt, ops.exp, ops.log, rounded to the system (via double)."""

    @staticmethod
    def sqrt(v: _Rounded) -> _Rounded:
        return v._r(math.sqrt(float(v.value)))

    @staticmethod
    def exp(v: _Rounded) -> _Rounded:
        return v._r(math.exp(float(v.value)))

    @staticmethod
    def log(v: _Rounded) -> _Rounded:
        return v._r(math.log(float(v.value)))


def evaluate_in_precision(
    algorithm: Callable[[Any, Any], Any], x: int | float | Fraction, t: int
) -> float:
    """Run algorithm(x, ops) with every number rounded to t significant bits.

    The input is rounded first, then the result of every operation (to
    nearest, exponent range unlimited). + - * / ** are exact before they
    are rounded; sqrt, exp and log are computed in double precision and
    then rounded, which is accurate enough for t <= 40.

    Raises:
        ValueError: if t is not in [1, 40].

    Cost: one run of the algorithm with Fraction arithmetic.
    """
    if not 1 <= t <= 40:
        raise ValueError(f"t must be in [1, 40], got {t}")
    system = FloatSystem(2, t, -10_000, 10_000)
    start = _Rounded(system.round(Fraction(x)), system)
    return float(algorithm(start, _RoundedOps()).value)


# --------------------------------------------------------------------------
# A geometric case: where two lines meet
# --------------------------------------------------------------------------


def line_intersection(a: Value, b: Value, c: Value, d: Value) -> tuple[Value, Value]:
    """Intersection of the lines y = a x + b and y = c x + d.

    a x + b = c x + d gives x = (d - b) / (a - c), y = a x + b. Exact for
    Fractions.

    Raises:
        ValueError: if a == c (parallel lines).
    """
    if a == c:
        raise ValueError("the lines are parallel (a == c): no single intersection")
    x = (d - b) / (a - c)
    return x, a * x + b


def intersection_slope_condition(a: Value, c: Value) -> Value:
    """Relative condition of the intersection's x with respect to the slope a.

    x(a) = (d - b) / (a - c), so x'(a) = -x / (a - c) and
    kappa = |a x'(a) / x| = |a / (a - c)|. Nearly parallel lines (a close
    to c) make it large: a tiny turn of one line moves the intersection
    far. Lines at a right angle (a c = -1) keep it below 1:
    kappa = a^2 / (1 + a^2). kappa is relative to x, so it is undefined
    when the lines meet at x = 0 (d == b).

    Raises:
        ValueError: if a == c.
    """
    if a == c:
        raise ValueError("the lines are parallel (a == c)")
    return abs(a / (a - c))
