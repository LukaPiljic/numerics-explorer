"""Tests for numprog.part1.ch01_floating_point.error_analysis."""

import math
from fractions import Fraction

import numpy as np
import pytest
from numpy.polynomial import polynomial as P

from numprog.part1.ch01_floating_point.error_analysis import (
    U_DOUBLE,
    epsilon_analysis,
    evaluate_in_precision,
    horner,
    horner_error_bound,
    intersection_slope_condition,
    line_intersection,
    polynomial_backward_error,
    polynomial_condition,
)
from numprog.part1.ch01_floating_point.floating_point import (
    relative_condition,
    round_to_bits,
)

# (x - 2)^9 expanded: coefficients of increasing powers
ROOT_POLY = P.polyfromroots([2.0] * 9)


def _naive(x, ops):
    return 1 / x - 1 / (x + 1)


def _stable(x, ops):
    return 1 / (x * (x + 1))


# --------------------------------------------------------------------------
# Horner, condition, forward and backward error
# --------------------------------------------------------------------------


def test_horner_agrees_with_numpy_polyval() -> None:
    rng = np.random.default_rng(0)
    for degree in (0, 1, 4, 9):
        a = rng.standard_normal(degree + 1)
        x = rng.uniform(-2, 2, 50)
        np.testing.assert_allclose(
            horner(a, x), P.polyval(x, a), rtol=1e-12, atol=1e-14
        )
    assert horner([3.0], 7.0) == 3.0


def test_horner_has_a_tiny_backward_error_near_a_ninefold_root() -> None:
    """Backward error <= gamma_2n everywhere; the forward error is huge."""
    x = np.linspace(1.92, 2.08, 400)  # even count: 2.0 itself (p = 0) is left out
    y = horner(ROOT_POLY, x)
    n = len(ROOT_POLY) - 1
    gamma = 2 * n * U_DOUBLE / (1 - 2 * n * U_DOUBLE)
    backward = polynomial_backward_error(ROOT_POLY, x, y)
    assert backward.max() <= gamma
    exact = (x - 2.0) ** 9  # not exact itself, but its relative error is ~1e-15
    forward = np.abs(y - exact) / np.abs(exact)
    assert np.median(forward) > 1e3 * gamma  # most digits are wrong


def _fraction_poly(x: float) -> tuple[Fraction, Fraction]:
    """(p(x), sum |a_i x^i|) of ROOT_POLY, exactly with Fractions."""
    xf = Fraction(float(x))
    terms = [Fraction(float(a)) * xf**i for i, a in enumerate(ROOT_POLY)]
    return sum(terms, Fraction(0)), sum((abs(t) for t in terms), Fraction(0))


def test_condition_and_backward_error_match_exact_sums() -> None:
    """Each factor on its own, since a wrong sum |a_i x^i| cancels in the product."""
    x = np.array([1.95, 2.03, 2.5, -1.0])
    y = horner(ROOT_POLY, x)
    exact = [_fraction_poly(v) for v in x]
    condition = [float(s / abs(p)) for p, s in exact]
    backward = [
        float(abs(Fraction(float(v)) - p) / s)
        for v, (p, s) in zip(y, exact, strict=True)
    ]
    np.testing.assert_allclose(
        polynomial_condition(ROOT_POLY, x), condition, rtol=1e-12
    )
    np.testing.assert_allclose(
        polynomial_backward_error(ROOT_POLY, x, y), backward, rtol=1e-12
    )


def test_forward_error_is_condition_times_backward_error() -> None:
    x = np.array([1.95, 2.03, 2.5, -1.0])
    y = horner(ROOT_POLY, x)
    exact = np.array([float(Fraction(float(v)) - 2) ** 9 for v in x])
    forward = np.abs(y - exact) / np.abs(exact)
    product = polynomial_backward_error(ROOT_POLY, x, y) * polynomial_condition(
        ROOT_POLY, x
    )
    np.testing.assert_allclose(product, forward, rtol=1e-6)


def test_horner_error_bound_holds() -> None:
    x = np.linspace(1.5, 2.5, 301)
    exact = np.array([float(Fraction(float(v)) - 2) ** 9 for v in x])
    assert np.all(
        np.abs(horner(ROOT_POLY, x) - exact) <= horner_error_bound(ROOT_POLY, x)
    )


def test_polynomial_condition_is_one_without_cancellation() -> None:
    a = [1.0, 2.0, 3.0, 4.0]
    np.testing.assert_allclose(polynomial_condition(a, [0.5, 1.0, 3.0]), 1.0)
    assert polynomial_condition([-1.0, 1.0], 1.0) == math.inf  # root


def test_polynomial_input_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        horner([], 1.0)
    with pytest.raises(ValueError, match="finite"):
        horner([1.0, math.nan], 1.0)
    with pytest.raises(ValueError, match="shape"):
        polynomial_backward_error([1.0, 1.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="2 n u"):
        horner_error_bound([1.0] * 5, 1.0, u=0.2)


# --------------------------------------------------------------------------
# Epsilon calculus
# --------------------------------------------------------------------------


def test_epsilon_factors_of_the_naive_difference_are_exact() -> None:
    """1/x - 1/(x + 1): factors x + 1, x, -x, 1 (worked by hand)."""
    a = epsilon_analysis(_naive, 10)
    assert a.value == Fraction(1, 110)
    assert a.factors == (11, 10, -10, 1)
    assert a.input_factor == Fraction(-21, 11)  # -(2x + 1) / (x + 1)
    assert a.amplification == 32
    assert a.steps == ("v1 = 1 / x", "v2 = x + 1", "v3 = 1 / v2", "v4 = v1 - v3")


def test_input_factor_is_the_condition_number_for_every_algorithm() -> None:
    for x in (Fraction(3), Fraction(7, 2), Fraction(40)):
        naive, stable = epsilon_analysis(_naive, x), epsilon_analysis(_stable, x)
        assert naive.value == stable.value
        assert naive.input_factor == stable.input_factor == -(2 * x + 1) / (x + 1)
        assert stable.factors == (-1, -1, 1)  # x + 1, x * v1, 1 / v2
        assert naive.amplification > 2 * x > stable.amplification


@pytest.mark.parametrize(
    ("algorithm", "f"),
    [
        (
            lambda x, ops: ops.sqrt(x + 1) - ops.sqrt(x),
            lambda v: math.sqrt(v + 1) - math.sqrt(v),
        ),
        (lambda x, ops: ops.exp(x) - 1, lambda v: math.exp(v) - 1),
        (lambda x, ops: ops.log(x) * x**2, lambda v: math.log(v) * v**2),
    ],
)
def test_input_factor_matches_the_numerical_condition(algorithm, f) -> None:
    for x in (0.3, 2.0, 7.5):
        expected = relative_condition(f, x)
        assert abs(epsilon_analysis(algorithm, x).input_factor) == pytest.approx(
            expected, rel=1e-5
        )


def test_prediction_bounds_the_measured_error_in_t_bit_arithmetic() -> None:
    t = 24
    u = 2.0**-t
    rng = np.random.default_rng(1)
    for algorithm in (_naive, _stable):
        for x in rng.uniform(1.5, 300, 60):
            x = Fraction(float(x)).limit_denominator(10**4)
            a = epsilon_analysis(algorithm, x)
            measured = abs(evaluate_in_precision(algorithm, x, t) - a.value) / a.value
            assert measured <= (a.condition + a.amplification) * u * 1.01


def test_unstable_algorithm_loses_digits_that_the_stable_one_keeps() -> None:
    t = 24
    xs = [Fraction(1000 + k, 7) * 7 + Fraction(k, 13) for k in range(40)]

    def mean_error(algorithm):
        return np.mean(
            [
                abs(evaluate_in_precision(algorithm, x, t) - (1 / (x * (x + 1))))
                / (1 / (x * (x + 1)))
                for x in xs
            ]
        )

    assert mean_error(_naive) > 30 * mean_error(_stable)


def test_epsilon_analysis_errors() -> None:
    with pytest.raises(ValueError, match="exactly 0"):
        epsilon_analysis(lambda x, ops: x - 2, 2)
    with pytest.raises(ZeroDivisionError):
        epsilon_analysis(lambda x, ops: 1 / (x * 0), 3)
    with pytest.raises(TypeError):
        epsilon_analysis(lambda x, ops: x + "1", 3)
    with pytest.raises(TypeError, match="computed from x"):
        epsilon_analysis(lambda x, ops: 5, 3)
    with pytest.raises(ValueError, match="integer powers"):
        epsilon_analysis(lambda x, ops: x**0.5, 3)
    with pytest.raises(ValueError, match="t must"):
        evaluate_in_precision(_naive, 3, 0)


def test_negation_is_exact() -> None:
    a = epsilon_analysis(lambda x, ops: -(x * x), 3)
    assert a.factors == (1,) and a.input_factor == 2 and a.value == -9


# --------------------------------------------------------------------------
# Intersection of two lines
# --------------------------------------------------------------------------


def test_line_intersection_is_exact() -> None:
    x, y = line_intersection(Fraction(2), Fraction(1), Fraction(-1, 2), Fraction(6))
    assert (x, y) == (Fraction(2), Fraction(5))
    with pytest.raises(ValueError, match="parallel"):
        line_intersection(1, 0, 1, 2)


def test_slope_condition_matches_the_numerical_condition() -> None:
    b, c, d = 1.0, 0.8, 3.0
    for a in (0.81, 0.9, 1.5, -1.25, 5.0):
        numerical = relative_condition(lambda s: line_intersection(s, b, c, d)[0], a)
        assert intersection_slope_condition(a, c) == pytest.approx(numerical, rel=1e-5)
    # nearly parallel is ill conditioned, crossing steeply is not
    assert intersection_slope_condition(0.81, 0.8) > 50
    assert intersection_slope_condition(-1.25, 0.8) < 1
    with pytest.raises(ValueError):
        intersection_slope_condition(2, 2)


# --------------------------------------------------------------------------
# Regressions from the public-release audit
# --------------------------------------------------------------------------


def test_slope_condition_of_perpendicular_lines_is_below_one() -> None:
    for a in (Fraction(1, 10), Fraction(1), Fraction(2), Fraction(-3)):
        kappa = intersection_slope_condition(a, -1 / a)
        assert kappa == a * a / (1 + a * a) < 1
    assert intersection_slope_condition(Fraction(1, 10), -10) < Fraction(1, 100)


def test_float_constants_keep_the_factors_exact() -> None:
    """0.5 is a binary fraction: as a constant it must not turn the analysis
    into float arithmetic."""
    a = epsilon_analysis(lambda x, ops: x * 0.5 + 1, Fraction(3))
    assert all(isinstance(c, Fraction | int) for c in (*a.factors, a.input_factor))
    assert isinstance(a.value, Fraction) and a.value == Fraction(5, 2)
    assert a.factors == (Fraction(3, 5), 1) and a.input_factor == Fraction(3, 5)
    assert a.steps[0] == "v1 = x * 0.5"
    b = epsilon_analysis(lambda x, ops: x - 0.1, 1)
    assert b.value == 1 - Fraction(0.1)  # the double 0.1, exactly


@pytest.mark.parametrize(
    ("op", "f"), [("sqrt", math.sqrt), ("exp", math.exp), ("log", math.log)]
)
def test_evaluate_in_precision_rounds_sqrt_exp_and_log(op, f) -> None:
    for x in (Fraction(2), Fraction(7, 3), Fraction(5, 4)):
        for t in (5, 11, 24):
            computed = evaluate_in_precision(lambda v, ops: getattr(ops, op)(v), x, t)
            # x has at most t bits here except 7/3, which is rounded first
            x_t = float(round_to_bits(float(x), t))
            assert computed == float(round_to_bits(f(x_t), t))


def test_prediction_bounds_the_measured_error_with_square_roots() -> None:
    """The notebook's pair sqrt(x + 1) - sqrt(x) and 1 / (sqrt(x + 1) + sqrt(x))."""
    t = 24
    u = 2.0**-t
    pairs = (
        lambda x, ops: ops.sqrt(x + 1) - ops.sqrt(x),
        lambda x, ops: 1 / (ops.sqrt(x + 1) + ops.sqrt(x)),
    )
    for algorithm in pairs:
        for x in (Fraction(round(v * 8), 8) for v in np.geomspace(1.5, 3e4, 25)):
            a = epsilon_analysis(algorithm, x)
            value = float(a.value)
            measured = abs(evaluate_in_precision(algorithm, x, t) - value) / value
            assert measured <= float(a.condition + a.amplification) * u * 1.01
