"""Tests for the further chapter-3 practice generators (exercises/practice_ch03)."""

import hashlib
import itertools
import re
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.integrate import simpson as scipy_simpson

from numprog import exercises as ex
from numprog.exercises import foundations as fd
from numprog.exercises import practice_ch03 as p3

GENS = list(p3.GENERATORS[3].items())
SEEDS = range(300)


def _field(e, name):
    return next(f for f in e.fields if f.name == name)


def _value(e, name) -> float:
    return float(_field(e, name).answer)


def _poly(c):
    return np.polynomial.Polynomial([float(v) for v in c])


def _exact(c, a, b) -> float:
    P = _poly(c).integ()
    return float(P(float(b)) - P(float(a)))


def test_registered_in_the_merged_registry() -> None:
    for name, gen in GENS:
        assert ex.GENERATORS[3][name] is gen
        assert ex.make(name, seed=4).seed == 4
    # the chapter-3 generators of foundations come first
    assert ex.names(3)[:3] == list(fd.GENERATORS[3])


@pytest.mark.parametrize(("name", "gen"), GENS, ids=[n for n, _ in GENS])
def test_answers_are_small_exact_fractions(name, gen) -> None:
    for seed in SEEDS:
        e = gen(seed)
        for f in e.fields:
            if f.kind == "choice":
                assert f.answer in f.options
                continue
            values = [f.answer] if f.kind == "number" else list(f.answer)
            for v in values:
                assert isinstance(v, Fraction), (name, seed, f.name)
                assert v.denominator <= 1000, (name, seed, f.name, v)
                assert abs(v) < 1e4, (name, seed, f.name, v)
        assert all(e.check({f.name: f.display for f in e.fields}).values())


@pytest.mark.parametrize(("name", "gen"), GENS, ids=[n for n, _ in GENS])
def test_choices_take_every_option_and_questions_vary(name, gen) -> None:
    seen: dict[str, set] = {}
    for seed in SEEDS:
        for f in gen(seed).fields:
            if f.kind == "choice":
                seen.setdefault(f.name, set()).add(f.answer)
    for field_name, answers in seen.items():
        assert answers == {"trapezoid", "Simpson", "Gauss"}, (name, field_name)
    assert len({gen(seed).question for seed in range(40)}) >= 15


@pytest.mark.parametrize(("name", "gen"), GENS, ids=[n for n, _ in GENS])
def test_every_generator_knows_typical_mistakes(name, gen) -> None:
    hinted = sum(1 for seed in range(30) for f in gen(seed).fields if f.mistakes)
    assert hinted > 0
    for seed in range(60):
        e = gen(seed)
        for f in e.fields:
            for value, hint in f.mistakes:
                typed = f._typed(value)
                assert ex.check_field(f, typed) is False
                assert f.diagnose(typed) == hint


_MATH = re.compile(r"\$([^$]+)\$")
_FORBIDDEN = ("aligned", "cases", "array", "bmatrix", "\\left", "\\right", "\\text")


@pytest.mark.parametrize(("name", "gen"), GENS, ids=[n for n, _ in GENS])
def test_math_renders_with_matplotlib_mathtext(name, gen) -> None:
    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("path")
    for seed in range(80):
        e = gen(seed)
        for bad in ("x^{0}", "x^{1}", " 1x", "-1x"):
            assert bad not in e.question, (name, seed, e.question)
        texts = [e.question, *e.steps, *(f.label for f in e.fields)]
        for text in texts:
            assert text.count("$") % 2 == 0, (name, seed, text)
            assert "+ -" not in text and "- -" not in text, (name, seed, text)
            for chunk in _MATH.findall(text):
                assert not any(bad in chunk for bad in _FORBIDDEN), chunk
                parser.parse(f"${chunk}$")


def test_no_stored_instance_is_drawn() -> None:
    assert fd._PUBLISHED
    for seed in range(400):
        for gen in (
            p3.simple_rules_on_a_cubic,
            p3.composite_remainder,
            p3.gauss_from_moments,
            p3.romberg_tableau,
            p3.archimedes_levels,
        ):
            d = gen(seed).data
            if "c" in d:
                a, b = -d["c"], d["c"]
            else:
                a, b = d["a"], d["b"]
            assert not p3._published_poly(d["p"], a, b), (gen.__name__, seed)
        e = p3.undetermined_coefficients(seed)
        assert not p3._published("nodes", [e.data["H"], *e.data["nodes"]])
        for gen in (fd.trapezoid_simpson, fd.gauss_two_point):
            d = gen(seed).data
            coeffs = [int(v) for v in d["c"]]
            assert not p3._published_poly(coeffs, d["a"], d["b"]), (gen, seed)
            assert sum(1 for v in coeffs if v) >= 2 or gen is fd.gauss_two_point


def test_the_guard_recognises_a_stored_digest(monkeypatch) -> None:
    # invented instances: nothing from the stored table appears here
    poly, nodes = "poly:3,7,-5,6,-2,5", "nodes:3,3/7,2"
    table = {hashlib.sha256(k.encode()).hexdigest()[:16] for k in (poly, nodes)}
    monkeypatch.setattr(fd, "_PUBLISHED", frozenset(table))
    assert p3._published_poly([7, -5, 6], -2, 5)
    assert not p3._published_poly([7, -5, 6], -2, 4)
    assert p3._published("nodes", [3, Fraction(3, 7), 2])
    assert not p3._published("nodes", [3, 2])


# --------------------------------------------------------------------------
# agreement with independent references
# --------------------------------------------------------------------------


def test_undetermined_coefficients_match_numpy_moment_solve() -> None:
    for seed in range(150):
        e = p3.undetermined_coefficients(seed)
        H, nodes = float(e.data["H"]), np.array(e.data["nodes"], dtype=float)
        m = len(nodes)
        V = np.vander(nodes, m, increasing=True).T
        moments = H ** np.arange(1, m + 1) / np.arange(1, m + 1)
        w = np.linalg.solve(V, moments)
        got = np.array([float(v) for v in _field(e, "g").answer])
        assert got == pytest.approx(w, abs=1e-12)
        assert tuple(_field(e, "g").answer) == e.data["exact"]
        # degree: exact for all powers up to it, not for the next one
        d = int(_field(e, "degree").answer)
        for k in range(d + 2):
            ok = np.dot(w, nodes**k) == pytest.approx(H ** (k + 1) / (k + 1))
            assert ok == (k <= d), (seed, k, d)


def test_gauss_from_moments_matches_leggauss_and_quad() -> None:
    for seed in range(100):
        e = p3.gauss_from_moments(seed)
        c, p = e.data["c"], e.data["p"]
        t, w = np.polynomial.legendre.leggauss(2)
        assert _value(e, "w") == pytest.approx(c * w[0])
        assert _value(e, "t2") == pytest.approx((c * t[1]) ** 2)
        exact = quad(_poly(p), -c, c)[0]
        assert _value(e, "I") == pytest.approx(exact, abs=1e-12)
        assert _value(e, "Q") == pytest.approx(exact, abs=1e-12)
        assert _value(e, "T") == pytest.approx(c * (_poly(p)(-c) + _poly(p)(c)))


def test_rule_error_constant_against_exact_moments() -> None:
    degrees = set()
    for seed in range(200):
        e = p3.rule_error_constant(seed)
        H, nodes, w, lead = (e.data[k] for k in ("H", "nodes", "weights", "lead"))
        assert len(set(nodes)) == len(nodes) and 0 not in w
        assert all(0 <= x <= H for x in nodes)

        def error(c, a=Fraction(0), length=H, H=H, nodes=nodes, w=w):
            """Exact integral minus the rule moved to [a, a + length]."""
            exact = sum(
                ck * ((a + length) ** (k + 1) - a ** (k + 1)) / (k + 1)
                for k, ck in enumerate(c)
            )
            q = length / H
            points = [a + q * x for x in nodes]
            values = [sum(ck * x**k for k, ck in enumerate(c)) for x in points]
            return exact - q * sum(wi * v for wi, v in zip(w, values, strict=True))

        d = int(_field(e, "degree").answer)
        degrees.add(d)
        for k in range(d + 1):
            assert error([0] * k + [1]) == 0, (seed, k)
        const = error([0] * (d + 1) + [1])
        assert const != 0 and _field(e, "const").answer == const
        # any lower-order part gives the same errors
        rng = np.random.default_rng(seed)
        for _ in range(3):
            c = [Fraction(int(v)) for v in rng.integers(-9, 10, size=d + 1)] + [lead]
            assert error(c) == _field(e, "err").answer
            half = H / 2
            both = error(c, Fraction(0), half) + error(c, half, half)
            assert both == _field(e, "halves").answer
        # neither the trapezoid nor Simpson's rule is handed over
        assert not (len(nodes) == 2 and nodes == (0, H))
        assert not (nodes == (0, H / 2, H) and d == 3)
    assert degrees == {1, 2, 3}


def test_simple_rules_on_a_cubic_agree_with_closed_forms() -> None:
    for seed in range(100):
        e = p3.simple_rules_on_a_cubic(seed)
        p, a, b = e.data["p"], e.data["a"], e.data["b"]
        P, H, m = _poly(p), b - a, (a + b) / 2
        exact = _exact(p, a, b)
        assert _value(e, "I") == pytest.approx(exact, abs=1e-12)
        assert _value(e, "S") == pytest.approx(exact, abs=1e-12)
        assert _value(e, "M") == pytest.approx(H * P(m))
        assert _value(e, "T") == pytest.approx(H / 2 * (P(a) + P(b)))
        x = np.linspace(a, b, 3)
        assert _value(e, "T2") == pytest.approx(np.trapezoid(P(x), x))


def test_composite_remainder_agrees_with_numpy_and_the_error_formula() -> None:
    variants = set()
    for seed in range(150):
        e = p3.composite_remainder(seed)
        p, a, b, n = (e.data[k] for k in ("p", "a", "b", "n"))
        a, b = float(a), float(b)
        variants.add(e.data["variant"])
        x = np.linspace(a, b, n + 1)
        y = _poly(p)(x)
        exact = _exact(p, a, b)
        Q = scipy_simpson(y, x=x) if e.data["variant"] == 2 else np.trapezoid(y, x)
        assert _value(e, "Q") == pytest.approx(Q, abs=1e-10)
        assert _value(e, "I") == pytest.approx(exact, abs=1e-10)
        if e.data["variant"] == 1:
            # the bound holds, and max |f''| sits at an end point
            xx = np.linspace(a, b, 2001)
            m2 = np.abs(_poly(p).deriv(2)(xx)).max()
            h = (b - a) / n
            assert _value(e, "B") == pytest.approx((b - a) * h**2 * m2 / 12)
            assert abs(exact - Q) <= _value(e, "B") + 1e-12
        else:
            assert _value(e, "E") == pytest.approx(exact - Q, abs=1e-10)
    assert variants == {0, 1, 2}


def test_romberg_tableau_matches_numpy_trapezoid_and_richardson() -> None:
    for seed in range(100):
        e = p3.romberg_tableau(seed)
        p, a, b = e.data["p"], e.data["a"], e.data["b"]
        T = []
        for n in (1, 2, 4):
            x = np.linspace(a, b, n + 1)
            T.append(np.trapezoid(_poly(p)(x), x))
        for k in range(3):
            assert _value(e, f"T{k}") == pytest.approx(T[k])
        R11 = T[1] + (T[1] - T[0]) / 3
        R21 = T[2] + (T[2] - T[1]) / 3
        R22 = R21 + (R21 - R11) / 15
        assert _value(e, "R11") == pytest.approx(R11)
        assert _value(e, "R21") == pytest.approx(R21)
        assert _value(e, "R22") == pytest.approx(R22)
        if len(p) <= 6:  # Boole's rule is exact up to degree 5
            assert R22 == pytest.approx(_exact(p, a, b))


def test_archimedes_levels_sum_to_the_trapezoid_sum() -> None:
    for seed in range(100):
        e = p3.archimedes_levels(seed)
        p, a, b = e.data["p"], e.data["a"], e.data["b"]
        x = np.linspace(a, b, 5)
        total = np.trapezoid(_poly(p)(x), x)
        assert _value(e, "total") == pytest.approx(total)
        parts = sum(_value(e, k) for k in ("A0", "A1", "A2"))
        assert parts == pytest.approx(total)
        if len(p) == 3:  # a parabola: every level adds a quarter of the last
            assert _value(e, "A2") == pytest.approx(_value(e, "A1") / 4)


def _tilings(steps, start=0):
    """Every way to split the intervals into equal pairs and single ones."""
    if start == len(steps):
        yield []
        return
    for rest in _tilings(steps, start + 1):
        yield [(start, 1), *rest]
    if start + 1 < len(steps) and steps[start] == steps[start + 1]:
        for rest in _tilings(steps, start + 2):
            yield [(start, 2), *rest]


def test_tabulated_data_pairing_is_unique_and_matches_scipy() -> None:
    sizes, leftovers = set(), set()
    for seed in range(200):
        e = p3.tabulated_data(seed)
        t, y = e.data["x"], e.data["y"]
        steps = [b - a for a, b in zip(t, t[1:], strict=False)]
        assert min(steps) > 0 and 2 <= len(set(steps)) <= 3
        sizes.add(len(t))
        # as many intervals as possible in pairs: only one way to do it
        tilings = list(_tilings(steps))
        paired = [sum(2 for _, k in tiling if k == 2) for tiling in tilings]
        assert paired.count(max(paired)) == 1, (seed, steps)
        best = tilings[paired.index(max(paired))]
        leftovers.add(len(steps) - max(paired))
        tf = np.array([float(v) for v in t])

        def rule(values, tf=tf, best=best):
            total = 0.0
            for i, k in best:
                f = scipy_simpson if k == 2 else np.trapezoid
                total += f(values[i : i + k + 1], x=tf[i : i + k + 1])
            return total

        g = np.array([float(v) for v in _field(e, "g").answer])
        assert g == pytest.approx([rule(row) for row in np.eye(len(t))], abs=1e-12)
        yf = np.array([float(v) for v in y])
        assert _value(e, "energy") == pytest.approx(rule(yf), abs=1e-10)
        # worst case over all signs of the reading errors
        delta = float(e.data["delta"])
        signs = np.array(list(itertools.product((-1, 1), repeat=len(t))))
        worst = np.abs((signs * delta) @ g).max()
        assert _value(e, "change") == pytest.approx(worst)
    assert sizes == {6, 7} and leftovers == {0, 1, 2}


def test_removable_singularity_limit_and_simpson_value() -> None:
    for seed in range(100):
        e = p3.removable_singularity(seed)
        p, r, a, b = (e.data[k] for k in ("p", "r", "a", "b"))
        P = _poly(p)

        def f(x, P=P, r=r):
            return (P(x) - P(r)) / (x - r)

        assert _value(e, "lim") == pytest.approx(P.deriv()(r))
        side = 1e-6 if a == r else -1e-6
        assert _value(e, "lim") == pytest.approx(f(r + side), abs=1e-4)
        assert _value(e, "S") == pytest.approx(quad(f, a, b)[0], abs=1e-9)


def _gauss_error(p, n: int) -> float:
    """|Gauss-Legendre with n nodes on [0, 2] minus the integral| (NumPy)."""
    t, w = np.polynomial.legendre.leggauss(n)
    return abs(np.dot(w, _poly(p)(t + 1)) - _exact(p, 0, 2))


def test_which_rule_tables_match_recomputed_errors() -> None:
    orders = set()
    # 1002, 1457, 1475: the first trapezoid ratio alone is off (before the fix)
    for seed in (*range(150), 1002, 1457, 1475):
        e = p3.which_rule(seed)
        p, order = e.data["p"], e.data["order"]
        orders.add(order)
        assert tuple(_field(e, k).answer for k in "ABC") == order
        exact = _exact(p, 0, 2)
        errors = {"trapezoid": [], "Simpson": [], "Gauss": []}
        for n in (2, 4, 8):
            x = np.linspace(0, 2, n + 1)
            y = _poly(p)(x)
            errors["trapezoid"].append(abs(np.trapezoid(y, x) - exact))
            errors["Simpson"].append(abs(scipy_simpson(y, x=x) - exact))
            errors["Gauss"].append(_gauss_error(p, n))
        # every printed entry, with the two digits of the .1e format
        text = e.question.split("errors are ")[1].split(". Assign")[0]
        printed = dict(re.findall(r"([ABC]): ([^;]+)", text))
        for label, rule in zip("ABC", order, strict=True):
            entries = [v.strip() for v in printed[label].split(",")]
            assert len(entries) == 3, (seed, text)
            for shown, err in zip(entries, errors[rule], strict=True):
                if shown == "0":
                    assert err < 1e-10, (seed, rule, err)
                else:
                    assert float(shown) == pytest.approx(err, rel=0.06), (seed, rule)
        # both doublings show the ratios the solution names: about 4 and 16
        t, s = errors["trapezoid"], errors["Simpson"]
        assert all(2.5 < t[i] / t[i + 1] < 6 for i in (0, 1)), (seed, t)
        assert all(10 < s[i] / s[i + 1] < 25 for i in (0, 1)), (seed, s)
        # the smallest exact n: no fewer Gauss nodes integrate f exactly
        n = int(_value(e, "n"))
        assert _gauss_error(p, n) < 1e-10
        assert all(_gauss_error(p, k) > 1e-6 for k in range(1, n)), seed
        assert 2 * n - 1 >= len(p) - 1 > 2 * n - 3
    assert len(orders) == 6


def test_foundations_polynomials_print_cleanly_and_simpson_is_not_always_exact() -> (
    None
):
    inexact, quartic, n4 = 0, 0, 0
    for seed in range(80):
        for gen in (fd.trapezoid_simpson, fd.romberg_step, fd.gauss_two_point):
            q = gen(seed).question
            for bad in ("+ -", "x^0", "x^1 ", " 1 x", "  "):
                assert bad not in q, (gen.__name__, seed, q)
        e = fd.trapezoid_simpson(seed)
        c, a, b, n = e.data["c"], e.data["a"], e.data["b"], e.data["n"]
        exact = _exact(c, a, b)
        assert _value(e, "I") == pytest.approx(exact)
        x = np.linspace(a, b, n + 1)
        assert _value(e, "S") == pytest.approx(scipy_simpson(_poly(c)(x), x=x))
        quartic += len(c) == 5
        n4 += n == 4
        inexact += abs(_value(e, "S") - exact) > 1e-9
    assert quartic > 20 and n4 > 20 and inexact > 10


# --------------------------------------------------------------------------
# regressions from the audit of the chapter-3 exercises
# --------------------------------------------------------------------------


def _exact_poly(c, x) -> Fraction:
    return sum((Fraction(ck) * Fraction(x) ** k for k, ck in enumerate(c)), Fraction(0))


def test_simple_rules_errors_are_those_of_the_cubic_formulas() -> None:
    """For a cubic, I - M = H^3 f''(m) / 24 and I - T = -H^3 f''(m) / 12;
    f''(m) = 0 (all errors 0) is not drawn, so the closing sentence holds."""
    for seed in range(300):
        e = p3.simple_rules_on_a_cubic(seed)
        p, a, b = e.data["p"], e.data["a"], e.data["b"]
        H, m = Fraction(b - a), Fraction(a + b, 2)
        f2m = Fraction(round(_poly(p).deriv(2)(float(m)) * 4), 4)  # quarters
        assert f2m != 0, seed
        get = {f.name: f.answer for f in e.fields}
        assert get["I"] - get["M"] == H**3 * f2m / 24, seed
        assert get["I"] - get["T"] == -(H**3) * f2m / 12, seed
        assert get["I"] - get["T2"] == -(H**3) * f2m / 48, seed
        assert "half the error and the opposite sign" in e.steps[-1]
        assert f"f''(m) = {p3._ftex(f2m)}$" in e.steps[-1]


def test_undetermined_coefficients_weights_and_the_reason_for_the_degree() -> None:
    reasons = set()
    for seed in range(400):
        e = p3.undetermined_coefficients(seed)
        H, nodes, w = e.data["H"], e.data["nodes"], e.data["exact"]
        assert all(v != 0 for v in w), (seed, w)
        d, m = int(_value(e, "degree")), len(nodes)
        omega = np.polynomial.Polynomial.fromroots([float(x) for x in nodes])
        integral = omega.integ()(float(H)) - omega.integ()(0.0)
        assert (abs(integral) < 1e-12) == (d == m), seed
        last = e.steps[-1]
        if d == m:
            symmetric = all(H - x in nodes for x in nodes)
            if "symmetrically" in last:
                assert symmetric, (seed, nodes)
                reasons.add("symmetric")
            else:
                assert "Radau" in last and not symmetric, (seed, nodes)
                assert m == 2 and (0 in nodes or H in nodes), (seed, nodes)
                reasons.add("Radau")
        else:
            assert "symmetric" not in last and "Radau" not in last
    assert reasons == {"symmetric", "Radau"}


def test_trapezoid_and_romberg_step_values_against_numpy() -> None:
    for seed in range(150):
        e = fd.trapezoid_simpson(seed)
        c, a, b, n = e.data["c"], e.data["a"], e.data["b"], e.data["n"]
        x = np.linspace(a, b, n + 1)
        assert _value(e, "T") == pytest.approx(np.trapezoid(_poly(c)(x), x))
        e = fd.romberg_step(seed)
        f, a, b = e.data["f"], e.data["a"], e.data["b"]
        assert _value(e, "T0") == pytest.approx((b - a) / 2 * (f(a) + f(b)))
        x = np.linspace(a, b, 3)
        assert _value(e, "T1") == pytest.approx(np.trapezoid(f(x), x))


def test_archimedes_level_1_hints_name_every_slip_that_gives_the_value() -> None:
    both = 0
    for seed in range(400):
        e = p3.archimedes_levels(seed)
        p, a, b = e.data["p"], e.data["a"], e.data["b"]
        L = Fraction(b - a)
        fa, fb = _exact_poly(p, a), _exact_poly(p, b)
        fm = _exact_poly(p, Fraction(a + b, 2))
        A1 = (fm - (fa + fb) / 2) * L / 2  # the triangle over the chord
        assert _field(e, "A1").answer == A1
        slips = {"f(m)": fm * L / 2, "base · height / 2": 2 * A1}
        for value, hint in _field(e, "A1").mistakes:
            for words, slip in slips.items():
                assert (words in hint) == (value == slip), (seed, value, hint)
        both += slips["f(m)"] == slips["base · height / 2"] != A1
    assert both > 0  # the case f(m) = f(a) + f(b) occurs


def test_gauss_from_moments_trapezoid_is_never_exact_too() -> None:
    for seed in range(300):
        e = p3.gauss_from_moments(seed)
        c, p = e.data["c"], e.data["p"]
        T = c * (_poly(p)(-c) + _poly(p)(c))
        assert abs(T - _exact(p, -c, c)) > 0.1, seed
        assert "off by $0$" not in e.steps[-1]


def test_removable_singularity_limit_is_never_zero_and_the_factor_prints() -> None:
    for seed in range(300):
        e = p3.removable_singularity(seed)
        p, r = e.data["p"], e.data["r"]
        assert _poly(p).deriv()(r) != 0, seed
        assert _field(e, "lim").mistakes, seed  # 0 is a wrong answer
        factor = "x" if r == 0 else f"(x - {r})" if r > 0 else f"(x + {-r})"
        assert f"the factor ${factor}$" in e.steps[0], (seed, e.steps[0])


def test_gauss_two_point_map_prints_without_zero_and_one() -> None:
    for seed in range(200):
        e = fd.gauss_two_point(seed)
        a, b, step = e.data["a"], e.data["b"], e.steps[0]
        mid, half = (a + b) / 2, (b - a) / 2
        for bad in ("0 +", "1ξ", "1 ξ", "+ -", "0 ∓"):
            assert bad not in step, (seed, step)
        scaled = "ξ" if half == 1 else f"{half:g}ξ"
        expected = f"x = {scaled}" if mid == 0 else f"x = {mid:g} + {scaled}"
        assert f"Map: {expected}," in step, (seed, step)
