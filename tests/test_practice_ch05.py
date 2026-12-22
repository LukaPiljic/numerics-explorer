"""Tests for the further chapter-5 practice generators (exercises/practice_ch05)."""

# The right-hand sides defined in loops are called at once, inside the loop.
# ruff: noqa: B023

import re
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from numprog import exercises as ex
from numprog.exercises import practice_ch05 as p5
from numprog.part1.ch05_odes import ode

GENS = list(p5.GENERATORS[5].items())
SEEDS = range(300)


def _field(e, name):
    return next(f for f in e.fields if f.name == name)


def _reference(f, t_span, y0, t_eval):
    """SciPy's DOP853 with tight tolerances as the independent reference."""
    sol = solve_ivp(
        f, t_span, np.atleast_1d(np.asarray(y0, dtype=float)), method="DOP853",
        rtol=1e-12, atol=1e-12, t_eval=np.atleast_1d(t_eval),
    )  # fmt: skip
    return sol.y[:, -1]


def test_registered_in_the_merged_registry() -> None:
    for name, gen in GENS:
        assert ex.GENERATORS[5][name] is gen
        assert ex.make(name, seed=4).seed == 4


@pytest.mark.parametrize(("name", "gen"), GENS, ids=[n for n, _ in GENS])
def test_answers_are_small_exact_fractions(name, gen) -> None:
    for seed in SEEDS:
        e = gen(seed)
        for f in e.fields:
            values = [f.answer] if f.kind == "number" else list(f.answer)
            if f.kind == "choice":
                assert f.answer in f.options
                continue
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
        assert len(answers) >= 2, (name, field_name, answers)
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
    # the printable worksheet draws the math with mathtext
    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("path")
    for seed in range(80):
        e = gen(seed)
        texts = [e.question, *e.steps, *(f.label for f in e.fields)]
        for text in texts:
            assert text.count("$") % 2 == 0, (name, seed, text)
            for chunk in _MATH.findall(text):
                assert not any(bad in chunk for bad in _FORBIDDEN), chunk
                parser.parse(f"${chunk}$")


# --------------------------------------------------------------------------
# agreement with independent references
# --------------------------------------------------------------------------


def test_separable_ivp_matches_a_numerical_solution() -> None:
    for seed in range(120):
        e = p5.separable_ivp(seed)
        d = e.data
        if d["variant"] == "linear":
            C, a, b = (float(_field(e, k).answer) for k in ("C", "a", "b"))
            alpha, beta = float(d["alpha"]), float(d["beta"])
            # two times: at t = 1 alone a and b could be swapped unnoticed
            for t in (0.5, 1.0):
                y1 = _reference(
                    lambda t, y: (alpha * t + beta) * y, (0, t), float(d["y0"]), t
                )[0]
                assert C * np.exp(a * t * t + b * t) == pytest.approx(y1, rel=1e-9)
        else:
            c = float(d["c"])
            y1 = _reference(
                lambda t, y: -c * y**2,
                (float(d["t0"]), float(d["t1"])),
                float(d["y0"]),
                float(d["t1"]),
            )[0]
            assert float(_field(e, "y").answer) == pytest.approx(y1, rel=1e-9)


def test_separable_ivp_hints_a_sign_error_only_when_it_has_a_value() -> None:
    """1/y = 1/y0 - c (t1 - t0) is the sign error; when it is 0 there is no
    value, and -y(t1) must not get the antiderivative hint instead."""
    zero = 0
    for seed in range(1000):
        e = p5.separable_ivp(seed)
        d = e.data
        if d["variant"] != "quadratic":
            continue
        f = _field(e, "y")
        flipped = 1 / d["y0"] - d["c"] * (d["t1"] - d["t0"])
        hint = "An antiderivative of y⁻² is −1/y"
        if flipped == 0:
            zero += 1
            assert not any(h.startswith(hint) for _, h in f.mistakes), seed
            assert not (f.diagnose(ex.core._show(-f.answer)) or "").startswith(hint)
        else:
            assert f.diagnose(ex.core._show(1 / flipped)).startswith(hint), seed
    assert zero > 0


def test_ivp_condition_matches_the_measured_perturbation_growth() -> None:
    rk4 = ode.explicit_rk(ode.RK4)
    for seed in range(60):
        e = p5.ivp_condition(seed)
        alpha, beta, T = (float(e.data[k]) for k in ("alpha", "beta", "T"))
        _, delta = ode.perturbation_growth(
            rk4, lambda t, y: (alpha + beta * t) * y, (0, T), 1.0, 1e-2, eps=1e-6
        )
        g = float(_field(e, "g").answer)
        assert np.log(delta[-1] / 1e-6) == pytest.approx(g, abs=1e-5)
        assert (_field(e, "larger").answer == "larger") == (delta[-1] > 1e-6)
        # dies out: measured on a long run, where the t² term has taken over
        _, late = ode.perturbation_growth(
            rk4, lambda t, y: (alpha + beta * t) * y, (0, 12), 1.0, 1e-2, eps=1e-6
        )
        dies = _field(e, "dies").answer
        assert dies == ("yes" if late[-1] < 1e-6 * 1e-6 else "no"), seed
        assert dies == "yes" or late[-1] > 1e-6 * 1e6, seed


def test_ivp_condition_grades_the_end_value_when_delta_is_not_monotone() -> None:
    # alpha and beta of opposite sign: delta first grows, then shrinks below eps
    for seed in range(400):
        e = p5.ivp_condition(seed)
        alpha, beta, T = (e.data[k] for k in ("alpha", "beta", "T"))
        if alpha > 0 > beta and alpha * T + beta * T * T / 2 < 0:
            assert _field(e, "larger").answer == "smaller"
            assert "not monotone" in " ".join(e.steps)
            assert "larger or smaller" in e.question
            return
    pytest.fail("no seed draws a non-monotone perturbation")


def test_rk4_step_slopes_and_value() -> None:
    for seed in range(200):
        e = p5.rk4_step(seed)
        lam, g, y0, dt = (e.data[k] for k in ("lam", "g", "y0", "dt"))

        def f(t, y):
            return lam * y + g * t

        T1 = f(0, y0)
        T2 = f(dt / 2, y0 + dt / 2 * T1)
        T3 = f(dt / 2, y0 + dt / 2 * T2)
        T4 = f(dt, y0 + dt * T3)
        for name, value in zip(("T1", "T2", "T3", "T4"), (T1, T2, T3, T4), strict=True):
            assert _field(e, name).answer == value
        y1 = _field(e, "y1").answer
        assert y1 == y0 + dt / 6 * (T1 + 2 * T2 + 2 * T3 + T4)
        # RK4 has local error O(dt^5): close to the exact solution
        exact = _reference(
            lambda t, y: float(lam) * y + float(g) * t,
            (0, float(dt)),
            float(y0),
            float(dt),
        )[0]
        assert abs(float(y1) - exact) < 0.02 * (1 + abs(exact))


def test_euler_and_heun_at_equal_cost_match_independent_loops() -> None:
    winners = set()
    for seed in range(300):
        e = p5.ode_several_steps(seed)
        a, s, h, y0 = (Fraction(e.data[k]) for k in ("a", "s", "h", "y0"))
        assert abs(a) >= 2  # for a = 1 and a = -1 Heun is exact
        calls = 0

        def f(t, y):
            nonlocal calls
            calls += 1
            return a * y / (t + s)

        t, y, heun = Fraction(0), y0, []
        for _ in range(2):
            k1 = f(t, y)
            k2 = f(t + h, y + h * k1)
            t, y = t + h, y + h * (k1 + k2) / 2
            heun.append(y)
        assert calls == 4 and t == 2 * h
        t, y, euler = Fraction(0), y0, []
        for _ in range(4):
            y = y + h / 2 * f(t, y)
            t = t + h / 2
            euler.append(y)
        assert calls == 8 and t == 2 * h
        assert _field(e, "heun").answer == tuple(heun)
        assert _field(e, "euler").answer == tuple(euler)
        assert all(euler)  # no run that is stuck at 0
        # the given solution solves the problem (SciPy)
        exact = _reference(
            lambda t, y: float(a) * y / (t + float(s)),
            (0, float(2 * h)),
            float(y0),
            float(2 * h),
        )[0]
        assert float(_field(e, "exact").answer) == pytest.approx(exact, rel=1e-9)
        d_heun, d_euler = abs(float(heun[-1]) - exact), abs(float(euler[-1]) - exact)
        assert abs(d_heun - d_euler) > 1e-6
        closer = _field(e, "closer").answer
        assert closer == ("Heun" if d_heun < d_euler else "Euler")
        winners.add(closer)
    assert winners == {"Heun", "Euler"}


def test_implicit_euler_step_solves_its_equation() -> None:
    for seed in range(200):
        e = p5.implicit_euler_step(seed)
        d = e.data
        z = _field(e, "implicit").answer
        dt, y0 = d["dt"], d["y0"]
        if d["variant"] == "linear":
            lam, g = d["lam"], d["g"]
            assert z == y0 + dt * (lam * z + g)
            assert _field(e, "explicit").answer == y0 + dt * (lam * y0 + g)
            # y0 is no steady state: the two steps differ
            assert lam * y0 + g != 0 and z != _field(e, "explicit").answer
        else:
            c = d["c"]
            assert z == y0 - dt * c * z * z and z > 0
            assert _field(e, "explicit").answer == y0 - dt * c * y0 * y0
            exact = _reference(
                lambda t, y: -float(c) * y**2, (0, float(dt)), float(y0), float(dt)
            )[0]
            assert float(_field(e, "exact").answer) == pytest.approx(exact, rel=1e-9)


def test_trapezoid_predictor_corrector_against_heun_and_the_implicit_rule() -> None:
    heun = ode.explicit_rk(ode.HEUN)
    for seed in range(120):
        e = p5.trapezoid_predictor_corrector(seed)
        lam, g, y0, dt = (float(e.data[k]) for k in ("lam", "g", "y0", "dt"))

        def f(t, y):
            return lam * y + g

        assert float(_field(e, "pc1").answer) == pytest.approx(
            heun(f, 0.0, np.array([y0]), dt)[0], abs=1e-12
        )
        # exact arithmetic, independent of the package
        lam_q, g_q, y0_q, dt_q = (Fraction(e.data[k]) for k in ("lam", "g", "y0", "dt"))

        def fq(y):
            return lam_q * y + g_q

        trap = Fraction(_field(e, "trap").answer)
        assert trap == y0_q + dt_q / 2 * (fq(y0_q) + fq(trap))
        pc1 = y0_q + dt_q / 2 * (fq(y0_q) + fq(y0_q + dt_q * fq(y0_q)))
        pc2 = y0_q + dt_q / 2 * (fq(y0_q) + fq(pc1))
        assert Fraction(_field(e, "pc1").answer) == pc1
        assert Fraction(_field(e, "pc2").answer) == pc2


def test_midpoint_steps_match_an_independent_loop() -> None:
    for seed in range(200):
        e = p5.midpoint_steps(seed)
        lam, g, y0, dt = (e.data[k] for k in ("lam", "g", "y0", "dt"))
        ys = [y0, y0 + dt * (lam * y0 + g)]
        for _ in range(4):
            ys.append(ys[-2] + 2 * dt * (lam * ys[-1] + g))
        assert _field(e, "ys").answer == tuple(ys[1:])
        star = -g / lam
        trend = "larger" if abs(ys[5] - star) > abs(y0 - star) else "smaller"
        assert _field(e, "trend").answer == trend
        assert abs(ys[5] - star) != abs(y0 - star)


def test_local_vs_global_factors_match_measured_errors() -> None:
    tabs = {name: tab for name, tab in p5._METHODS if tab is not None}

    def flow(t, y, h):
        return y * np.exp(-h)

    for seed in range(60):
        e = p5.local_vs_global(seed)
        p, r = e.data["p"], e.data["r"]
        assert _field(e, "local").answer == Fraction(r) ** (p + 1)
        assert _field(e, "defect").answer == Fraction(r) ** p
        assert _field(e, "global").answer == Fraction(r) ** p
        # the limit in the last sentence: over all grid points (convergence)
        # or of one step from exact data (consistency)
        last = e.question.split("Finally")[1]
        notion = "convergence" if "\\max_k" in last else "consistency"
        assert _field(e, "notion").answer == notion, seed
        assert ("u_k(t_{k+1})" in last) == (notion == "consistency")
        tab = tabs.get(e.data["method"])
        if tab is None:
            assert p == 3  # three-step Adams-Bashforth
            continue
        dt = 0.1 if p < 4 else 0.2
        step = ode.explicit_rk(tab)
        decay = lambda t, y: -y  # noqa: E731
        big = ode.local_errors(step, decay, (0, dt), 1.0, dt, flow)[0]
        small = ode.local_errors(step, decay, (0, dt / r), 1.0, dt / r, flow)[0]
        assert big / small == pytest.approx(r ** (p + 1), rel=0.25)


def test_euler_interest_matches_a_payment_schedule_and_the_exact_debt() -> None:
    outcomes = set()
    for seed in range(300):
        e = p5.euler_interest(seed)
        rho, m, y0, r = (Fraction(e.data[k]) for k in ("rho", "m", "y0", "r"))
        star = _field(e, "star").answer
        assert rho * star - r == 0 and star != y0
        # the bookkeeping of a lender: interest on the debt, then the payment
        debt, book = y0, []
        while debt > 0 and len(book) < 60:
            interest = debt * rho / m
            debt = debt + interest - r / m
            book.append(debt)
        assert _field(e, "ys").answer == tuple(book[:3])
        assert book[2] > 0
        count = _field(e, "count").answer
        if y0 < star:
            assert debt <= 0 and count == len(book) >= 4
        else:
            assert debt > y0 and count == 0
        # the continuous model at the same time, by SciPy
        T = float(3 / m)
        cont = _reference(lambda t, y: float(rho) * y - float(r), (0, T), float(y0), T)[
            0
        ]
        assert cont > 0
        assert abs(cont - float(book[2])) > 1e-3
        side = _field(e, "side").answer
        assert side == ("above" if float(book[2]) > cont else "below")
        outcomes.add((count == 0, side))
    assert outcomes == {(True, "below"), (False, "above")}


def test_stiff_step_limit_closed_forms() -> None:
    for seed in range(200):
        e = p5.stiff_step_limit(seed)
        lam, c, y0, dt, k = (e.data[n] for n in ("lam", "c", "y0", "dt", "k"))
        q = lam * dt
        assert _field(e, "explicit").answer == c + (1 - q) ** k * (y0 - c)
        assert _field(e, "implicit").answer == c + (y0 - c) / (1 + q) ** k
        assert _field(e, "limit").answer == Fraction(2) / lam
        assert (_field(e, "stable").answer == "yes") == (abs(1 - q) <= 1)


def test_generators_draw_again_on_excluded_instances() -> None:
    # seeds whose first draw was an excluded instance before the guard
    checks = {
        p5.separable_ivp: (
            (6, 62, 148, 154),
            lambda e: (
                e.data["variant"] == "linear"
                and p5._published("sep", (e.data["alpha"], e.data["beta"]))
            ),
        ),
        p5.implicit_euler_step: (
            (21, 23, 37, 47),
            lambda e: (
                e.data["variant"] == "linear"
                and p5._published("lin", (e.data[k] for k in ("lam", "g", "y0")))
            ),
        ),
        p5.trapezoid_predictor_corrector: (
            (101, 223, 413, 458),
            lambda e: p5._published("lin", (e.data[k] for k in ("lam", "g", "y0"))),
        ),
        p5.midpoint_steps: (
            (32, 36, 145, 291, 334, 335),
            lambda e: (
                p5._published("lin", (e.data[k] for k in ("lam", "g", "y0")))
                or p5._published("seq", _field(e, "ys").answer)
            ),
        ),
    }
    assert len(p5._PUBLISHED) == 3
    for gen, (seeds, hit) in checks.items():
        for seed in (*seeds, *range(600)):
            assert not hit(gen(seed)), (gen.__name__, seed)


def test_diagnose_trouble_against_roots_and_runs() -> None:
    from scipy.linalg import expm

    explicit = ode.explicit_rk(ode.EULER)
    for seed in range(300):
        e = p5.diagnose_trouble(seed)
        a, c, y0, dt, T = (e.data[n] for n in ("a", "c", "y0", "dt", "T"))
        method = e.data["method"]
        steps = T / dt
        assert steps.denominator == 1 and steps >= 4
        # the perturbation of the exact solution: a 1x1 matrix exponential
        g = _field(e, "g").answer
        assert np.isclose(np.exp(float(g)), expm([[float(a * T)]])[0, 0])
        # per-step factors from the characteristic polynomial, by NumPy
        z = float(a * dt)
        poly = {
            "explicit Euler": [1, -(1 + z)],
            "implicit Euler": [1 - z, -1],
            "midpoint rule": [1, -2 * z, -1],
        }[method]
        largest = np.abs(np.roots(poly)).max()
        assert np.isclose(float(_field(e, "factor").answer), largest)
        # the same factor in a run: the distance to c shrinks or grows by it
        if method != "midpoint rule":

            def f(t, y):
                return float(a) * (y - float(c))

            span = (0.0, float(2 * dt))
            if method == "explicit Euler":
                _, Y = ode.integrate(explicit, f, span, float(y0), float(dt))
            else:
                _, Y = ode.implicit_euler(
                    float(a), span, float(y0), float(dt), g=lambda t: -float(a * c)
                )
            ratio = abs(Y[2, 0] - float(c)) / abs(Y[1, 0] - float(c))
            assert np.isclose(ratio, largest)
        # the diagnosis: growing problem, else does a much smaller step help?
        small = np.abs(np.roots({
            "explicit Euler": [1, -(1 + z / 100)],
            "implicit Euler": [1 - z / 100, -1],
            "midpoint rule": [1, -2 * z / 100, -1],
        }[method])).max()  # fmt: skip
        if a > 0:
            expected = "problem"
        elif largest <= 1:
            expected = "none"
        elif small <= 1:
            expected = "step"
        else:
            expected = "method"
        assert _field(e, "trouble").answer == expected, (seed, method, z)


def test_steps_have_no_unit_factors_zero_terms_or_undefined_symbols() -> None:
    """'1 y₁²', '(−1 ± 3) / 1', 'y₀ + δt (−6 y₁ + 0)', 'y_k − 0' and
    "y' = (y - 1)" came out for some draws, and the questions used λ, c
    and a without saying what they are."""
    bad = {
        "factor 1": re.compile(r"(?<![\d/.^])1 y"),
        "division by 1": re.compile(r"\) / 1(?![\d/.])"),
        "zero term": re.compile(r"[+−-] 0(?![\d/.])"),
        "bare brackets": re.compile(r"y' = \(y"),
    }
    gens = (p5.implicit_euler_step, p5.stiff_step_limit, p5.diagnose_trouble)
    for gen in gens:
        for seed in range(1000):
            e = gen(seed)
            for text in (e.question, *e.steps):
                for what, pattern in bad.items():
                    assert not pattern.search(text), (gen.__name__, seed, what, text)
            if gen is p5.stiff_step_limit:
                lam, c = e.data["lam"], e.data["c"]
                assert f"$\\lambda = {lam}$ and $c = {c}$" in e.question
            if gen is p5.diagnose_trouble:
                a, c = e.data["a"], e.data["c"]
                assert f"$c = {c}$" in e.question and "$a = " in e.question
                head = e.question.split("$a = ")[1].split("$")[0]
                assert Fraction(head.replace("\\frac{", "").replace("}{", "/")
                                .replace("}", "")) == a  # fmt: skip
