"""Tests for the further chapter-6 practice generators (exercises/practice_ch06)."""

import hashlib
import re
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import eigvalsh, solve, solve_triangular
from scipy.optimize import fsolve

from numprog import exercises as ex
from numprog.exercises import practice_ch06 as p6

GENS = list(p6.GENERATORS[6].items())
SEEDS = range(300)


def _field(e, name):
    return next(f for f in e.fields if f.name == name)


def _ans(e, name):
    return _field(e, name).answer


def _vec(e, name):
    return np.array([float(v) for v in _ans(e, name)])


def test_registered_in_the_merged_registry() -> None:
    for name, gen in GENS:
        assert ex.GENERATORS[6][name] is gen
        assert ex.make(name, seed=4).seed == 4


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
    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("path")
    for seed in range(60):
        e = gen(seed)
        texts = [e.question, *e.steps, *(f.label for f in e.fields)]
        for text in texts:
            assert text.count("$") % 2 == 0, (name, seed, text)
            for chunk in _MATH.findall(text):
                assert not any(bad in chunk for bad in _FORBIDDEN), chunk
                if "pmatrix" not in chunk:  # matrices are drawn by hand
                    parser.parse(f"${chunk}$")


def test_excluded_instances_are_never_drawn() -> None:
    assert len(p6._PUBLISHED) == 2
    for seed in SEEDS:
        a = p6.jacobi_gs_sweeps(seed).data
        assert not p6._published("sweeps", [*np.ravel(a["A"]), *a["b"]])
        s = p6.steepest_descent_two_steps(seed).data
        assert not p6._published("sd", [*np.ravel(s["A"]), *s["b"]])
        c = p6.cg_two_steps(seed).data
        assert not p6._published("sd", [*np.ravel(c["A"]), *c["b"]])


def test_cg_two_steps_skips_the_excluded_steepest_descent_system() -> None:
    # without the guard, this seed draws an excluded system
    c = p6.cg_two_steps(19679).data
    assert not p6._published("sd", [*np.ravel(c["A"]), *c["b"]])


def test_exclusion_redraws(monkeypatch) -> None:
    # exclude seed 0's instance: the generator must draw another one
    first = p6.steepest_descent_two_steps(0).data
    values = [*np.ravel(first["A"]), *first["b"]]
    digest = hashlib.sha256(p6._key("sd", values).encode()).hexdigest()[:16]
    monkeypatch.setattr(p6, "_PUBLISHED", frozenset({digest}))
    assert p6._published("sd", values)
    again = p6.steepest_descent_two_steps(0).data
    assert not p6._published("sd", [*np.ravel(again["A"]), *again["b"]])
    assert not (
        np.array_equal(again["A"], first["A"])
        and np.array_equal(again["b"], first["b"])
    )


# --------------------------------------------------------------------------
# agreement with independent references
# --------------------------------------------------------------------------


def test_jacobi_gs_convergence_matches_numpy() -> None:
    for seed in range(150):
        e = p6.jacobi_gs_convergence(seed)
        A = np.array(e.data["A"], dtype=float)
        D, L = np.diag(np.diag(A)), np.tril(A, -1)
        GJ = np.eye(2) - solve(D, A)
        GG = np.eye(2) - solve_triangular(D + L, A, lower=True)
        rho_j = max(abs(np.linalg.eigvals(GJ)))
        rho_g = max(abs(np.linalg.eigvals(GG)))
        assert float(_ans(e, "rj2")) == pytest.approx(rho_j**2, rel=1e-12)
        assert float(_ans(e, "rgs")) == pytest.approx(rho_g, rel=1e-12)
        np.testing.assert_allclose(_vec(e, "gj"), [GJ[0, 1], GJ[1, 0]], atol=1e-12)
        assert float(_ans(e, "gg")) == pytest.approx(GG[1, 1])
        assert _ans(e, "conv") == ("yes" if rho_g < 1 else "no")
        # the error recursion with iteration indices: without them
        # 'e_2 = g21 g12 e_2' reads as an equation that forces e_2 = 0
        text = " ".join(e.steps)
        assert "e^{(k+1)}_2 = g_{21} e^{(k+1)}_1 = g_{21} g_{12} e^{(k)}_2" in text
        assert "e_2 = g_{21}" not in text


def _sweeps_reference(A, b, k, in_place):
    x = np.zeros(len(b))
    for _ in range(k):
        old = x.copy()
        for i in range(len(b)):
            v = x if in_place else old
            x[i] = (b[i] - A[i] @ v + A[i, i] * v[i]) / A[i, i]
    return x


def test_jacobi_gs_sweeps_match_a_plain_loop() -> None:
    for seed in range(150):
        e = p6.jacobi_gs_sweeps(seed)
        A, b = np.array(e.data["A"], float), np.array(e.data["b"], float)
        xs = np.array(e.data["x_star"], float)
        np.testing.assert_allclose(A @ xs, b, atol=1e-12)
        for k in (1, 2):
            np.testing.assert_allclose(
                _vec(e, f"J{k}"), _sweeps_reference(A, b, k, False), atol=1e-12
            )
            np.testing.assert_allclose(
                _vec(e, f"G{k}"), _sweeps_reference(A, b, k, True), atol=1e-12
            )
        ej = np.max(np.abs(_vec(e, "J2") - xs))
        eg = np.max(np.abs(_vec(e, "G2") - xs))
        assert ej != eg
        assert _ans(e, "closer") == ("Jacobi" if ej < eg else "Gauss–Seidel")


def test_richardson_steps_match_numpy_and_real_runs() -> None:
    rng = np.random.default_rng(1)
    for seed in range(200):
        e = p6.richardson_steps(seed)
        A, k = np.array(e.data["A"], float), e.data["k"]
        lam = np.sort(np.linalg.eigvals(A).real)
        assert 0 < lam[0] < lam[1]
        np.testing.assert_allclose(_vec(e, "lam"), lam, atol=1e-10)

        def rho(w, A=A):
            return max(abs(np.linalg.eigvals(np.eye(2) - w * A)))

        # the limit: convergent just below it, divergent just above
        w_max = float(_ans(e, "wmax"))
        assert rho(0.999 * w_max) < 1 < rho(1.001 * w_max)
        assert rho(1e-3 * w_max) < 1
        # the best constant omega: no better value on a fine grid
        best = float(_ans(e, "best"))
        assert rho(best) == pytest.approx(float(_ans(e, "rho")), abs=1e-10)
        grid = [rho(w) for w in np.linspace(0, w_max, 401)]
        assert min(grid) >= rho(best) - 1e-10
        assert min(rho(0.98 * best), rho(1.02 * best)) > rho(best) + 1e-4
        # runs on a system with a known solution, from a random start
        x_star, x0 = rng.normal(size=2), rng.normal(size=2)
        x = x0
        for _ in range(k):
            x = x + best * (A @ x_star - A @ x)
        np.testing.assert_allclose(
            x - x_star, float(_ans(e, "c")) * (x0 - x_star), atol=1e-10
        )
        w = _vec(e, "pair")
        assert w[0] < w[1]
        for order in (w, w[::-1]):
            x = x0
            for omega in order:
                x = x + omega * (A @ x_star - A @ x)
            np.testing.assert_allclose(x, x_star, atol=1e-10)


def test_steepest_descent_steps_match_a_plain_loop() -> None:
    for seed in range(150):
        e = p6.steepest_descent_two_steps(seed)
        A, b = np.array(e.data["A"], float), np.array(e.data["b"], float)
        assert np.all(np.linalg.eigvalsh(A) > 0)
        x = np.zeros(2)
        alphas, xs, rs = [], [], []
        for _ in range(2):
            r = b - A @ x
            rs.append(r)
            alphas.append(r @ r / (r @ A @ r))
            x = x + alphas[-1] * r
            xs.append(x)
        assert float(_ans(e, "a0")) == pytest.approx(alphas[0])
        assert float(_ans(e, "a1")) == pytest.approx(alphas[1])
        np.testing.assert_allclose(_vec(e, "x1"), xs[0], atol=1e-12)
        np.testing.assert_allclose(_vec(e, "r1"), rs[1], atol=1e-12)
        np.testing.assert_allclose(_vec(e, "x2"), xs[1], atol=1e-12)
        assert abs(rs[0] @ rs[1]) < 1e-9


def test_cg_two_steps_end_at_the_solution() -> None:
    for seed in range(150):
        e = p6.cg_two_steps(seed)
        A, b = np.array(e.data["A"], float), np.array(e.data["b"], float)
        np.testing.assert_allclose(_vec(e, "x2"), solve(A, b), atol=1e-12)
        r0, p0 = b, b
        a0 = r0 @ r0 / (p0 @ A @ p0)
        r1 = r0 - a0 * A @ p0
        beta = r1 @ r1 / (r0 @ r0)
        p1 = r1 + beta * p0
        np.testing.assert_allclose(_vec(e, "x1"), a0 * p0, atol=1e-12)
        np.testing.assert_allclose(_vec(e, "r1"), r1, atol=1e-12)
        assert float(_ans(e, "beta")) == pytest.approx(beta)
        np.testing.assert_allclose(_vec(e, "p1"), p1, atol=1e-12)
        assert abs(p1 @ A @ p0) < 1e-9


def test_descent_rate_bounds_match_eigvalsh() -> None:
    for seed in range(150):
        e = p6.descent_rate_bounds(seed)
        A = np.array(e.data["A"], float)
        lam = eigvalsh(A)
        assert float(_ans(e, "lmin")) == pytest.approx(lam[0])
        assert float(_ans(e, "lmax")) == pytest.approx(lam[1])
        kappa = lam[1] / lam[0]
        assert kappa > 1
        assert float(_ans(e, "kappa")) == pytest.approx(kappa)
        q = (kappa - 1) / (kappa + 1)
        assert float(_ans(e, "q")) == pytest.approx(q)
        assert float(_ans(e, "qk")) == pytest.approx(q ** e.data["k"])
        s = np.sqrt(kappa)
        assert float(_ans(e, "q_cg")) == pytest.approx((s - 1) / (s + 1))


def test_descent_rate_bound_holds_and_is_attained() -> None:
    # one exact line search from many random starts: the A-norm ratio of the
    # errors never exceeds q, and the worst start comes close to it
    rng = np.random.default_rng(0)
    for seed in range(0, 300, 30):
        e = p6.descent_rate_bounds(seed)
        A = np.array(e.data["A"], float)
        q = float(_ans(e, "q"))
        worst = 0.0
        for theta in np.linspace(0, np.pi, 721):
            e0 = np.array([np.cos(theta), np.sin(theta)]) * rng.uniform(0.5, 2)
            r = -A @ e0
            e1 = e0 + (r @ r) / (r @ A @ r) * r
            worst = max(worst, np.sqrt(e1 @ A @ e1) / np.sqrt(e0 @ A @ e0))
        assert worst <= q + 1e-12
        assert worst > q - 1e-3


def test_restrict_prolong_matches_matrices() -> None:
    P = np.zeros((7, 3))
    for j in range(3):
        P[2 * j : 2 * j + 3, j] = [0.5, 1, 0.5]
    for seed in range(150):
        e = p6.restrict_prolong(seed)
        r, ec = np.array(e.data["r"], float), np.array(e.data["ec"], float)
        np.testing.assert_allclose(_vec(e, "fw"), P.T @ r / 2, atol=1e-12)
        np.testing.assert_allclose(_vec(e, "inj"), r[1::2], atol=1e-12)
        np.testing.assert_allclose(_vec(e, "pro"), P @ ec, atol=1e-12)


def test_restrict_prolong_claims_about_linear_vectors_are_true() -> None:
    """The solution said both transfers carry a linear vector without error;
    linear interpolation uses the boundary value 0, so it does not."""
    P = np.zeros((7, 3))
    for j in range(3):
        P[2 * j : 2 * j + 3, j] = [0.5, 1, 0.5]
    x = np.arange(1, 8, dtype=float)
    for slope, shift in ((1, 0), (-2, 3), (1, -8)):
        v = slope * x + shift  # a linear vector on the fine points
        # full weighting reproduces it at the coarse points x2, x4, x6
        np.testing.assert_allclose(P.T @ v / 2, v[1::2])
        e = P @ v[1::2]  # interpolation of its coarse samples
        np.testing.assert_allclose(e[1:6], v[1:6])  # exact at x2 .. x6
        # at x1 (x7) exact exactly when the function vanishes at x0 (x8)
        assert np.isclose(e[0], v[0]) == (shift == 0)
        assert np.isclose(e[6], v[6]) == (slope * 8 + shift == 0)
    last = p6.restrict_prolong(0).steps[-1]
    assert "without error" not in last
    assert "reproduces every linear vector at the coarse points" in last
    assert "exact there only if the function vanishes at that boundary" in last


def test_resistor_ladder_matches_a_circuit_and_the_bound() -> None:
    ratios = set()
    for seed in range(300):
        e = p6.fixed_point_check(seed)
        R, S, tol = e.data["R"], e.data["S"], e.data["tol"]
        ratios.add(Fraction(S, R))

        def add_section(x, R=R, S=S):
            return R + 1 / (Fraction(1, S) + 1 / Fraction(x))  # S parallel to x

        ladder = [Fraction(R + S)]
        for _ in range(30):
            ladder.append(add_section(ladder[-1]))
        star = _ans(e, "star")
        assert add_section(star) == star and star > 0
        assert float(ladder[-1]) == pytest.approx(float(star), rel=1e-3)
        assert _ans(e, "image") == (add_section(R), add_section(R + S))
        assert R <= _ans(e, "image")[0] < _ans(e, "image")[1] <= R + S
        # slopes by central differences on a fine grid
        x, h = np.linspace(R, R + S, 2001), 1e-5
        gf = lambda x, R=R, S=S: R + S * x / (S + x)  # noqa: E731
        slope = (gf(x + h) - gf(x - h)) / (2 * h)
        assert float(_ans(e, "L")) == pytest.approx(slope.max(), abs=1e-7)
        q = (gf(float(star) + h) - gf(float(star) - h)) / (2 * h)
        assert float(_ans(e, "q")) == pytest.approx(q, abs=1e-7)
        # the measured error ratio tends to that factor
        assert float((ladder[4] - star) / (ladder[3] - star)) == pytest.approx(
            float(_ans(e, "q")), rel=0.05
        )
        # the smallest k of the bound, and the guarantee holds
        L, k = _ans(e, "L"), _ans(e, "k")
        assert L < 1
        bounds = [L**j / (1 - L) * abs(ladder[1] - ladder[0]) for j in range(27)]
        assert k == min(j for j, value in enumerate(bounds) if value <= tol) >= 3
        for x_j, value in zip(ladder, bounds, strict=False):
            assert abs(x_j - star) <= value
    assert ratios == {Fraction(s, r) for r, s in p6._LADDERS}


def test_newton_multiple_root_matches_polynomial_arithmetic() -> None:
    for seed in range(300):
        e = p6.newton_multiple_root(seed)
        m, r, s, x0 = (e.data[k] for k in ("m", "r", "s", "x0"))
        assert len({r, s, x0}) == 3
        # f expanded with NumPy, evaluated exactly by Horner's scheme
        coef = np.poly([r] * m + [s]).round().astype(int)
        dcoef = np.polyder(coef)

        def value(c, x):
            out = Fraction(0)
            for a in c:
                out = out * x + int(a)
            return out

        def newton(x, factor=1, coef=coef, dcoef=dcoef):
            return x - factor * value(coef, x) / value(dcoef, x)

        x = [Fraction(x0)]
        for _ in range(2):
            x.append(newton(x[-1]))
        assert _ans(e, "x1") == x[1]
        ratios = tuple((x[j + 1] - r) / (x[j] - r) for j in range(2))
        assert _ans(e, "q") == ratios and all(0 < q < 1 for q in ratios)
        assert _ans(e, "y") == newton(x[0], m)
        assert _ans(e, "qy") == (newton(x[0], m) - r) / (x0 - r)
        # the limit of the ratio, and quadratic convergence of the repaired step
        z, old = float(x0), None
        for _ in range(40):
            old, z = z, z - (z - r) * (z - s) / (m * (z - s) + (z - r))
            if abs(z - r) < 1e-7:
                break
        assert (z - r) / (old - r) == pytest.approx(float(_ans(e, "lim")), abs=1e-3)
        y = Fraction(x0)
        for _ in range(7):
            y = newton(y, m) if y != r else y
            y = y.limit_denominator(10**12)
        assert abs(float(y - r)) < 1e-9


def test_newton_system_step_matches_numpy() -> None:
    for seed in range(150):
        e = p6.newton_system_step(seed)
        d = e.data
        alpha, (g1, g2), x0 = d["alpha"], d["g"], np.array(d["x0"], float)

        def F(x, alpha=alpha, g1=g1, g2=g2):
            return np.array(
                [x[0] ** 2 + x[1] ** 2 - g1, x[0] * x[1] + alpha * x[0] - g2]
            )

        J0 = np.array([[2 * x0[0], 2 * x0[1]], [x0[1] + alpha, x0[0]]])
        np.testing.assert_allclose(_vec(e, "F0"), F(x0), atol=1e-12)
        np.testing.assert_allclose(_vec(e, "J1"), J0[0], atol=1e-12)
        np.testing.assert_allclose(_vec(e, "J2"), J0[1], atol=1e-12)
        s = solve(J0, -F(x0))
        np.testing.assert_allclose(_vec(e, "s"), s, atol=1e-12)
        x1 = x0 + s
        np.testing.assert_allclose(_vec(e, "x1"), x1, atol=1e-12)
        np.testing.assert_allclose(_vec(e, "x2"), x1 + solve(J0, -F(x1)), atol=1e-10)


def test_newton_system_step_always_has_a_root_that_newton_approaches() -> None:
    """45 % of the systems had no real root, so 'Solve F(x) = 0' and the
    remark on the chord method's linear convergence were void. Every
    system now has a simple root near x0, and both steps approach it."""
    for seed in range(300):
        e = p6.newton_system_step(seed)
        d = e.data
        alpha, (g1, g2) = d["alpha"], d["g"]

        def F(x, alpha=alpha, g1=g1, g2=g2):
            return [x[0] ** 2 + x[1] ** 2 - g1, x[0] * x[1] + alpha * x[0] - g2]

        def J(x, alpha=alpha):
            return np.array([[2 * x[0], 2 * x[1]], [x[1] + alpha, x[0]]], float)

        # the root, exactly; the Jacobian there is invertible (a simple root)
        root = [Fraction(v) for v in d["root"]]
        assert F(root) == [0, 0], seed
        assert abs(np.linalg.det(J(root))) > 0.5, seed
        # the system as printed in the question
        assert f"x_2^2 - {g1}" in e.question
        sign = "-" if g2 > 0 else "+"
        assert (f"x_1 {sign} {abs(g2)} " in e.question) == (g2 != 0), seed
        # SciPy finds the root from x0, and Newton and chord steps approach
        # it: smaller residual and smaller distance
        found, _, ok, _ = fsolve(F, d["x0"], fprime=J, full_output=True)
        assert ok == 1 and np.allclose(found, np.array(root, float)), seed
        x0, x1, x2 = (
            np.array(v, float) for v in (d["x0"], _vec(e, "x1"), _vec(e, "x2"))
        )
        res = [np.linalg.norm(F(x)) for x in (x0, x1, x2)]
        dist = [np.linalg.norm(x - np.array(root, float)) for x in (x0, x1, x2)]
        assert res[0] > res[1] > res[2] and dist[0] > dist[1] > dist[2], seed
        assert "near a simple root" in e.steps[-1]


@pytest.mark.parametrize(
    ("name", "seed"),
    [
        ("Jacobi and Gauss–Seidel sweep", 200),
        ("two Jacobi and two Gauss–Seidel sweeps", 2505),
    ],
)
def test_sweep_generators_redraw_when_an_iterate_is_exact(name, seed):
    # these seeds used to draw a system whose float sweep hit x* exactly, so
    # the solver stopped early and the generator ran out of iterates
    e = ex.make(name, seed=seed)
    assert all(f.answer is not None for f in e.fields)
