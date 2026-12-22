"""Practice exercises for Foundations: chapters 3 and 5.

Every generator takes a seed and returns an Exercise; GENERATORS maps each
chapter to its exercises in display order (see numprog.exercises). The
generators of chapters 2 and 4 live in interpolation_systems, those of
chapter 1 in number_systems.
"""

import hashlib
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _show,
    _vec,
)
from numprog.part1.ch03_quadrature import quadrature as qd
from numprog.part1.ch05_odes import ode

# --------------------------------------------------------------------------
# Chapter 3: Quadrature
# --------------------------------------------------------------------------


# Instances that appear in exercises and worked examples elsewhere
# (an integrand with its interval, a data table, a node set). Only SHA-256
# digests (first 16 hex digits) of their keys are stored; a generator that
# draws one of them draws again.
_PUBLISHED = frozenset(
    {
        "0180f96eaa8551b7",
        "0b27763c37e70bb9",
        "11d3a2251f83de8e",
        "5561c5f39fc24eed",
        "7524a13224b869b0",
        "7fc3dd06e257f6aa",
        "80bdf7b63a47dee7",
        "836c1fa150be3e38",
        "f4403f13bfbd371e",
        "fa2880ca771c054d",
    }
)


def _published(kind: str, values) -> bool:
    """True if the key kind:values (exact fractions) is one of those instances."""
    key = kind + ":" + ",".join(str(Fraction(v)) for v in values)
    return hashlib.sha256(key.encode()).hexdigest()[:16] in _PUBLISHED


def _published_poly(c, a, b) -> bool:
    return _published("poly", [len(c), *c, a, b])


def _poly_tex(c) -> str:
    """LaTeX of sum c_k x^k with integer coefficients: '2 + x - 3x^{4}'."""
    out = ""
    for k, ck in enumerate(c):
        ck = Fraction(ck).limit_denominator(1000)
        if ck == 0:
            continue
        mono = "" if k == 0 else ("x" if k == 1 else f"x^{{{k}}}")
        mag = abs(ck)
        body = (_show(mag) if k == 0 or mag != 1 else "") + mono
        if not out:
            out = ("-" if ck < 0 else "") + body
        else:
            out += (" - " if ck < 0 else " + ") + body
    return out or "0"


def trapezoid_simpson(seed: int) -> Exercise:
    """Composite trapezoid and Simpson rule for a cubic or quartic, n = 2 or 4."""
    rng = np.random.default_rng(seed)
    while True:
        degree = int(rng.choice([3, 4]))
        c = rng.integers(-2, 3, size=degree + 1).astype(float)
        if not c[-1]:
            c[-1] = float(rng.choice([-1, 1]))
        a = float(rng.integers(-2, 1))
        n = int(rng.choice([2, 4]))
        coeffs = [int(v) for v in c]
        if (np.count_nonzero(c) >= 2) and not _published_poly(coeffs, a, a + n):
            break

    def f(t):
        return sum(ck * np.asarray(t, dtype=float) ** k for k, ck in enumerate(c))

    b = a + n  # h = 1
    xs = np.linspace(a, b, n + 1)
    T = qd.composite_trapezoid(f, a, b, n)
    S = qd.composite_simpson(f, a, b, n)
    exact = sum(
        Fraction(int(ck))
        * (Fraction(int(b)) ** (k + 1) - Fraction(int(a)) ** (k + 1))
        / (k + 1)
        for k, ck in enumerate(c)
    )
    fx = [_frac(v) for v in f(xs)]
    inner = "f_1 + f_2 + f_3" if n == 4 else "f_1"
    simpson_sum = "f_0 + 4 f_1 + 2 f_2 + 4 f_3 + f_4" if n == 4 else "f_0 + 4 f_1 + f_2"
    last = f"f_{n}"
    simpson_exact = (
        "Simpson is exact for cubics, so here it gives the exact integral."
        if degree == 3
        else "Simpson is exact only up to degree 3; for this quartic it misses "
        f"by $I - S$ = {_show(exact - _frac(S))}, which is "
        "$-(b - a)\\,h^4 f^{(4)}/180$ with the constant "
        f"$f^{{(4)}} = {_show(_frac(24 * c[4]))}$."
    )
    return Exercise(
        kind="trapezoid_simpson",
        title="Trapezoid and Simpson rule",
        data={"f": f, "a": a, "b": b, "n": n, "c": tuple(c)},
        question=f"Approximate $\\int_{{{a:g}}}^{{{b:g}}} f(x)\\,dx$ for "
        f"$f(x) = {_poly_tex(c)}$ with the composite trapezoid rule and with "
        f"the composite Simpson rule, both on the {n + 1} nodes "
        f"${', '.join(f'{v:g}' for v in xs)}$. Also compute the exact integral.",
        fields=(
            Field(
                "T",
                "trapezoid",
                _frac(T),
                mistakes=((sum(fx), "The two end points get the weight h/2, not h."),),
            ),
            Field(
                "S",
                "Simpson",
                _frac(S),
                mistakes=(
                    (
                        3 * _frac(S),
                        "Simpson's weights carry a factor h/3.",
                    ),
                ),
            ),
            Field(
                "I",
                "exact integral",
                exact,
                mistakes=(
                    (
                        _frac(S),
                        "That is the Simpson value; it is exact only up to degree 3.",
                    ),
                ),
            ),
        ),
        steps=(
            f"Function values: f = {_vec(f(xs))}, h = 1.",
            f"Trapezoid: $h\\,(f_0/2 + {inner} + {last}/2)$ = {_show(_frac(T))}.",
            f"Simpson: $\\frac{{h}}{{3}}\\,({simpson_sum})$ = {_show(_frac(S))}.",
            f"Exact: integrate term by term, I = {_show(exact)}. {simpson_exact}",
        ),
        seed=seed,
    )


def _polynomial(rng: np.random.Generator, degree: int):
    c = rng.integers(-2, 3, size=degree + 1).astype(float)
    if not c[-1]:
        c[-1] = 1.0

    def f(t):
        return sum(ck * np.asarray(t, dtype=float) ** k for k, ck in enumerate(c))

    return c, f, _poly_tex(c)


def romberg_step(seed: int) -> Exercise:
    """Two trapezoid sums and one Richardson extrapolation (Romberg)."""
    rng = np.random.default_rng(seed)
    _, f, text = _polynomial(rng, 4)
    a = float(rng.integers(-1, 1))
    b = a + 2.0
    R = qd.romberg(f, a, b, 2)
    T0, T1, R11 = _frac(R[0, 0]), _frac(R[1, 0]), _frac(R[1, 1])
    return Exercise(
        kind="romberg_step",
        title="One Romberg step",
        data={"f": f, "a": a, "b": b},
        question=f"For $\\int_{{{a:g}}}^{{{b:g}}} f(x)\\,dx$ with $f(x) = {text}$ "
        f"compute the trapezoid sums $T(h)$ with $h = 2$ (one interval) and "
        "$T(h/2)$, and the extrapolated value $R_{11} = T(h/2) + "
        "(T(h/2) - T(h)) / 3$.",
        fields=(
            Field("T0", "T(h)", T0),
            Field(
                "T1",
                "T(h/2)",
                T1,
                mistakes=((2 * T1 - T0 / 2, "T(h/2) = T(h)/2 + (h/2) f(midpoint)."),),
            ),
            Field(
                "R11",
                "R₁₁",
                R11,
                mistakes=(
                    (
                        T1 + (T1 - T0) / 4,
                        "The trapezoid error is a series in h², so halving h divides "
                        "it by 4: divide by 4 − 1 = 3.",
                    ),
                ),
            ),
        ),
        steps=(
            f"T(h) = h/2 (f({a:g}) + f({b:g})) = {_show(T0)}.",
            f"T(h/2) = T(h)/2 + (h/2) f({a + 1:g}) = {_show(T1)}.",
            f"R₁₁ = T(h/2) + (T(h/2) − T(h)) / (4 − 1) = {_show(R11)}: this is "
            "Simpson's rule, exact for cubics but not for this quartic.",
        ),
        seed=seed,
    )


def gauss_two_point(seed: int) -> Exercise:
    """Two-point Gauss-Legendre rule on an interval [a, b]."""
    rng = np.random.default_rng(seed)
    while True:
        c, f, text = _polynomial(rng, 3)
        a = float(rng.integers(-2, 1))
        b = a + float(rng.choice([2, 4]))
        if not _published_poly([int(v) for v in c], a, b):
            break
    Q = _frac(qd.gauss_quad(f, a, b, 2))
    half = Fraction(int(b - a), 2)
    mid = Fraction(int(a + b), 2)
    # x = m + half ξ without '0 +' and '1 ξ': 'x = 2ξ', 'x = -1 + ξ'
    scaled = "ξ" if half == 1 else f"{_show(half)}ξ"
    if mid == 0:
        mapping = f"Map: x = {scaled}, nodes x = ∓{_show(half)}/√3."
    else:
        m = _show(mid)
        mapping = f"Map: x = {m} + {scaled}, nodes x = {m} ∓ {_show(half)}/√3."
    return Exercise(
        kind="gauss_two_point",
        title="Two-point Gauss–Legendre",
        data={"f": f, "a": a, "b": b, "c": tuple(c)},
        question=f"Approximate $\\int_{{{a:g}}}^{{{b:g}}} f(x)\\,dx$ for "
        f"$f(x) = {text}$ with the two-point Gauss–Legendre rule (nodes "
        f"$\\pm 1/\\sqrt{{3}}$ on $[-1, 1]$, weights 1). Also give the highest "
        "polynomial degree it integrates exactly.",
        fields=(
            Field(
                "Q",
                "Gauss value",
                Q,
                mistakes=(
                    (
                        Q / half,
                        f"Map [−1, 1] to [{a:g}, {b:g}]: x = m + (b−a)/2 · ξ, and "
                        f"multiply the sum by (b − a)/2 = {_show(half)}.",
                    ),
                ),
            ),
            Field(
                "degree",
                "exact up to degree",
                Fraction(3),
                mistakes=(
                    (
                        Fraction(1),
                        "n Gauss nodes integrate polynomials of degree 2n − 1 exactly.",
                    ),
                    (
                        Fraction(2),
                        "n Gauss nodes integrate polynomials of degree 2n − 1 exactly.",
                    ),
                ),
            ),
        ),
        steps=(
            mapping,
            f"Q = {_show(half)} (f(x₁) + f(x₂)) = {_show(Q)}.",
            "Two nodes and two weights give 4 free parameters: degree 2 · 2 − 1 = 3 "
            "is exact, so Q is the exact integral of this cubic.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Chapter 5: Ordinary differential equations
# --------------------------------------------------------------------------


def _rhs(lam: float, g: float) -> str:
    """lam y + g t in LaTeX, without zero terms, factors 1 and doubled signs."""

    def term(c: float, var: str) -> str:
        return var if c == 1 else f"-{var}" if c == -1 else f"{c:g}\\,{var}"

    if g == 0:
        return term(lam, "y")
    return f"{term(lam, 'y')} {'-' if g < 0 else '+'} {term(abs(g), 't')}"


def ode_one_step(seed: int) -> Exercise:
    """One explicit Euler and one Heun step."""
    rng = np.random.default_rng(seed)
    while True:
        lam = float(rng.choice([-2.0, -1.0, 1.0, 2.0]))
        g = float(rng.integers(-2, 3))
        y0 = float(rng.integers(-2, 4))
        dt = float(rng.choice([0.5, 0.25]))
        # k1 = 0 (y0 = 0) makes the predictor mistake the answer and the
        # Euler step trivial; k2 = k1 makes Heun's step Euler's
        k1 = lam * y0
        if k1 != 0 and lam * dt * k1 + g * dt != 0:
            break

    def f(t, y):
        return lam * y + g * t

    euler = ode.explicit_rk(ode.EULER)(f, 0.0, np.array([y0]), dt)[0]
    heun = ode.explicit_rk(ode.HEUN)(f, 0.0, np.array([y0]), dt)[0]
    k1 = f(0.0, y0)
    k2 = f(dt, y0 + dt * k1)
    return Exercise(
        kind="ode_one_step",
        title="One step of Euler and Heun",
        data={
            "lam": Fraction(lam),
            "g": Fraction(g),
            "y0": Fraction(y0),
            "dt": Fraction(dt),
        },
        question=f"For $y' = {_rhs(lam, g)}$, $y(0) = {y0:g}$, compute "
        f"$y_1 \\approx y({dt:g})$ with one explicit Euler step and with one "
        f"Heun step, step size $\\delta t = {dt:g}$.",
        fields=(
            Field("euler", "Euler y₁", _frac(euler)),
            Field(
                "heun",
                "Heun y₁",
                _frac(heun),
                mistakes=(
                    (
                        y0 + dt / 2 * (k1 + f(dt, y0)),
                        "T₂ is evaluated at the Euler predictor y₀ + δt T₁, not at y₀.",
                    ),
                    (euler, "That is the Euler value; Heun averages T₁ and T₂."),
                ),
            ),
        ),
        steps=(
            f"T₁ = f(0, y₀) = {_show(_frac(k1))}.",
            f"Euler: y₁ = y₀ + δt T₁ = {_show(_frac(euler))}.",
            f"Heun: T₂ = f(δt, y₀ + δt T₁) = {_show(_frac(k2))}, "
            f"y₁ = y₀ + δt/2 (T₁ + T₂) = {_show(_frac(heun))}.",
        ),
        seed=seed,
    )


def ab2_step(seed: int) -> Exercise:
    """One Adams-Bashforth-2 step from two known values."""
    rng = np.random.default_rng(seed)
    dt = 0.5
    while True:
        lam = float(rng.choice([-2.0, -1.0, 1.0]))
        g = float(rng.integers(-2, 3))
        y0 = float(rng.integers(-2, 4))

        def f(t, y, lam=lam, g=g):
            return lam * y + g * t

        _, Y = ode.adams_bashforth2(f, (0.0, 2 * dt), [y0], dt)
        y1, y2 = Y[1, 0], Y[2, 0]
        f0, f1 = f(0.0, y0), f(dt, y1)
        # f0 = f1: AB2 equals the average and the swapped weights (and with
        # y0 = g = 0 every value is 0); redraw
        if f0 != f1:
            break
    return Exercise(
        kind="ab2_step",
        title="One Adams–Bashforth step",
        data={
            "lam": Fraction(lam),
            "g": Fraction(g),
            "y0": Fraction(y0),
            "dt": Fraction(dt),
            "y1": _frac(y1),
        },
        question=f"For $y' = {_rhs(lam, g)}$ with step $\\delta t = {dt:g}$ "
        f"you know $y_0 = {y0:g}$ at $t = 0$ and $y_1 = {_show(_frac(y1))}$ at "
        f"$t = {dt:g}$. Compute $y_2$ with the two-step Adams–Bashforth method "
        "$y_2 = y_1 + \\tfrac{\\delta t}{2}(3 f_1 - f_0)$.",
        fields=(
            Field(
                "y2",
                "y₂",
                _frac(y2),
                mistakes=(
                    (
                        y1 + dt / 2 * (f1 + f0),
                        "AB2 extrapolates the slope: 3 f₁ − f₀, not the average "
                        "f₁ + f₀.",
                    ),
                    (
                        y1 + dt / 2 * (3 * f0 - f1),
                        "The weight 3 belongs to the newest slope f₁.",
                    ),
                ),
            ),
        ),
        steps=(
            f"f₀ = f(0, y₀) = {_show(_frac(f0))}, f₁ = f({dt:g}, y₁) = "
            f"{_show(_frac(f1))}.",
            f"y₂ = y₁ + δt/2 (3 f₁ − f₀) = {_show(_frac(y2))}. One new evaluation "
            "of f per step: f₀ is reused from before.",
        ),
        seed=seed,
    )


def heun_stability(seed: int) -> Exercise:
    """Heun's stability function at z = lambda dt: stable or not?"""
    rng = np.random.default_rng(seed)
    lam = float(rng.choice([-1.0, -2.0, -4.0, -8.0]))
    dt = float(rng.choice([0.125, 0.25, 0.5, 0.75]))
    z = lam * dt
    R = float(np.real(ode.stability_function(ode.HEUN, z)))
    stable = "yes" if abs(R) <= 1 else "no"
    return Exercise(
        kind="heun_stability",
        title="Stability of Heun's method",
        data={"lam": Fraction(lam), "dt": Fraction(dt)},
        question=f"Heun's method is applied to $y' = {lam:g}\\,y$ with step "
        f"$\\delta t = {dt:g}$. Compute $R(z)$ at $z = \\lambda\\,\\delta t$ "
        "(one step multiplies $y$ by $R(z)$) and decide whether the method is "
        "stable for this step (yes or no).",
        fields=(
            Field(
                "R",
                "R(z)",
                _frac(R),
                mistakes=(
                    (1 + z, "That is Euler's R(z) = 1 + z; Heun adds the term z²/2."),
                    (1 + z + z * z, "The quadratic term of Heun is z²/2."),
                ),
            ),
            Field(
                "stable",
                "stable? (yes/no)",
                stable,
                "choice",
                mistakes=(
                    ("no" if stable == "yes" else "yes", "Stable means |R(z)| ≤ 1."),
                ),
                options=("yes", "no"),
            ),
        ),
        steps=(
            f"z = λ δt = {z:g}.",
            f"R(z) = 1 + z + z²/2 = {_show(_frac(R))}.",
            f"|R(z)| {'≤' if stable == 'yes' else '>'} 1, so "
            f"{'stable' if stable == 'yes' else 'unstable'}. On the real axis "
            "Heun is stable for −2 ≤ z ≤ 0.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    3: {
        "trapezoid and Simpson": trapezoid_simpson,
        "one Romberg step": romberg_step,
        "two-point Gauss–Legendre": gauss_two_point,
    },
    5: {
        "one Euler and Heun step": ode_one_step,
        "one Adams–Bashforth step": ab2_step,
        "stability of Heun's method": heun_stability,
    },
}
