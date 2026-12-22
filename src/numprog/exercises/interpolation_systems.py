"""Practice exercises for chapters 2 and 4: interpolation, least squares,
the DFT, and direct solvers.

Split off from foundations (chapters 1, 3 and 5) to keep both modules
short. Every generator takes a seed and returns an Exercise; GENERATORS maps
each chapter to its exercises in display order (see numprog.exercises).
"""

import hashlib
import math
from collections.abc import Callable
from fractions import Fraction
from itertools import combinations

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _mat,
    _pr,
    _shift,
    _show,
    _vec,
)
from numprog.part1.ch02_interpolation import fourier as ft
from numprog.part1.ch02_interpolation import interpolation as ip
from numprog.part1.ch02_interpolation import least_squares as ls
from numprog.part1.ch04_direct_solvers import linear_direct as la

# --------------------------------------------------------------------------
# Chapter 2: Interpolation, least squares, FFT
# --------------------------------------------------------------------------


# Point sets and vectors that appear in exercises elsewhere. Only
# SHA-256 digests (first 16 hex digits) are stored; a generator that draws
# one of them, or three or more of its points, draws again.
_PUBLISHED = frozenset(
    {
        "15e9ee1f99585638",
        "302818283ec7781d",
        "40f4b920631613a3",
        "43eadac8a2737279",
        "474449dbcd21b892",
        "4f14bbb8671fc61f",
        "5042376f1479888d",
        "550865ad53a87024",
        "620e849421bc2d12",
        "65d6a00c6c1f1215",
        "6c4d96bb471e5971",
        "6d558454dd10b501",
        "6d929db2b4904531",
        "84a8b07eccff1215",
        "8b601ef509bb0071",
        "8dfd1021e2cb83a4",
        "8f980c601e5d0d23",
        "adf08e75de0db667",
        "b35e4316e0ebc4b3",
        "b8be0bbd45bed774",
        "ba2569a5dc34b0f0",
        "c0f80e0af46a5353",
        "c619ec3127760296",
        "d36b654df2ee3492",
        "d6799ac5517241ec",
        "da3d968697906e93",
        "dc0e274b174c0075",
        "dd7c1e732a05867c",
        "e40d97ca3de59d42",
        "e5b491f50047aa71",
        "ee338df17e505414",
        "f237eaccd78669e4",
        "f607b1e5105afc2f",
        "fe9ff88a49e7b132",
    }
)


_SUB = "₀₁₂₃₄₅₆₇₈₉"  # subscript digits for labels (plain text, not TeX)


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _published_points(x, y) -> bool:
    """True if three or more of the points (x_i, y_i) form one of those sets."""
    pts = sorted((Fraction(a), Fraction(b)) for a, b in zip(x, y, strict=True))
    return any(
        _digest("P:" + ";".join(f"{a},{b}" for a, b in sub)) in _PUBLISHED
        for k in range(3, len(pts) + 1)
        for sub in combinations(pts, k)
    )


def _published_vector(v) -> bool:
    return _digest("V:" + ",".join(str(Fraction(c)) for c in v)) in _PUBLISHED


def _nodes_values(rng: np.random.Generator, n: int = 4):
    x = np.sort(rng.choice(np.arange(-3, 5), size=n, replace=False)).astype(float)
    y = rng.integers(-5, 6, size=n).astype(float)
    candidates = [v for v in range(-3, 6) if v not in x]
    xs = float(rng.choice(candidates))
    return x, y, xs


def _divided_differences_neighbour(x, y) -> list[Fraction]:
    """Divided differences with the wrong denominator x_(i+1) - x_i."""
    col = [Fraction(int(v)) for v in y]
    top = [col[0]]
    for _ in range(1, len(x)):
        col = [
            (col[i + 1] - col[i]) / Fraction(int(x[i + 1] - x[i]))
            for i in range(len(col) - 1)
        ]
        top.append(col[0])
    return top


def _small(values, den: int = 60, size: int = 100) -> bool:
    """All values are fractions with denominator <= den and modulus <= size."""
    fracs = [_frac(v) for v in values]
    return all(f.denominator <= den and abs(f) <= size for f in fracs)


def _points(x, y) -> str:
    """The points (x_i, y_i) as '$(-1, 2)$, $(0, 3)$, ...'."""
    return ", ".join(f"$({a:g}, {b:g})$" for a, b in zip(x, y, strict=True))


def newton_scheme(seed: int) -> Exercise:
    """Divided-difference table, Newton coefficients and p(x*)."""
    rng = np.random.default_rng(seed)
    while True:  # small denominators, and not every answer 0
        x, y, xs = _nodes_values(rng)
        c = ip.divided_differences(x, y)
        value = float(ip.newton_eval(x, c, xs))
        if _small([*c, value]) and any(_frac(v) for v in (*c, value)):
            break
    table = [
        [
            ip.divided_differences(x[i : i + k + 1], y[i : i + k + 1])[-1]
            for i in range(4 - k)
        ]
        for k in range(4)
    ]
    w = [_shift("x", v) for v in x[:3]]
    steps = [
        f"Order 0: f[x_i] = y_i = {_vec(y)}.",
        *(
            f"Order {k}: f[x_i, {'' if k == 1 else '…, '}x_(i+{k})] = "
            f"(difference of the two order-{k - 1} entries) / (x_(i+{k}) − x_i) "
            f"= {_vec(table[k])}."
            for k in range(1, 4)
        ),
        f"The Newton coefficients are the top entries: c = {_vec(c)}.",
        f"p(x) = c₀ + c₁{w[0]} + c₂{w[0]}{w[1]} + "
        f"c₃{w[0]}{w[1]}{w[2]}; at x* = {xs:g}: "
        f"p(x*) = {_show(_frac(value))} (Horner from the inside out).",
    ]
    wrong = _divided_differences_neighbour(x, y)
    hint = (
        "In order k divide by x_(i+k) − x_i, the outermost nodes, not by the "
        "spacing of neighbouring nodes."
    )
    return Exercise(
        kind="newton_scheme",
        title="Newton form via divided differences",
        data={"x": x, "y": y, "xs": xs},
        question=f"Interpolate the points {_points(x, y)} with the Newton form "
        f"$p(x) = c_0 + c_1 (x - x_0) + c_2 (x - x_0)(x - x_1) + c_3 (x - x_0)"
        f"(x - x_1)(x - x_2)$. Give the coefficients and $p({xs:g})$.",
        fields=(
            *(
                Field(f"c{k}", f"c{_SUB[k]}", _frac(c[k]), mistakes=((wrong[k], hint),))
                for k in range(4)
            ),
            Field("p", f"p({xs:g})", _frac(value)),
        ),
        steps=tuple(steps),
        seed=seed,
    )


def neville_scheme(seed: int) -> Exercise:
    """Aitken-Neville scheme at one point."""
    rng = np.random.default_rng(seed)
    while True:  # small denominators, and not every answer 0
        x, y, xs = _nodes_values(rng)
        # the library stores P_{i,k} by the last node: T[i + k, k] here
        T = ip.aitken_neville(x, y, xs)
        entries = [T[i, k] for k in range(4) for i in range(k, 4)]
        answers = [T[i, 1] for i in range(1, 4)] + [T[3, 3]]
        if _small(entries) and any(_frac(v) for v in answers):
            break
    steps = [
        f"Column 0: P_i,0 = y_i = {_vec(T[:, 0])}.",
        *(
            f"Column {k}: P_i,{k} = ((x* − x_i) P_(i+1),{k - 1} − (x* − x_(i+{k})) "
            f"P_i,{k - 1}) / (x_(i+{k}) − x_i) for i = 0, …, {3 - k}: "
            f"{_vec(T[k:, k])}."
            for k in range(1, 4)
        ),
        f"The last entry P_0,3 is the value of the interpolation polynomial: "
        f"p({xs:g}) = {_show(_frac(T[3, 3]))}.",
    ]
    return Exercise(
        kind="neville_scheme",
        title="Aitken–Neville scheme",
        data={"x": x, "y": y, "xs": xs},
        question=f"Evaluate the interpolation polynomial through {_points(x, y)} "
        f"at $x^* = {xs:g}$ with the Aitken–Neville scheme, where $P_{{i,k}}$ is "
        f"the value at $x^*$ of the polynomial through $x_i, \\dots, x_{{i+k}}$. "
        "Give column 1, the values $P_{0,1}, P_{1,1}, P_{2,1}$ of the three "
        "lines through neighbouring nodes, and the final value.",
        fields=(
            *(
                Field(
                    f"P{i + 1}1",
                    f"P{_SUB[i]},₁ (line through x{_SUB[i]}, x{_SUB[i + 1]})",
                    _frac(T[i + 1, 1]),
                )
                for i in range(3)
            ),
            Field("p", f"p({xs:g})", _frac(T[3, 3])),
        ),
        steps=tuple(steps),
        seed=seed,
    )


def lagrange_basis(seed: int) -> Exercise:
    """Value of one Lagrange basis polynomial."""
    rng = np.random.default_rng(seed)
    x, _, xs = _nodes_values(rng, n=int(rng.integers(3, 5)))
    j = int(rng.integers(len(x)))
    e = np.zeros(len(x))
    e[j] = 1.0
    value = float(ip.lagrange_eval(x, e, xs))
    factors = " · ".join(
        f"({xs:g} − {_pr(x[m])})/({x[j]:g} − {_pr(x[m])})"
        for m in range(len(x))
        if m != j
    )
    numerator = math.prod(Fraction(int(xs - x[m])) for m in range(len(x)) if m != j)
    return Exercise(
        kind="lagrange_basis",
        title="Lagrange basis polynomial",
        data={"x": x, "j": j, "xs": xs},
        question=f"For the nodes ${', '.join(f'{v:g}' for v in x)}$ compute "
        f"$L_{j}({xs:g})$, the Lagrange basis polynomial that is 1 at "
        f"$x_{j} = {x[j]:g}$ and 0 at the other nodes.",
        fields=(
            Field(
                "L",
                f"L{_SUB[j]}({xs:g})",
                _frac(value),
                mistakes=(
                    (
                        numerator,
                        f"Divide by the same product at the node x_{j}: "
                        f"∏ (x_{j} − x_m), so that L_{j}(x_{j}) = 1.",
                    ),
                ),
            ),
        ),
        steps=(
            f"L_{j}(x) = ∏ over m ≠ {j} of (x − x_m) / (x_{j} − x_m).",
            f"At x = {xs:g}: {factors} = {_show(_frac(value))}.",
        ),
        seed=seed,
    )


def hermite_scheme(seed: int) -> Exercise:
    """Hermite interpolation: divided differences on repeated nodes."""
    rng = np.random.default_rng(seed)
    while True:  # all four data 0 would make every answer 0
        x0 = int(rng.integers(-2, 2))
        x1 = x0 + int(rng.choice([1, 2]))
        f0, f1 = (int(v) for v in rng.integers(-4, 5, size=2))
        d0, d1 = (int(v) for v in rng.integers(-3, 4, size=2))
        if any((f0, f1, d0, d1)):
            break
    z, c = ip.hermite_interp([x0, x1], [[f0, d0], [f1, d1]])
    xs = float(x0 + x1) / 2
    value = float(ip.hermite_eval(z, c, xs))
    secant = Fraction(f1 - f0, x1 - x0)
    w0, w1 = _shift("x", x0, "-"), _shift("x", x1, "-")
    return Exercise(
        kind="hermite_scheme",
        title="Hermite interpolation",
        data={"x": (x0, x1), "f": (f0, f1), "d": (d0, d1), "xs": xs},
        question=f"Find the cubic $p$ with $p({x0}) = {f0}$, $p'({x0}) = {d0}$, "
        f"$p({x1}) = {f1}$, $p'({x1}) = {d1}$ in Newton form on the repeated "
        f"nodes ${x0}, {x0}, {x1}, {x1}$: $p(x) = c_0 + c_1 {w0} + c_2 "
        f"{w0}^2 + c_3 {w0}^2 {w1}$. Give the coefficients "
        f"and $p({xs:g})$.",
        fields=(
            Field("c0", "c₀", _frac(c[0])),
            Field(
                "c1",
                "c₁",
                _frac(c[1]),
                mistakes=(
                    (
                        secant,
                        "On a repeated node the divided difference f[x₀, x₀] is the "
                        "derivative f'(x₀), not a secant slope.",
                    ),
                ),
            ),
            Field("c2", "c₂", _frac(c[2])),
            Field("c3", "c₃", _frac(c[3])),
            Field("p", f"p({xs:g})", _frac(value)),
        ),
        steps=(
            f"Order 0: f[z_i] = ({f0}, {f0}, {f1}, {f1}).",
            f"Order 1: f[{x0}, {x0}] = p'({x0}) = {d0}, f[{x0}, {x1}] = "
            f"({f1} − {_pr(f0)}) / ({x1} − {_pr(x0)}) = {_show(secant)}, "
            f"f[{x1}, {x1}] = {d1}.",
            "Orders 2 and 3: the usual recursion, dividing by the distance of the "
            f"outermost nodes. Top entries: c = {_vec(c)}.",
            f"p({xs:g}) = {_show(_frac(value))}.",
        ),
        seed=seed,
    )


def spline_moments(seed: int) -> Exercise:
    """Second derivatives of a natural cubic spline on 4 equidistant nodes."""
    rng = np.random.default_rng(seed)
    x = np.arange(4.0)
    while True:  # data on a line give M = 0: nothing to compute
        y = rng.integers(-4, 5, size=4).astype(float)
        r = 6 * (y[2:] - 2 * y[1:-1] + y[:-2])
        if r.any():
            break
    s = ip.natural_cubic_spline(x, y)
    M = s(x, derivative=2)
    return Exercise(
        kind="spline_moments",
        title="Natural cubic spline: moments",
        data={"y": y},
        question=f"A natural cubic spline interpolates $y = {_vec(y)}$ at the "
        "nodes $0, 1, 2, 3$ ($h = 1$, $M_0 = M_3 = 0$). Compute the moments "
        "$M_1 = s''(1)$ and $M_2 = s''(2)$.",
        fields=tuple(
            Field(
                f"M{i}",
                f"M{'₁₂'[i - 1]}",
                _frac(M[i]),
                mistakes=(
                    (
                        _frac(M[i]) / 6,
                        "The right-hand side is 6 (y_(i+1) − 2 y_i + y_(i−1)) / h²: "
                        "the factor 6 is missing.",
                    ),
                ),
            )
            for i in (1, 2)
        ),
        steps=(
            "Continuity of s' at the inner nodes gives, for h = 1: "
            "M_(i−1) + 4 M_i + M_(i+1) = 6 (y_(i+1) − 2 y_i + y_(i−1)).",
            f"Right-hand sides: {_vec(r)}.",
            f"With M₀ = M₃ = 0: 4 M₁ + M₂ = {_show(_frac(r[0]))} and "
            f"M₁ + 4 M₂ = {_show(_frac(r[1]))}.",
            f"Solve the 2 × 2 system: M₁ = {_show(_frac(M[1]))}, "
            f"M₂ = {_show(_frac(M[2]))}.",
        ),
        seed=seed,
    )


def _solve_exact(A: list[list[Fraction]], r: list[Fraction]) -> list[Fraction]:
    """Solve a small nonsingular system exactly (Gauss with row swaps)."""
    n = len(r)
    M = [
        [Fraction(v) for v in row] + [Fraction(rhs)]
        for row, rhs in zip(A, r, strict=True)
    ]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            M[i] = [a - factor * b for a, b in zip(M[i], M[k], strict=True)]
    x = [Fraction(0)] * n
    for k in reversed(range(n)):
        x[k] = (M[k][n] - sum(M[k][j] * x[j] for j in range(k + 1, n))) / M[k][k]
    return x


def clamped_spline_exercise(seed: int) -> Exercise:
    """The 3 x 3 moment system of a clamped cubic spline on 3 nodes."""
    rng = np.random.default_rng(seed)
    while True:  # r = 0 (a line with matching end slopes) makes every answer 0
        while True:
            h0, h1 = (int(h) for h in rng.choice([1, 2], size=2))
            x0 = int(rng.integers(-2, 2))
            x = [x0, x0 + h0, x0 + h0 + h1]
            y = [int(v) for v in rng.integers(-4, 5, size=3)]
            if not _published_points(x, y):
                break
        a, b = (int(v) for v in rng.integers(-3, 4, size=2))
        d0, d1 = Fraction(y[1] - y[0], h0), Fraction(y[2] - y[1], h1)
        r = [6 * (d0 - a), 6 * (d1 - d0), 6 * (b - d1)]
        if any(r):
            break
    A = [[2 * h0, h0, 0], [h0, 2 * (h0 + h1), h1], [0, h1, 2 * h1]]
    M = _solve_exact(A, r)
    natural_m1 = r[1] / (2 * (h0 + h1))
    six_hint = "The right-hand sides carry a factor 6: did you drop it?"
    return Exercise(
        kind="clamped_spline",
        title="Clamped cubic spline: the moment system",
        data={"x": x, "y": y, "dydx": (a, b)},
        question="A cubic spline interpolates the points "
        + ", ".join(f"$({u}, {v})$" for u, v in zip(x, y, strict=True))
        + f" with clamped ends $s'({x[0]}) = {a}$ and $s'({x[2]}) = {b}$. With "
        "$h_0 = x_1 - x_0$, $h_1 = x_2 - x_1$, the moments $M_i = s''(x_i)$ "
        "satisfy the $3 \\times 3$ system with the rows "
        "$2h_0 M_0 + h_0 M_1 = r_0$, "
        "$h_0 M_0 + 2(h_0 + h_1) M_1 + h_1 M_2 = r_1$, "
        "$h_1 M_1 + 2h_1 M_2 = r_2$. "
        "Give the right-hand side $(r_0, r_1, r_2)$ and solve for $M_0, M_1, M_2$.",
        fields=(
            Field(
                "r",
                "right-hand side (r₀, r₁, r₂)",
                tuple(r),
                "vector",
                mistakes=((tuple(v / 6 for v in r), six_hint),),
            ),
            *(
                Field(
                    f"M{i}",
                    f"M{'₀₁₂'[i]}",
                    M[i],
                    mistakes=(
                        (M[i] / 6, six_hint),
                        *(
                            (
                                (
                                    natural_m1,
                                    "That is the natural spline (M₀ = M₂ = 0); the "
                                    "clamped ends add two equations of their own.",
                                ),
                            )
                            if i == 1
                            else ()
                        ),
                    ),
                )
                for i in range(3)
            ),
        ),
        steps=(
            f"Widths h₀ = {h0}, h₁ = {h1}; slopes of the data "
            f"(y₁ − y₀)/h₀ = {_show(d0)}, (y₂ − y₁)/h₁ = {_show(d1)}.",
            "Rows: 2h₀M₀ + h₀M₁ = 6((y₁ − y₀)/h₀ − s'(x₀)) from the left end, "
            "h₀M₀ + 2(h₀ + h₁)M₁ + h₁M₂ = 6((y₂ − y₁)/h₁ − (y₁ − y₀)/h₀) from "
            "the continuity of s' at x₁, h₁M₁ + 2h₁M₂ = 6(s'(x₂) − (y₂ − y₁)/h₁) "
            "from the right end.",
            f"Matrix {_mat(A)}, right-hand side r = {_vec(r)}.",
            f"Solve: M = {_vec(M)}.",
        ),
        seed=seed,
    )


def line_fit(seed: int) -> Exercise:
    """Least-squares line through 5 points via the normal equations."""
    rng = np.random.default_rng(seed)
    while True:  # a = b = 0 would be a fit with nothing to compute
        x = np.arange(5.0) + float(rng.integers(-2, 2))
        y = rng.integers(-3, 7, size=5).astype(float)
        A = np.column_stack([np.ones(5), x])
        a, b = ls.lstsq_normal(A, y)
        if _frac(a) or _frac(b):
            break
    AtA, Aty = A.T @ A, A.T @ y
    return Exercise(
        kind="line_fit",
        title="Least squares: fit a line",
        data={"x": x, "y": y},
        question="Fit $y \\approx a + b x$ to the points "
        + ", ".join(f"$({u:g}, {v:g})$" for u, v in zip(x, y, strict=True))
        + " by least squares (normal equations).",
        fields=(
            Field(
                "a",
                "a (intercept)",
                _frac(a),
                mistakes=((_frac(b), "Swapped? a is the intercept, b the slope."),),
            ),
            Field(
                "b",
                "b (slope)",
                _frac(b),
                mistakes=((_frac(a), "Swapped? a is the intercept, b the slope."),),
            ),
        ),
        steps=(
            "A has the rows (1, x_i); the normal equations are AᵀA (a, b)ᵀ = Aᵀy.",
            f"AᵀA = {_mat(AtA)} (n, Σx; Σx, Σx²), Aᵀy = {_vec(Aty)} (Σy, Σxy).",
            f"Solve the 2 × 2 system: a = {_show(_frac(a))}, b = {_show(_frac(b))}.",
        ),
        seed=seed,
    )


def quadratic_fit(seed: int) -> Exercise:
    """Least-squares parabola through 5 symmetric points (normal equations)."""
    rng = np.random.default_rng(seed)
    x = np.arange(-2.0, 3.0)
    y = rng.integers(-3, 6, size=5).astype(float)
    A = np.column_stack([np.ones(5), x, x**2])
    a, b, c = ls.lstsq_normal(A, y)
    AtA, Aty = A.T @ A, A.T @ y
    return Exercise(
        kind="quadratic_fit",
        title="Least squares: fit a parabola",
        question="Fit $y \\approx a + b x + c x^2$ to the points "
        + ", ".join(f"$({u:g}, {v:g})$" for u, v in zip(x, y, strict=True))
        + " by least squares (normal equations).",
        fields=(
            Field(
                "a",
                "a",
                _frac(a),
                mistakes=(
                    (
                        _frac(np.mean(y)),
                        "a is the mean of y only if c = 0: the columns 1 and x² are "
                        "not orthogonal (Σx² ≠ 0).",
                    ),
                ),
            ),
            Field("b", "b", _frac(b)),
            Field("c", "c", _frac(c)),
        ),
        steps=(
            "A has the rows (1, x_i, x_i²); the normal equations are "
            "AᵀA (a, b, c)ᵀ = Aᵀy.",
            f"AᵀA = {_mat(AtA)}, Aᵀy = {_vec(Aty)}. Σx = Σx³ = 0 because the "
            "x values are symmetric.",
            f"So b = Σxy / Σx² = {_show(_frac(b))}, and a, c solve the 2 × 2 "
            f"system of the other two rows: a = {_show(_frac(a))}, "
            f"c = {_show(_frac(c))}.",
        ),
        seed=seed,
    )


# integer vectors with an integer Euclidean norm
_NORM_VECTORS = (
    (3, 4),
    (5, 12),
    (8, 15),
    (1, 2, 2),
    (2, 3, 6),
    (1, 4, 8),
    (4, 4, 7),
    (2, 6, 9),
    (6, 6, 7),
)


def householder_exercise(seed: int) -> Exercise:
    """The Householder vector that maps a 2- or 3-vector onto a multiple of e1."""
    rng = np.random.default_rng(seed)
    base = _NORM_VECTORS[int(rng.integers(len(_NORM_VECTORS)))]
    x = [int(v) * int(rng.choice([-1, 1])) for v in rng.permutation(base)]
    norm = math.isqrt(sum(v * v for v in x))
    sign = 1 if x[0] > 0 else -1
    alpha = Fraction(-sign * norm)
    v = (x[0] - alpha, *x[1:])
    vtv = sum(Fraction(c) ** 2 for c in v)
    beta = 2 / vtv
    cancel = (
        "Choose α with the sign opposite to x₁, so that x₁ − α adds two numbers "
        "of the same sign (no cancellation)."
    )
    return Exercise(
        kind="householder",
        title="A Householder reflection",
        data={"x": x},
        question=f"Find the Householder reflection $H = I - \\beta v v^T$ with "
        f"$H x = \\alpha e_1$ for $x = {_vec(x)}^T$. Use the stable sign "
        "$\\alpha = -\\operatorname{sign}(x_1) \\lVert x \\rVert_2$ and the "
        "unnormalised $v = x - \\alpha e_1$. Give $\\alpha$, $v$ and "
        "$\\beta = 2 / v^T v$.",
        fields=(
            Field("alpha", "α", alpha, mistakes=((-alpha, cancel),)),
            Field(
                "v",
                "v",
                v,
                "vector",
                mistakes=(((x[0] + alpha, *x[1:]), cancel),),
            ),
            Field(
                "beta",
                "β",
                beta,
                mistakes=(
                    (1 / vtv, "H = I − 2 v vᵀ / (vᵀv): the factor 2 is missing."),
                ),
            ),
        ),
        steps=(
            f"‖x‖₂ = √{sum(c * c for c in x)} = {norm}; x₁ = {x[0]} is "
            f"{'positive' if sign > 0 else 'negative'}, so α = {_show(alpha)}.",
            f"v = x − α e₁ changes only the first entry: {x[0]} − ({_show(alpha)}) "
            f"= {_show(v[0])}, so v = {_vec(v)}.",
            f"vᵀv = {_show(vtv)} = 2‖x‖(‖x‖ + |x₁|), β = 2 / vᵀv = {_show(beta)}.",
            "Check: H x = x − β (vᵀx) v with vᵀx = vᵀv / 2 gives x − v = α e₁. "
            "Householder QR repeats this on each column below the diagonal.",
        ),
        seed=seed,
    )


def dft_length_four(seed: int) -> Exercise:
    """DFT of a length-4 vector by hand."""
    rng = np.random.default_rng(seed)
    while True:  # y = 0 gives Y = 0
        y = rng.integers(-3, 5, size=4).astype(float)
        if y.any():
            break
    Y = ft.fft(y)
    return Exercise(
        kind="dft_length_four",
        title="DFT of length 4",
        data={"y": y},
        question=f"Compute the DFT $Y_k = \\sum_j y_j\\, \\omega^{{jk}}$ with "
        f"$\\omega = e^{{-2\\pi i/4}} = -i$ of $y = {_vec(y)}$ (no factor 1/n). "
        "Write complex results as a + bi.",
        fields=tuple(
            Field(
                f"Y{k}",
                f"Y{_SUB[k]}",
                complex(Y[k]),
                "complex",
                mistakes=(
                    (complex(Y[k]) / 4, "No factor 1/n in the forward DFT here."),
                    (
                        complex(Y[k]).conjugate(),
                        "Sign of the exponent: ω = e^(−2πi/4) = −i, not +i "
                        "(+i belongs to the inverse transform).",
                    ),
                ),
            )
            for k in range(4)
        ),
        steps=(
            "ω = −i, so ω^0 = 1, ω^1 = −i, ω^2 = −1, ω^3 = i.",
            "The Fourier matrix has the rows (1, 1, 1, 1), (1, −i, −1, i), "
            "(1, −1, 1, −1), (1, i, −1, −i).",
            "Butterfly view: E = DFT(y₀, y₂), O = DFT(y₁, y₃), then "
            "Y_k = E_k + ω^k O_k and Y_(k+2) = E_k − ω^k O_k.",
            "Results: "
            + ", ".join(f"Y_{k} = {_show(complex(Y[k]))}" for k in range(4))
            + ".",
        ),
        seed=seed,
    )


def _newton_tex(coefs, factors) -> str:
    """c_0 + c_1 w_1 + ... in TeX without zero terms or unit factors:
    '-4 - (x - x_0) + \\tfrac{1}{2}(x - x_0)(x - x_1)'; '0' if all vanish."""
    out = ""
    for c, w in zip(coefs, factors, strict=True):
        c = Fraction(c)
        if c == 0:
            continue
        m = abs(c)
        if w and m == 1:
            text = w
        elif m.denominator == 1:
            text = f"{m.numerator}{w}"
        else:
            text = rf"\tfrac{{{m.numerator}}}{{{m.denominator}}}{w}"
        if out:
            out += f" {'-' if c < 0 else '+'} {text}"
        else:
            out = f"{'-' if c < 0 else ''}{text}"
    return out or "0"


def newton_add_node(seed: int) -> Exercise:
    """A fourth node for a known Newton form: one new coefficient."""
    rng = np.random.default_rng(seed)
    while True:
        x = [int(v) for v in rng.choice(np.arange(-2, 4), size=4, replace=False)]
        y = [int(v) for v in rng.integers(-4, 5, size=4)]
        if not _published_points(x, y):
            break
    c = [_frac(v) for v in ip.divided_differences(x[:3], y[:3])]
    p2 = c[0] + c[1] * (x[3] - x[0]) + c[2] * (x[3] - x[0]) * (x[3] - x[1])
    w = (x[3] - x[0]) * (x[3] - x[1]) * (x[3] - x[2])
    c3 = (y[3] - p2) / w
    xs = next(v for v in range(-2, 5) if v not in x)
    p3 = (
        c[0]
        + c[1] * (xs - x[0])
        + c[2] * (xs - x[0]) * (xs - x[1])
        + c3 * (xs - x[0]) * (xs - x[1]) * (xs - x[2])
    )
    pts = ", ".join(f"$({a}, {b})$" for a, b in zip(x[:3], y[:3], strict=True))
    return Exercise(
        kind="newton_add_node",
        title="Newton form: add one node",
        data={"x": x, "y": y, "xs": xs},
        question=f"The Newton form through {pts} is $p_2(x) = "
        f"{_newton_tex(c, ['', '(x - x_0)', '(x - x_0)(x - x_1)'])}$ with "
        f"$x_0 = {x[0]}$, $x_1 = {x[1]}$. Add the point $({x[3]}, {y[3]})$ "
        f"without starting over: give the new coefficient $c_3$ and "
        f"$p_3({xs})$.",
        fields=(
            Field(
                "c3",
                "c₃",
                c3,
                mistakes=(
                    (
                        Fraction(y[3]) - p2,
                        "That is the gap y₃ − p₂(x₃); divide it by "
                        "(x₃ − x₀)(x₃ − x₁)(x₃ − x₂).",
                    ),
                ),
            ),
            Field("p", f"p₃({xs})", p3),
        ),
        steps=(
            "The old coefficients stay; the new term is "
            "c₃(x − x₀)(x − x₁)(x − x₂), which vanishes at the old nodes.",
            f"p₂({x[3]}) = {_show(p2)}, so the new term must close the gap "
            f"y₃ − p₂(x₃) = {_show(y[3] - p2)}.",
            f"(x₃ − x₀)(x₃ − x₁)(x₃ − x₂) = {w}, hence c₃ = {_show(c3)} "
            "(the same number as the last divided difference of the triangle).",
            f"p₃({xs}) = {_show(p3)}.",
        ),
        seed=seed,
    )


def error_bound_exercise(seed: int) -> Exercise:
    """|f - p| <= M / (n+1)! |omega(x)| at one point, three nodes."""
    rng = np.random.default_rng(seed)
    x = sorted(int(v) for v in rng.choice(np.arange(-3, 4), size=3, replace=False))
    xs = Fraction(int(rng.integers(2 * x[0] + 1, 2 * x[2])), 2)
    if xs.denominator == 1:  # keep x* off the nodes
        xs += Fraction(1, 2)
    M = int(rng.integers(1, 7))
    omega = (xs - x[0]) * (xs - x[1]) * (xs - x[2])
    bound = Fraction(M, 6) * abs(omega)
    return Exercise(
        kind="error_bound",
        title="Interpolation error bound",
        data={"x": x, "xs": xs, "M": M},
        question=f"$p$ interpolates $f$ at the nodes ${x[0]}, {x[1]}, {x[2]}$ "
        f"and $|f'''| \\le {M}$ on $[{x[0]}, {x[2]}]$. Give the value at "
        f"$x = {_show(xs)}$ of the node polynomial "
        f"$\\omega(x) = (x - x_0)(x - x_1)(x - x_2)$ and the bound for "
        f"$|f({_show(xs)}) - p({_show(xs)})|$.",
        fields=(
            Field("omega", f"ω({_show(xs)})", omega),
            Field(
                "bound",
                "error bound",
                bound,
                mistakes=(
                    (M / 2 * abs(omega), "Three nodes, degree 2: divide by 3! = 6."),
                    (M * abs(omega), "The factorial (n + 1)! = 3! is missing."),
                ),
            ),
        ),
        steps=(
            "f(x) − p(x) = f'''(ξ)/3! · ω(x) for some ξ in the interval.",
            f"ω({_show(xs)}) = ({_show(xs - x[0])})({_show(xs - x[1])})"
            f"({_show(xs - x[2])}) = {_show(omega)}.",
            f"Bound: {M}/6 · |ω| = {_show(bound)}.",
        ),
        seed=seed,
    )


def hermite_cubic_exercise(seed: int) -> Exercise:
    """One cubic from end values and slopes, evaluated inside the interval."""
    rng = np.random.default_rng(seed)
    a = int(rng.integers(-2, 3))
    h = int(rng.choice([1, 2, 4]))
    t = Fraction(int(rng.integers(1, 4)), 4)
    y0, y1 = (int(v) for v in rng.integers(-3, 4, size=2))
    s0, s1 = (int(v) for v in rng.integers(-3, 4, size=2))
    H = [1 - 3 * t**2 + 2 * t**3, t - 2 * t**2 + t**3, 3 * t**2 - 2 * t**3,
         -(t**2) + t**3]  # fmt: skip
    xs = a + t * h
    value = y0 * H[0] + h * s0 * H[1] + y1 * H[2] + h * s1 * H[3]
    no_h = y0 * H[0] + s0 * H[1] + y1 * H[2] + s1 * H[3]
    return Exercise(
        kind="hermite_cubic",
        title="Cubic Hermite piece",
        data={"x": (a, a + h), "y": (y0, y1), "s": (s0, s1), "xs": xs},
        question=f"A cubic $q$ on $[{a}, {a + h}]$ has $q({a}) = {y0}$, "
        f"$q({a + h}) = {y1}$, $q'({a}) = {s0}$, $q'({a + h}) = {s1}$. With "
        f"$h = {a + h} - {_pr(a)} = {h}$, $t = {_shift('x', a, '-')}/h$ and "
        "$H_0 = 1 - 3t^2 + 2t^3$, $H_1 = t - 2t^2 + t^3$, $H_2 = 3t^2 - 2t^3$, "
        f"$H_3 = -t^2 + t^3$, give $t$ for $x = {_show(xs)}$ and $q({_show(xs)})$.",
        fields=(
            Field("t", "t", t),
            Field(
                "q",
                f"q({_show(xs)})",
                value,
                mistakes=(
                    (
                        no_h,
                        f"The slope terms carry the width: h·s·H with h = {h}, "
                        "because d/dx = (1/h) d/dt.",
                    ),
                ),
            ),
        ),
        steps=(
            f"t = {_shift('x', a)}/{h} = {_show(t)}.",
            f"H₀ = {_show(H[0])}, H₁ = {_show(H[1])}, H₂ = {_show(H[2])}, "
            f"H₃ = {_show(H[3])}.",
            f"q = y₀H₀ + h s₀H₁ + y₁H₂ + h s₁H₃ = {_show(value)}.",
        ),
        seed=seed,
    )


def clamped_slopes_exercise(seed: int) -> Exercise:
    """The (4 1; 1 4) slope system of a clamped spline on 4 equidistant nodes."""
    rng = np.random.default_rng(seed)
    while True:  # r = 0 makes every answer 0
        while True:
            h = int(rng.choice([1, 2]))
            x0 = int(rng.integers(-2, 2))
            x = [x0 + k * h for k in range(4)]
            y = [int(v) for v in rng.integers(-4, 5, size=4)]
            if not _published_points(x, y):
                break
        a, b = (int(v) for v in rng.integers(-3, 4, size=2))
        raw = [Fraction(3 * (y[2] - y[0]), h), Fraction(3 * (y[3] - y[1]), h)]
        r = [raw[0] - a, raw[1] - b]
        if any(r):
            break
    s1, s2 = _solve_exact([[4, 1], [1, 4]], r)
    w1, w2 = _solve_exact([[4, 1], [1, 4]], raw)
    ends = "The end slopes are known: move s₀ and s₃ to the right-hand side."
    return Exercise(
        kind="clamped_slopes",
        title="Clamped spline: the slope system",
        data={"x": x, "y": y, "dydx": (a, b)},
        question="A cubic spline interpolates "
        + ", ".join(f"$({u}, {v})$" for u, v in zip(x, y, strict=True))
        + f" with $s'({x[0]}) = {a}$ and $s'({x[3]}) = {b}$. The unknown slopes "
        "$s_1, s_2$ at the interior nodes satisfy "
        "$s_{i-1} + 4 s_i + s_{i+1} = \\frac{3}{h}(y_{i+1} - y_{i-1})$. Give "
        "the right-hand side $(r_1, r_2)$ of the $2 \\times 2$ system "
        "$\\begin{pmatrix} 4 & 1 \\\\ 1 & 4 \\end{pmatrix}"
        "\\begin{pmatrix} s_1 \\\\ s_2 \\end{pmatrix} = r$ and solve it.",
        fields=(
            Field(
                "r",
                "right-hand side (r₁, r₂)",
                tuple(r),
                "vector",
                mistakes=((tuple(raw), ends),),
            ),
            Field("s1", "s₁", s1, mistakes=((w1, ends),)),
            Field("s2", "s₂", s2, mistakes=((w2, ends),)),
        ),
        steps=(
            f"h = {h}; 3/h (y₂ − y₀) = {_show(raw[0])}, "
            f"3/h (y₃ − y₁) = {_show(raw[1])}.",
            f"Subtract the known ends: r = ({_show(raw[0])} − {_pr(a)}, "
            f"{_show(raw[1])} − {_pr(b)}) = {_vec(r)}.",
            f"Solve (det = 15): s₁ = (4r₁ − r₂)/15 = {_show(s1)}, "
            f"s₂ = (4r₂ − r₁)/15 = {_show(s2)}.",
        ),
        seed=seed,
    )


def periodic_slopes_exercise(seed: int) -> Exercise:
    """The cyclic 3 x 3 slope system of a periodic spline."""
    rng = np.random.default_rng(seed)
    while True:
        h = int(rng.choice([1, 2]))
        x0 = int(rng.integers(-2, 2))
        x = [x0 + k * h for k in range(4)]
        y3 = [int(v) for v in rng.integers(-4, 5, size=3)]
        y = [*y3, y3[0]]
        # constant data give s = 0: nothing to compute
        if len(set(y3)) > 1 and not _published_points(x, y):
            break
    r = [Fraction(3 * (y3[(i + 1) % 3] - y3[(i - 1) % 3]), h) for i in range(3)]
    s = _solve_exact([[4, 1, 1], [1, 4, 1], [1, 1, 4]], r)
    flat = _solve_exact([[4, 1, 0], [1, 4, 1], [0, 1, 4]], r)
    wrap = (
        "The system is cyclic: s₀'s left neighbour is s₂ (= s'(x₃ − h)), so "
        "rows 0 and 2 have a 1 in the corner."
    )
    return Exercise(
        kind="periodic_slopes",
        title="Periodic spline: the cyclic slope system",
        data={"x": x, "y": y},
        question="A periodic cubic spline interpolates "
        + ", ".join(f"$({u}, {v})$" for u, v in zip(x, y, strict=True))
        + " (note $y_3 = y_0$, and $s_3 = s_0$). Its slopes satisfy "
        "$s_{i-1} + 4 s_i + s_{i+1} = \\frac{3}{h}(y_{i+1} - y_{i-1})$ for "
        "$i = 0, 1, 2$, with indices taken modulo 3. Give $s_0, s_1, s_2$.",
        fields=tuple(
            Field(f"s{i}", f"s{'₀₁₂'[i]}", s[i], mistakes=((flat[i], wrap),))
            for i in range(3)
        ),
        steps=(
            "Indices wrap around: y₋₁ = y₂ and y₃ = y₀, s₋₁ = s₂ and s₃ = s₀.",
            f"Right-hand side 3/h (y₁ − y₂, y₂ − y₀, y₀ − y₁) = {_vec(r)}.",
            "Matrix "
            + _mat([[4, 1, 1], [1, 4, 1], [1, 1, 4]])
            + "; adding all rows gives 6(s₀ + s₁ + s₂) = 0.",
            f"Solve: s = {_vec(s)}.",
        ),
        seed=seed,
    )


def circular_convolution_exercise(seed: int) -> Exercise:
    """Circular convolution of two length-4 vectors."""
    rng = np.random.default_rng(seed)
    while True:
        a = [int(v) for v in rng.integers(-2, 4, size=4)]
        b = [int(v) for v in rng.integers(-2, 3, size=4)]
        c = [sum(a[m] * b[(k - m) % 4] for m in range(4)) for k in range(4)]
        # a pure scaling teaches nothing, and neither does c = 0
        if any(b[1:]) and any(c) and not (_published_vector(a) or _published_vector(b)):
            break
    linear = [sum(a[m] * b[k - m] for m in range(k + 1)) for k in range(4)]
    return Exercise(
        kind="circular_convolution",
        title="Circular convolution",
        data={"a": a, "b": b},
        question=f"Compute the circular convolution $c = a \\circledast b$, "
        f"$c_k = \\sum_{{m=0}}^{{3}} a_m b_{{(k - m) \\bmod 4}}$, of "
        f"$a = {_vec(a)}$ and $b = {_vec(b)}$.",
        fields=(
            Field(
                "c",
                "c = (c₀, c₁, c₂, c₃)",
                tuple(c),
                "vector",
                mistakes=(
                    (
                        tuple(linear),
                        "Indices wrap around: b₋₁ = b₃, b₋₂ = b₂, … "
                        "(that was the start of the linear convolution).",
                    ),
                ),
            ),
        ),
        steps=(
            "c_k pairs a_m with b_(k−m) and wraps negative indices around: "
            "c₀ = a₀b₀ + a₁b₃ + a₂b₂ + a₃b₁.",
            f"c = {_vec(c)}.",
            "Check with the convolution theorem: DFT(c) = DFT(a) · DFT(b) "
            "entry by entry.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Chapter 4: Direct solvers
# --------------------------------------------------------------------------


def forward_substitution_exercise(seed: int) -> Exercise:
    """Forward substitution with a lower triangular 3 x 3 matrix."""
    rng = np.random.default_rng(seed)
    while True:
        L = np.tril(rng.integers(-3, 4, size=(3, 3))).astype(float)
        np.fill_diagonal(L, rng.choice([1.0, 2.0, 3.0, -2.0], size=3))
        b = rng.integers(-6, 7, size=3).astype(float)
        y = la.forward_substitution(L, b)
        if all(_frac(v).denominator <= 36 for v in y):
            break
    unit = la.forward_substitution(L, b, unit_diagonal=True)
    hint = (
        "This L has a general diagonal: divide by l_ii in every row (only the "
        "L of an LR factorisation has ones there)."
    )
    return Exercise(
        kind="forward_substitution",
        title="Forward substitution",
        question=f"Solve $L y = b$ for $L =$ {_mat(L)} and $b = {_vec(b)}$ by "
        "forward substitution.",
        fields=tuple(
            Field(f"y{i}", f"y{'₁₂₃'[i]}", _frac(y[i]), mistakes=((unit[i], hint),))
            for i in range(3)
        ),
        steps=(
            f"Row 1: y₁ = b₁ / l₁₁ = {_show(_frac(y[0]))}.",
            f"Row 2: y₂ = (b₂ − l₂₁ y₁) / l₂₂ = {_show(_frac(y[1]))}.",
            f"Row 3: y₃ = (b₃ − l₃₁ y₁ − l₃₂ y₂) / l₃₃ = {_show(_frac(y[2]))}. "
            "O(n²) operations in total.",
        ),
        seed=seed,
    )


def _pivot_tie(A: np.ndarray) -> bool:
    """True if partial pivoting on A ever has two candidates of equal modulus.

    Then two row orders are equally right, and the exercise would accept
    only one of them.
    """
    for k, (M, _) in enumerate(la.elimination_stages(A, "partial")[:-1]):
        col = np.sort(np.abs(M[k:, k]))
        if len(col) > 1 and np.isclose(col[-1], col[-2]):
            return True
    return False


def lu_with_pivoting(seed: int) -> Exercise:
    """3 x 3 LU factorisation with partial pivoting."""
    rng = np.random.default_rng(seed)
    while True:
        A = rng.integers(-4, 5, size=(3, 3)).astype(float)
        if abs(np.linalg.det(A)) < 1:
            continue
        P, L, R = la.lu_partial_pivot(A)
        entries = [*L[np.tril_indices(3, -1)], *np.diag(R)]
        if (
            all(_frac(v).denominator <= 12 for v in entries)
            and np.any(P != np.eye(3))
            and not _pivot_tie(A)
        ):
            break
    perm = tuple(int(np.argmax(row)) + 1 for row in P)
    pivot_hint = (
        "Pivot first: in each column swap the row with the largest |entry| "
        "to the top, then eliminate."
    )
    no_pivot = A[1:, 0] / A[0, 0] if A[0, 0] != 0 else np.array([np.nan, np.nan])
    return Exercise(
        kind="lu_with_pivoting",
        title="LU factorisation with partial pivoting",
        question=f"Compute $PA = LR$ with partial (column) pivoting for "
        f"$A =$ {_mat(A)}. Give the row order of $PA$ (1-based, e.g. `3 1 2`), "
        "the multipliers below the diagonal of L and the diagonal of R.",
        fields=(
            Field(
                "perm",
                "row order of PA",
                perm,
                "permutation",
                mistakes=(((1, 2, 3), pivot_hint),),
            ),
            Field(
                "l21",
                "l₂₁",
                _frac(L[1, 0]),
                mistakes=((no_pivot[0], pivot_hint),)
                if np.isfinite(no_pivot[0])
                else (),
            ),
            Field(
                "l31",
                "l₃₁",
                _frac(L[2, 0]),
                mistakes=((no_pivot[1], pivot_hint),)
                if np.isfinite(no_pivot[1])
                else (),
            ),
            Field("l32", "l₃₂", _frac(L[2, 1])),
            Field("r11", "r₁₁", _frac(R[0, 0])),
            Field("r22", "r₂₂", _frac(R[1, 1])),
            Field("r33", "r₃₃", _frac(R[2, 2])),
        ),
        steps=(
            "Step 1: choose the entry of largest modulus in column 1 as pivot, "
            "swap its row to the top, eliminate below it (multiplier = entry / pivot).",
            "Step 2: the same for column 2 of the remaining 2 × 2 block; swap the "
            "already computed multipliers along with the rows.",
            f"Result: P A = L R with L = {_mat(L)} and R = {_mat(R)}, row order "
            f"{' '.join(map(str, perm))}.",
        ),
        data={"A": A.tolist()},
        seed=seed,
    )


def complete_pivot_exercise(seed: int) -> Exercise:
    """The first pivot of complete pivoting and its multipliers (3 x 3)."""
    rng = np.random.default_rng(seed)
    while True:
        A = [[int(v) for v in row] for row in rng.integers(-9, 10, size=(3, 3))]
        mags = sorted(
            (abs(v), i, j) for i, row in enumerate(A) for j, v in enumerate(row)
        )
        if mags[-1][0] == mags[-2][0] or mags[-1][1:] == (0, 0):
            continue  # the pivot must be unique and need a swap
        if round(np.linalg.det(np.array(A, dtype=float))) != 0:
            break
    _, i, j = mags[-1]
    pivot = A[i][j]
    others = [r for r in range(3) if r != i]
    mult = tuple(Fraction(A[r][j], pivot) for r in others)
    col1 = max(range(3), key=lambda r: abs(A[r][0]))
    partial = "That is partial pivoting (column 1 only); complete pivoting searches "
    partial += "the whole matrix."
    swapped = "Row and column swapped? The row index comes first."
    return Exercise(
        kind="complete_pivot",
        title="Complete pivoting: the first pivot",
        data={"A": A},
        question=f"Gaussian elimination with complete pivoting on $A =$ {_mat(A)}. "
        "Which entry becomes the pivot in step 1? Give its value, its row and "
        "column in A (1-based), and the multipliers $\\ell_r = a_{rj} / a_{ij}$ "
        "of the two other rows $r$ (in the order of their row numbers).",
        fields=(
            Field(
                "pivot",
                "pivot value",
                Fraction(pivot),
                mistakes=(
                    (A[col1][0], partial),
                    (abs(pivot), "Keep the sign: the pivot is the entry, not |entry|."),
                ),
            ),
            Field(
                "row",
                "pivot row",
                Fraction(i + 1),
                mistakes=((col1 + 1, partial), (j + 1, swapped)),
            ),
            Field("col", "pivot column", Fraction(j + 1), mistakes=((i + 1, swapped),)),
            Field(
                "mult",
                f"multipliers of rows {others[0] + 1} and {others[1] + 1}",
                mult,
                "vector",
                mistakes=(
                    (
                        tuple(Fraction(A[r][j], abs(pivot)) for r in others),
                        "Divide by the pivot itself, sign included.",
                    ),
                ),
            ),
        ),
        steps=(
            f"Search all nine entries for the largest |a_ij|: |{pivot}| at row "
            f"{i + 1}, column {j + 1} (partial pivoting would only look at "
            f"column 1 and take {A[col1][0]}).",
            f"Swap row {i + 1} with row 1 and column {j + 1} with column 1, so "
            f"that {pivot} sits at position (1, 1).",
            f"Multipliers ℓ_r = a_r{j + 1} / {_pr(pivot)} for rows {others[0] + 1} and "
            f"{others[1] + 1}: {_vec(mult)}. All |ℓ| ≤ 1 as with partial "
            "pivoting; in addition every pivot is the largest entry of its row of R.",
        ),
        seed=seed,
    )


def cholesky_exercise(seed: int) -> Exercise:
    """Cholesky factorisation A = G Gᵀ of a 3 x 3 SPD matrix."""
    rng = np.random.default_rng(seed)
    G0 = np.tril(rng.integers(-2, 3, size=(3, 3))).astype(float)
    np.fill_diagonal(G0, rng.integers(1, 4, size=3))
    A = G0 @ G0.T
    G = la.cholesky(A)
    names_ = [
        ("g11", 0, 0),
        ("g21", 1, 0),
        ("g22", 1, 1),
        ("g31", 2, 0),
        ("g32", 2, 1),
        ("g33", 2, 2),
    ]
    fields = []
    for name, i, j in names_:
        mistakes = ()
        if i == j:
            radicand = A[i, i] - sum(G[i, k] ** 2 for k in range(i))
            mistakes = ((radicand, "Take the square root: g_jj = √(a_jj − Σ g_jk²)."),)
        fields.append(
            Field(name, f"g{'₁₂₃'[i]}{'₁₂₃'[j]}", _frac(G[i, j]), mistakes=mistakes)
        )
    return Exercise(
        kind="cholesky",
        title="Cholesky factorisation",
        data={"A": [[int(v) for v in row] for row in A]},
        question=f"Compute the Cholesky factor $G$ (lower triangular, positive "
        f"diagonal) with $A = G G^T$ for $A =$ {_mat(A)}.",
        fields=tuple(fields),
        steps=(
            "Column 1: g₁₁ = √a₁₁, then g_i1 = a_i1 / g₁₁.",
            "Column 2: g₂₂ = √(a₂₂ − g₂₁²), g₃₂ = (a₃₂ − g₃₁ g₂₁) / g₂₂.",
            "Column 3: g₃₃ = √(a₃₃ − g₃₁² − g₃₂²).",
            f"G = {_mat(G)}. No pivoting needed: the radicands stay positive "
            "exactly because A is positive definite.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    2: {
        "Newton divided differences": newton_scheme,
        "Newton form: add a node": newton_add_node,
        "Aitken–Neville scheme": neville_scheme,
        "Lagrange basis value": lagrange_basis,
        "interpolation error bound": error_bound_exercise,
        "Hermite interpolation": hermite_scheme,
        "cubic Hermite piece": hermite_cubic_exercise,
        "natural spline moments": spline_moments,
        "clamped spline system": clamped_spline_exercise,
        "clamped spline slopes": clamped_slopes_exercise,
        "periodic spline slopes": periodic_slopes_exercise,
        "least-squares line": line_fit,
        "least-squares parabola": quadratic_fit,
        "Householder vector": householder_exercise,
        "DFT of length 4": dft_length_four,
        "circular convolution": circular_convolution_exercise,
    },
    4: {
        "forward substitution": forward_substitution_exercise,
        "LU with partial pivoting": lu_with_pivoting,
        "complete pivoting: first pivot": complete_pivot_exercise,
        "Cholesky factorisation": cholesky_exercise,
    },
}
