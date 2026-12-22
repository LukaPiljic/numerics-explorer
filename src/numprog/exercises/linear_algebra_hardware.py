"""Practice exercises for Linear algebra and hardware (chapters 6-8).

Every generator takes a seed and returns an Exercise; GENERATORS maps each
chapter to its exercises in display order (see numprog.exercises).
"""

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _mat,
    _pr,
    _show,
    _vec,
)
from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods import roots as rt
from numprog.part1.ch07_eigenvalues import eigen as eg
from numprog.part1.ch08_hardware import ecm
from numprog.part1.ch08_hardware import hardware as hw

# --------------------------------------------------------------------------
# Chapter 6: Iterative methods
# --------------------------------------------------------------------------


def jacobi_gauss_seidel(seed: int) -> Exercise:
    """One Jacobi and one Gauss-Seidel sweep for a 3 x 3 system."""
    rng = np.random.default_rng(seed)
    while True:
        A = rng.integers(-1, 2, size=(3, 3)).astype(float)
        np.fill_diagonal(A, rng.choice([2.0, 4.0], size=3))
        b = rng.integers(-4, 5, size=3).astype(float)
        kw = {"tol": 0.0, "maxiter": 1, "keep_iterates": True}
        Js = it.jacobi(A, b, **kw).iterates
        Gs = it.gauss_seidel(A, b, **kw).iterates
        # the solver stops at once if x = 0 already solves the system: redraw
        if len(Js) == 2 and len(Gs) == 2:
            break
    J, G = Js[1], Gs[1]
    return Exercise(
        kind="jacobi_gauss_seidel",
        title="One Jacobi and one Gauss–Seidel sweep",
        data={"A": [[int(v) for v in row] for row in A], "b": [int(v) for v in b]},
        question=f"Start from $x^{{(0)}} = 0$ for $Ax = b$ with $A =$ {_mat(A)} "
        f"and $b = {_vec(b)}$. Compute $x^{{(1)}}$ with one Jacobi sweep and with "
        "one Gauss–Seidel sweep.",
        fields=(
            *(
                Field(
                    f"J{i}",
                    f"Jacobi x{i + 1}",
                    _frac(J[i]),
                    mistakes=(
                        (
                            _frac(G[i]),
                            "That is the Gauss–Seidel value: Jacobi uses only the old "
                            "vector, even for components already updated.",
                        ),
                    ),
                )
                for i in range(3)
            ),
            *(
                Field(
                    f"G{i}",
                    f"Gauss–Seidel x{i + 1}",
                    _frac(G[i]),
                    mistakes=(
                        (
                            _frac(J[i]),
                            "That is the Jacobi value: Gauss–Seidel uses each new "
                            "component immediately in the following rows.",
                        ),
                    ),
                )
                for i in range(3)
            ),
        ),
        steps=(
            "Jacobi: x_i ← (b_i − Σ_(j≠i) a_ij x_j^(old)) / a_ii, all with the old "
            f"vector: x⁽¹⁾ = {_vec(J)}.",
            "Gauss–Seidel: the same formula, but each new x_i is used immediately "
            f"in the following rows: x⁽¹⁾ = {_vec(G)}.",
        ),
        seed=seed,
    )


def cg_step(seed: int) -> Exercise:
    """One conjugate gradient step on a 2 x 2 SPD system from x0 = 0."""
    rng = np.random.default_rng(seed)
    while True:
        a, c = rng.integers(2, 6, size=2).astype(float)
        bb = float(rng.integers(-1, 2))
        A = np.array([[a, bb], [bb, c]])
        b = rng.integers(-3, 4, size=2).astype(float)
        if b.any():
            break
    alpha = float(b @ b / (b @ A @ b))
    x1 = it.cg(A, b, tol=0.0, maxiter=1, keep_iterates=True).iterates[1]
    wrong = float(b @ b / (b @ b))
    return Exercise(
        kind="cg_step",
        title="One step of conjugate gradients",
        data={"A": [[int(v) for v in row] for row in A], "b": [int(v) for v in b]},
        question=f"Start CG for $Ax = b$, $A =$ {_mat(A)}, $b = {_vec(b)}$ at "
        "$x_0 = 0$ (so $r_0 = p_0 = b$). Compute the step length "
        "$\\alpha_0 = r_0^T r_0 / p_0^T A p_0$ and $x_1 = x_0 + \\alpha_0 p_0$.",
        fields=(
            Field(
                "alpha",
                "α₀",
                _frac(alpha),
                mistakes=(
                    (
                        wrong,
                        "The denominator is p₀ᵀ A p₀ = ‖p₀‖²_A, the squared A-norm "
                        "of p₀.",
                    ),
                ),
            ),
            Field("x1", "x₁ (first component)", _frac(x1[0])),
            Field("x2", "x₁ (second component)", _frac(x1[1])),
        ),
        steps=(
            f"r₀ᵀr₀ = {_show(_frac(b @ b))}, A p₀ = {_vec(A @ b)}, "
            f"p₀ᵀ A p₀ = {_show(_frac(b @ A @ b))}.",
            f"α₀ = {_show(_frac(alpha))}, x₁ = α₀ b = {_vec(x1)}.",
            "This first step is the same as steepest descent; from step 2 on the "
            "directions are made A-conjugate.",
        ),
        seed=seed,
    )


def newton_steps(seed: int) -> Exercise:
    """Two Newton steps for x² = a (the Babylonian square root)."""
    rng = np.random.default_rng(seed)
    a = int(rng.choice([2, 3, 5, 6, 7, 10, 11, 13, 17]))
    x0 = int(rng.choice([math.isqrt(a), math.isqrt(a) + 1]))
    res = rt.newton(lambda x: x * x - a, lambda x: 2 * x, float(x0), tol=0.0, maxiter=2)
    x1, x2 = _frac(res.iterates[1]), _frac(res.iterates[2])
    wrong1 = Fraction(x0) + Fraction(x0 * x0 - a, 2 * x0)
    return Exercise(
        kind="newton_steps",
        title="Two Newton steps",
        data={"a": a, "x0": x0},
        question=f"Approximate $\\sqrt{{{a}}}$ with Newton's method for "
        f"$f(x) = x^2 - {a}$ from $x_0 = {x0}$. Give $x_1$ and $x_2$ as fractions.",
        # exact boxes: x2 (and for some a even x1) agrees with the calculator
        # value of the square root to within the decimal tolerance
        fields=(
            Field(
                "x1",
                "x₁",
                x1,
                mistakes=((wrong1, "Newton subtracts: x₁ = x₀ − f(x₀) / f'(x₀)."),),
                exact=True,
            ),
            Field("x2", "x₂", x2, exact=True),
        ),
        steps=(
            f"x_(k+1) = x_k − (x_k² − {a}) / (2 x_k) = (x_k + {a}/x_k) / 2.",
            f"x₁ = ({x0} + {a}/{x0}) / 2 = {_show(x1)}.",
            f"x₂ = ({_show(x1)} + {a} / {_pr(x1)}) / 2 = {_show(x2)} ≈ "
            f"{float(x2):.8f}, √{a} ≈ {math.sqrt(a):.8f}: the error is about "
            "squared in every step.",
        ),
        seed=seed,
    )


_OMEGAS = tuple(
    Fraction(p, q)
    for p, q in ((1, 4), (1, 3), (2, 5), (1, 2), (3, 5), (2, 3), (3, 4), (4, 5), (5, 6))
) + (Fraction(1),)


def smoothing_factor_exercise(seed: int) -> Exercise:
    """Smoothing factor of damped Jacobi for the 1D or 2D Laplacian."""
    rng = np.random.default_rng(seed)
    d = int(rng.choice([1, 2]))
    omega = _OMEGAS[int(rng.integers(len(_OMEGAS)))]
    s_low, s_high = 1 - omega / d, 1 - 2 * omega
    mu = max(abs(s_low), abs(s_high))
    if d == 1:
        symbol = "S(\\theta) = 1 - \\omega (1 - \\cos\\theta)"
        band = "the high frequencies $\\pi/2 \\le |\\theta| \\le \\pi$"
        low_at, high_at = "S(π/2)", "S(π)"
        model = "$-u''$ (stencil $[-1, 2, -1] / h^2$)"
    else:
        symbol = (
            "S(\\theta_1, \\theta_2) = 1 - \\tfrac{\\omega}{2}"
            "(2 - \\cos\\theta_1 - \\cos\\theta_2)"
        )
        band = (
            "the high frequencies $\\max(|\\theta_1|, |\\theta_2|) \\ge \\pi/2$ "
            "(at least one direction oscillates)"
        )
        low_at, high_at = "S(π/2, 0)", "S(π, π)"
        model = "the 5-point Laplacian"
    low_hint = "Only the high frequencies count: the coarse grid removes the smooth "
    low_hint += "modes, where S is close to 1."
    return Exercise(
        kind="smoothing_factor",
        title="Smoothing factor of damped Jacobi",
        data={"omega": omega, "d": d},
        question=f"Damped Jacobi with weight $\\omega = {_show(omega)}$ for "
        f"{model} multiplies the Fourier mode of the error with frequency "
        f"$\\theta$ by ${symbol}$. On {band}, find the values of $S$ at the two "
        "ends of its range and the smoothing factor $\\mu = \\max |S|$ over "
        "the high frequencies.",
        fields=(
            Field(
                "low",
                low_at,
                s_low,
                mistakes=(
                    ((1 - omega, "In 2D the bracket is divided by 2: S = 1 − ω/2."),)
                    if d == 2
                    else ()
                ),
            ),
            Field(
                "high",
                high_at,
                s_high,
                mistakes=(
                    ((1 - 4 * omega, "In 2D the bracket is divided by 2: 1 − 2ω."),)
                    if d == 2
                    else ()
                ),
            ),
            Field(
                "mu",
                "μ",
                mu,
                mistakes=(
                    (Fraction(1), low_hint),
                    (max(s_low, s_high), "μ is the largest |S|: take absolute values."),
                ),
            ),
        ),
        steps=(
            f"S is monotone in the cosines, so on the high frequencies it runs from "
            f"its largest value {low_at} to its smallest {high_at}.",
            f"{low_at} = 1 − ω{'' if d == 1 else '/2'} = {_show(s_low)}; "
            f"{high_at} = 1 − 2ω "
            f"= {_show(s_high)}.",
            f"μ = max(|{_show(s_low)}|, |{_show(s_high)}|) = {_show(mu)}. The two "
            f"ends balance at ω = {'2/3' if d == 1 else '4/5'}, the optimal weight "
            f"(μ = {'1/3' if d == 1 else '3/5'}).",
        ),
        seed=seed,
    )


def _poly_text(n: int, p: int, k: int) -> str:
    """x^n + p x - k as LaTeX."""
    text = f"x^{n}"
    if p:
        text += f" {'+' if p > 0 else '-'} {'' if abs(p) == 1 else abs(p)}x"
    return text + f" - {k}"


def regula_falsi_exercise(seed: int) -> Exercise:
    """One regula falsi step for a polynomial on an integer bracket."""
    rng = np.random.default_rng(seed)
    while True:
        n = int(rng.choice([2, 3]))
        p = int(rng.integers(-2, 3))
        k = int(rng.integers(1, 12))

        def f(z, n=n, p=p, k=k):
            return z**n + p * z - k

        brackets = [
            (a, a + w) for a in range(-4, 5) for w in (1, 2) if f(a) * f(a + w) < 0
        ]
        if not brackets:
            continue
        a, b = brackets[int(rng.integers(len(brackets)))]
        fa, fb = Fraction(f(a)), Fraction(f(b))
        c = b - fb * (b - a) / (fb - fa)
        fc = f(c)
        if fc != 0 and fc.denominator <= 1000:
            break
    keep_b = (fc > 0) == (fa > 0)  # c replaces the endpoint with the sign of f(c)
    bracket = (c, Fraction(b)) if keep_b else (Fraction(a), c)
    wrong = (Fraction(a), c) if keep_b else (c, Fraction(b))
    return Exercise(
        kind="regula_falsi",
        title="One regula falsi step",
        data={"n": n, "p": p, "k": k, "a": a, "b": b},
        question=f"Do one step of regula falsi for $f(x) = {_poly_text(n, p, k)}$ "
        f"on the bracket $[{a}, {b}]$. Give the new point $c$, the value "
        "$f(c)$ and the new bracket (both ends).",
        fields=(
            Field(
                "c",
                "c",
                c,
                mistakes=(
                    (
                        Fraction(a + b, 2),
                        "That is the bisection midpoint; regula falsi takes the "
                        "zero of the chord through (a, f(a)) and (b, f(b)).",
                    ),
                ),
            ),
            Field("fc", "f(c)", fc),
            Field(
                "bracket",
                "new bracket",
                bracket,
                "vector",
                mistakes=(
                    (
                        wrong,
                        "c replaces the endpoint where f has the same sign as f(c), "
                        "so that the root stays bracketed.",
                    ),
                ),
            ),
        ),
        steps=(
            f"f({a}) = {_show(fa)}, f({b}) = {_show(fb)}: opposite signs, so "
            "there is a root in between.",
            f"c = b − f(b) (b − a) / (f(b) − f(a)) = {b} − ({_show(fb)}) · {b - a} "
            f"/ ({_show(fb - fa)}) = {_show(c)}.",
            f"f(c) = {_show(fc)} has the sign of f({a if keep_b else b}), so c "
            f"replaces {a if keep_b else b}: new bracket [{_show(bracket[0])}, "
            f"{_show(bracket[1])}].",
        ),
        seed=seed,
    )


def broyden_exercise(seed: int) -> Exercise:
    """One step of Broyden's method with a rank-1 update of a 2 x 2 Jacobian."""
    rng = np.random.default_rng(seed)
    while True:
        alpha, beta = (int(v) for v in rng.choice([-3, -2, -1, 1, 2, 3], size=2))
        x0 = [int(v) for v in rng.integers(-2, 3, size=2)]
        B0 = [[2 * x0[0], alpha], [beta, 2 * x0[1]]]
        s = [int(v) for v in rng.integers(-2, 3, size=2)]
        if B0[0][0] * B0[1][1] - alpha * beta != 0 and any(s):
            break
    # F(x) = G(x) - g with G(x) = (x1^2 + alpha x2, beta x1 + x2^2) and g chosen
    # so that the Newton-like step from x0 is s; then F(x1) = (s1^2, s2^2)
    G0 = [x0[0] ** 2 + alpha * x0[1], beta * x0[0] + x0[1] ** 2]
    g = [G0[r] + B0[r][0] * s[0] + B0[r][1] * s[1] for r in range(2)]
    F0 = [G0[r] - g[r] for r in range(2)]
    x1 = tuple(Fraction(x0[i] + s[i]) for i in range(2))
    F1 = [Fraction(s[0] ** 2), Fraction(s[1] ** 2)]
    y = tuple(F1[r] - F0[r] for r in range(2))
    sts = s[0] ** 2 + s[1] ** 2
    resid = [y[r] - B0[r][0] * s[0] - B0[r][1] * s[1] for r in range(2)]  # = F1
    B1 = [[B0[r][c] + resid[r] * s[c] / sts for c in range(2)] for r in range(2)]
    no_div = [[B0[r][c] + resid[r] * s[c] for c in range(2)] for r in range(2)]
    no_sub = [[B0[r][c] + y[r] * s[c] / sts for c in range(2)] for r in range(2)]

    def row(i: int) -> Field:
        return Field(
            f"B{i + 1}",
            f"row {i + 1} of B₁",
            tuple(B1[i]),
            "vector",
            mistakes=(
                (tuple(no_div[i]), "Divide the rank-1 term by sᵀs."),
                (
                    tuple(no_sub[i]),
                    "The update uses the secant defect y − B₀s, not y itself.",
                ),
            ),
        )

    def comp(r: int) -> str:
        """Row r of F as LaTeX."""
        a_txt = "" if abs(alpha) == 1 else str(abs(alpha))
        b_txt = {1: "", -1: "-"}.get(beta, str(beta))
        quad = (
            f"x_1^2 {'+' if alpha > 0 else '-'} {a_txt}x_2"
            if r == 0
            else f"{b_txt}x_1 + x_2^2"
        )
        if g[r] == 0:
            return quad
        return f"{quad} {'-' if g[r] > 0 else '+'} {abs(g[r])}"

    return Exercise(
        kind="broyden",
        title="One Broyden update",
        data={"x0": x0, "B0": B0, "g": g, "alpha": alpha, "beta": beta},
        question="Solve $F(x) = 0$ for $F(x) = "
        f"\\begin{{pmatrix}} {comp(0)} \\\\ {comp(1)} \\end{{pmatrix}}$ "
        f"with Broyden's method from $x_0 = {_vec(x0)}$ and $B_0 = F'(x_0) =$ "
        f"{_mat(B0)}. Do one step: solve $B_0 s = -F(x_0)$, set "
        "$x_1 = x_0 + s$, $y = F(x_1) - F(x_0)$ and "
        "$B_1 = B_0 + (y - B_0 s) s^T / (s^T s)$. Give $x_1$, $y$ and the rows "
        "of $B_1$.",
        fields=(
            Field(
                "x1",
                "x₁",
                x1,
                "vector",
                mistakes=(
                    (
                        tuple(Fraction(x0[i] - s[i]) for i in range(2)),
                        "The step solves B₀ s = −F(x₀): mind the minus sign.",
                    ),
                ),
            ),
            Field("y", "y", y, "vector"),
            row(0),
            row(1),
        ),
        steps=(
            f"F(x₀) = {_vec(F0)}; solving B₀ s = −F(x₀) gives s = {_vec(s)}, "
            f"so x₁ = {_vec(x1)}.",
            f"F(x₁) = {_vec(F1)}, y = F(x₁) − F(x₀) = {_vec(y)}.",
            f"Secant defect y − B₀ s = {_vec(resid)}, sᵀs = {sts}.",
            f"B₁ = B₀ + (y − B₀ s) sᵀ / {sts} = {_mat(B1)}. Check the secant "
            "equation B₁ s = y; only the direction s of B₀ was changed.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Chapter 7: Symmetric eigenvalue problem
# --------------------------------------------------------------------------


def power_iteration_step(seed: int) -> Exercise:
    """One power-iteration step and a Rayleigh quotient."""
    rng = np.random.default_rng(seed)
    a, c = rng.integers(1, 6, size=2).astype(float)
    b = float(rng.choice([-2, -1, 1, 2]))  # b = 0: A diagonal, little to do
    A = np.array([[a, b], [b, c]])
    while True:
        x0 = rng.integers(-2, 3, size=2).astype(float)
        y = A @ x0
        # x0 = 0, or x0 an eigenvector (y parallel to x0): draw again
        if x0.any() and x0[0] * y[1] != x0[1] * y[0]:
            break
    rq = float(x0 @ y / (x0 @ x0))
    return Exercise(
        kind="power_iteration_step",
        title="Power iteration and Rayleigh quotient",
        data={
            "A": [[int(v) for v in row] for row in A],
            "x0": [int(v) for v in x0],
        },
        question=f"For $A =$ {_mat(A)} and $x^{{(0)}} = {_vec(x0)}$ compute "
        "$y = A x^{(0)}$ (the next iterate before normalising) and the "
        "Rayleigh quotient $r(x^{(0)}) = x^{(0)T} A x^{(0)} / x^{(0)T} x^{(0)}$.",
        fields=(
            Field("y1", "y₁", _frac(y[0])),
            Field("y2", "y₂", _frac(y[1])),
            Field(
                "rq",
                "r(x⁽⁰⁾)",
                _frac(rq),
                mistakes=((x0 @ y, "Divide by x⁽⁰⁾ᵀ x⁽⁰⁾."),),
            ),
        ),
        steps=(
            f"y = A x⁽⁰⁾ = {_vec(y)}.",
            f"x⁽⁰⁾ᵀ y = {_show(_frac(x0 @ y))}, x⁽⁰⁾ᵀ x⁽⁰⁾ = {_show(_frac(x0 @ x0))}, "
            f"so r = {_show(_frac(rq))}. It lies between the two eigenvalues of A.",
        ),
        seed=seed,
    )


def gershgorin_exercise(seed: int) -> Exercise:
    """Gershgorin radii and the eigenvalue interval of a symmetric 3 x 3 matrix."""
    rng = np.random.default_rng(seed)
    B = rng.integers(-3, 4, size=(3, 3)).astype(float)
    A = np.triu(B, 1) + np.triu(B, 1).T + np.diag(rng.integers(-6, 9, size=3))
    centers, radii = eg.gershgorin_discs(A)
    centers = centers.real
    lo, hi = float(np.min(centers - radii)), float(np.max(centers + radii))
    fields = []
    for i in range(3):
        fields.append(
            Field(
                f"r{i + 1}",
                f"radius r{'₁₂₃'[i]}",
                _frac(radii[i]),
                mistakes=(
                    (
                        np.sum(np.abs(A[i])),
                        "Leave out the diagonal entry: r_i = Σ over j ≠ i of |a_ij|.",
                    ),
                    (
                        np.sum(A[i]) - A[i, i],
                        "Take absolute values of the off-diagonal entries.",
                    ),
                ),
            )
        )
    return Exercise(
        kind="gershgorin",
        title="Gershgorin discs",
        data={"A": A},
        question=f"For the symmetric matrix $A =$ {_mat(A)} give the three "
        "Gershgorin radii and the interval $[\\ell, u]$ that the union of the "
        "discs (here intervals, A is symmetric) guarantees for all eigenvalues.",
        fields=(
            *fields,
            Field("lo", "lower bound ℓ", _frac(lo)),
            Field("hi", "upper bound u", _frac(hi)),
        ),
        steps=(
            f"Centres: the diagonal {_vec(centers)}.",
            f"Radii: off-diagonal absolute row sums {_vec(radii)}.",
            f"Union of [a_ii − r_i, a_ii + r_i]: from {_show(_frac(lo))} to "
            f"{_show(_frac(hi))}. Symmetric eigenvalues are real, so the discs "
            "become intervals on the real axis.",
        ),
        seed=seed,
    )


_TRIPLES = ((3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29))


def givens_exercise(seed: int) -> Exercise:
    """A Givens rotation that zeros the second entry of a vector."""
    rng = np.random.default_rng(seed)
    p, q, r = _TRIPLES[int(rng.integers(len(_TRIPLES)))]
    if rng.integers(2):
        p, q = q, p
    k = int(rng.integers(1, 3))
    a, b = k * p * int(rng.choice([-1, 1])), k * q * int(rng.choice([-1, 1]))
    c, s = eg.givens_rotation(float(a), float(b))
    hint = "c = a / r belongs to the entry you keep, s = b / r to the one you zero."
    return Exercise(
        kind="givens",
        title="A Givens rotation",
        data={"a": a, "b": b},
        question=f"Find $c, s$ with $c^2 + s^2 = 1$ such that "
        "$\\begin{pmatrix} c & s \\\\ -s & c \\end{pmatrix}"
        f"\\begin{{pmatrix}} {a} \\\\ {b} \\end{{pmatrix}} = "
        "\\begin{pmatrix} r \\\\ 0 \\end{pmatrix}$ with $r > 0$. Give $c$, $s$ "
        "and $r$.",
        fields=(
            Field("c", "c", _frac(c), mistakes=((_frac(s), hint),)),
            Field("s", "s", _frac(s), mistakes=((_frac(c), hint),)),
            Field(
                "r",
                "r",
                Fraction(k * r),
                mistakes=((abs(a) + abs(b), "r = √(a² + b²), not |a| + |b|."),),
            ),
        ),
        steps=(
            f"r = √({_pr(a)}² + {_pr(b)}²) = {k * r}.",
            f"c = a / r = {_show(_frac(c))}, s = b / r = {_show(_frac(s))}.",
            f"Check: −s a + c b = {_show(_frac(-s * a + c * b))}. The QR algorithm "
            "of chapter 7 and GMRES use exactly these rotations.",
        ),
        seed=seed,
    )


# (a_qq - a_pp, a_pq) with (a_qq - a_pp)^2 + 4 a_pq^2 a perfect square
_JACOBI_PAIRS = ((3, 2), (6, 4), (8, 3), (5, 6), (9, 6), (15, 4), (0, 1), (0, 2))


def jacobi_rotation_exercise(seed: int) -> Exercise:
    """One Jacobi rotation that diagonalises a 2 x 2 symmetric matrix."""
    rng = np.random.default_rng(seed)
    diff, b = _JACOBI_PAIRS[int(rng.integers(len(_JACOBI_PAIRS)))]
    diff *= int(rng.choice([-1, 1]))
    b *= int(rng.choice([-1, 1]))
    a = int(rng.integers(-3, 4))
    c = a + diff
    root = math.isqrt(diff * diff + 4 * b * b)  # = 2 |b| sqrt(theta^2 + 1)
    theta = Fraction(diff, 2 * b)
    sign = 1 if theta >= 0 else -1
    t = sign * Fraction(2 * abs(b), abs(diff) + root)
    app, aqq = a - t * b, c + t * b
    return Exercise(
        kind="jacobi_rotation",
        title="One Jacobi rotation",
        data={"A": [[a, b], [b, c]]},
        question=f"The Jacobi method zeros the off-diagonal entry of $A =$ "
        f"{_mat([[a, b], [b, c]])} with one rotation in the (1, 2) plane. "
        "Compute $\\theta = (a_{22} - a_{11}) / (2 a_{12})$, the root "
        "$t = \\tan\\varphi$ of $t^2 + 2\\theta t - 1 = 0$ of smaller modulus "
        "(for $\\theta = 0$ take $t = +1$), and the new diagonal "
        "entries $a_{11}' = a_{11} - t a_{12}$ and $a_{22}' = a_{22} + t a_{12}$.",
        fields=(
            Field(
                "theta",
                "θ",
                theta,
                mistakes=(
                    (
                        (
                            Fraction(2 * b, diff),
                            "θ = cot 2φ, not tan 2φ: (a₂₂ − a₁₁) / (2a₁₂).",
                        ),
                    )
                    if diff
                    else ()
                ),
            ),
            Field(
                "t",
                "t = tan φ",
                t,
                mistakes=(
                    (
                        (
                            -1 / t,
                            "That is the root of larger modulus. Take the root "
                            "of smaller modulus (for θ = 0 take t = +1), "
                            "|φ| ≤ π/4: it is stable and keeps the rotation "
                            "close to I.",
                        ),
                    )
                    if diff  # theta = 0: t = +-1, both roots have modulus 1
                    else ()
                ),
            ),
            Field("app", "a₁₁'", app, mistakes=((aqq, "a₁₁' = a₁₁ − t a₁₂."),)),
            Field("aqq", "a₂₂'", aqq, mistakes=((app, "a₂₂' = a₂₂ + t a₁₂."),)),
        ),
        steps=(
            f"θ = ({c} − {_pr(a)}) / (2 · {_pr(b)}) = {_show(theta)}.",
            f"t = sign(θ) / (|θ| + √(θ² + 1)) with √(θ² + 1) = "
            f"{_show(Fraction(root, 2 * abs(b)))}: t = {_show(t)} (the root of "
            "smaller modulus, written without cancellation).",
            f"a₁₁' = {a} − {_pr(t)} · {_pr(b)} = {_show(app)}, a₂₂' = {c} + "
            f"{_pr(t)} · {_pr(b)} = {_show(aqq)}. For a 2 × 2 matrix one rotation "
            "diagonalises: these are the eigenvalues (trace "
            f"{a + c} and determinant {a * c - b * b} are kept).",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Chapter 8: Hardware-aware numerics
# --------------------------------------------------------------------------


def cache_lines(seed: int) -> Exercise:
    """Cache lines touched by row, column and tile accesses of a matrix."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([64, 128, 256, 512, 1024]))
    line = int(rng.choice([64, 128]))
    b = int(rng.choice([16, 32, 64]))
    per_line = line // 8
    row, col, tile = n // per_line, n, b * (b // per_line)
    return Exercise(
        kind="cache_lines",
        title="Cache lines and access patterns",
        question=f"An $n \\times n$ matrix of doubles (8 bytes) with $n = {n}$ is "
        f"stored row by row, starting at a cache line boundary; one cache line "
        f"holds {line} bytes. How many different cache lines are loaded when you "
        f"read (a) one full row, (b) one full column, (c) one aligned "
        f"${b} \\times {b}$ tile?",
        fields=(
            Field("row", "(a) lines for one row", Fraction(row)),
            Field(
                "col",
                "(b) lines for one column",
                Fraction(col),
                mistakes=(
                    (
                        n // per_line,
                        "Column entries are not neighbours in memory: they are "
                        f"{8 * n} bytes apart, so each needs its own line.",
                    ),
                ),
            ),
            Field("tile", f"(c) lines for a {b} × {b} tile", Fraction(tile)),
        ),
        steps=(
            f"One line holds {line} / 8 = {per_line} consecutive doubles.",
            f"(a) A row is {n} consecutive doubles: {n} / {per_line} = {row} lines, "
            "every loaded byte is used.",
            f"(b) Consecutive column entries are {n} · 8 = {8 * n} bytes apart, "
            f"more than one line, so every entry needs its own line: {col} lines, "
            f"of which only 8 of {line} bytes are used.",
            f"(c) Each of the {b} tile rows is {b} consecutive doubles = "
            f"{b // per_line} line{'s' if b // per_line != 1 else ''}: {tile} "
            f"lines for {b * b} values. Blocking "
            "keeps such a tile in cache and reuses it (chapter 8, 4.2).",
        ),
        seed=seed,
    )


_RATES = (2, 4, 5, 8, 10, 16, 20, 25, 40, 50)
_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _power_of_ten(x: int) -> str:
    """An integer as mantissa · 10 to a power: 16000000000 -> '1.6 · 10¹⁰'."""
    exponent = len(str(abs(x))) - 1
    mantissa = Fraction(x, 10**exponent)
    text = f"{float(mantissa):g}"
    power = "10" + str(exponent).translate(_SUPERSCRIPT)
    return power if text == "1" else f"{text} · {power}"


def gflops_exercise(seed: int) -> Exercise:
    """GFLOP/s of a matrix product from its size and run time."""
    rng = np.random.default_rng(seed)
    peak = int(rng.choice([32, 64, 80]))
    while True:
        n = int(rng.choice([500, 1000, 2000]))
        # a measured rate below the machine's peak
        g = int(rng.choice([r for r in _RATES if r < peak]))
        seconds = Fraction(2 * n**3, g * 10**9)
        if seconds.denominator in (1, 2, 4, 5, 8, 10, 20, 25, 50, 100):
            break
    rate = Fraction(hw.gflops(n, n, n, float(seconds))).limit_denominator(1000)
    return Exercise(
        kind="gflops",
        title="GFLOP/s of a matrix product",
        question=f"Multiplying two ${n} \\times {n}$ matrices took "
        f"${float(seconds):g}$ s. How many GFLOP/s is that, and what fraction "
        f"of a peak of {peak} GFLOP/s?",
        fields=(
            Field(
                "rate",
                "GFLOP/s",
                rate,
                mistakes=(
                    (
                        rate / 2,
                        "Each of the n³ inner steps is a multiply and an add: "
                        "2n³ flops.",
                    ),
                ),
            ),
            Field("share", "fraction of the peak", rate / peak),
        ),
        steps=(
            f"Flops: 2 n³ = 2 · {n}³ = {_power_of_ten(2 * n**3)}.",
            f"Rate: {_power_of_ten(2 * n**3)} / {float(seconds):g} s = "
            f"{_show(rate)} · 10⁹ flop/s.",
            f"Share: {_show(rate)} / {peak} = {_show(rate / peak)}.",
        ),
        seed=seed,
    )


def tile_size_exercise(seed: int) -> Exercise:
    """Largest tile b such that three b x b tiles of doubles fit into L1."""
    rng = np.random.default_rng(seed)
    kib = int(rng.choice([16, 32, 48, 64, 96, 128]))
    bytes_ = kib * 1024
    b_max = math.isqrt(bytes_ // 24)
    b_pow2 = 2 ** int(math.log2(b_max))
    return Exercise(
        kind="tile_size",
        title="Tile size for cache blocking",
        question=f"A blocked matrix product keeps one $b \\times b$ tile of each "
        f"of A, B and C (doubles, 8 bytes) in a {kib} KiB L1 cache. What is "
        "the largest b that fits, the largest power of two that fits, and the "
        "arithmetic intensity $2b^3 / (2 \\cdot 8 b^2)$ (flops per byte loaded "
        "for one tile product) for that power of two?",
        fields=(
            Field(
                "b",
                "largest b",
                Fraction(b_max),
                mistakes=(
                    (
                        math.isqrt(bytes_ // 3),
                        "A double needs 8 bytes: 3 · 8 · b² ≤ cache size.",
                    ),
                    (math.isqrt(bytes_ // 8), "Three tiles have to fit, not one."),
                ),
            ),
            Field("pow2", "largest power of two", Fraction(b_pow2)),
            Field("ai", "arithmetic intensity", Fraction(b_pow2, 8)),
        ),
        steps=(
            f"Three tiles: 3 · 8 · b² ≤ {kib} · 1024 = {bytes_} bytes, so "
            f"b² ≤ {bytes_ // 24} and b ≤ {b_max}.",
            f"Largest power of two: {b_pow2}.",
            f"Intensity: 2b³ flops on 2 · 8b² loaded bytes = b/8 = "
            f"{_show(Fraction(b_pow2, 8))} flop/byte; larger tiles reuse each "
            "loaded byte more often (chapter 8, 4.2; the roofline in the bonus "
            "notebook, 3.1). The C tile stays in cache and is not counted; "
            "counting the store of C too, as for a whole n × n product, gives "
            "2n³ / 24n² = n/12 instead.",
        ),
        seed=seed,
    )


# name, loop body, flops, loads, stores per iteration, cache lines per unit,
# whether the lines include a write-allocate (a stored array not read
# anyway), arithmetic instructions per iteration (an FMA counted once: one
# add or one multiply takes a whole instruction slot too)
_ECM_KERNELS = (
    ("sum", "s += a[i]", 1, 1, 0, 1, False, 1),
    ("copy", "a[i] = b[i]", 0, 1, 1, 3, True, 0),
    ("scale", "a[i] = s * b[i]", 1, 1, 1, 3, True, 1),
    ("daxpy", "y[i] = y[i] + s * x[i]", 2, 2, 1, 3, False, 1),
    ("triad", "a[i] = b[i] + s * c[i]", 2, 2, 1, 4, True, 1),
)


def ecm_exercise(seed: int) -> Exercise:
    """Single-core ECM prediction and the saturation core count."""
    rng = np.random.default_rng(seed)
    name, body, flops, loads, stores, lines, allocate, instructions = _ECM_KERNELS[
        int(rng.integers(len(_ECM_KERNELS)))
    ]
    cycles = (
        int(rng.choice([1, 2])),
        int(rng.choice([2, 3])),
        int(rng.choice([3, 4, 5, 6, 8])),
    )
    machine = ecm.Machine(
        name="exercise socket",
        clock_ghz=2.0,
        cores=16,
        flops_per_cycle=16,
        simd_doubles=4,
        loads_per_cycle=2,
        stores_per_cycle=1,
        cycles_per_line=cycles,
        cache_bytes=(32 * 1024, 1024 * 1024, 32 * 1024 * 1024),
    )
    kernel = ecm.EcmKernel(name, flops, loads, stores, (lines,) * 3, instructions)
    pred = ecm.ecm_prediction(kernel, machine)
    t_ol, t_nol = _frac(pred.t_ol), _frac(pred.t_nol)
    transfers = [_frac(t) for t in pred.transfers]
    t_l3, t_ecm = _frac(pred.levels[2]), _frac(pred.t_ecm)
    n_s = pred.saturation_cores
    t_full = max(t_ol, t_nol, *transfers)
    ratio = t_ecm / transfers[2]
    if allocate:
        wa = " (write-allocate included)"
    elif stores:
        wa = " (y is read anyway, so there is no extra write-allocate)"
    else:
        wa = ""
    cost = [f"{c} cycle{'s' if c > 1 else ''}" for c in cycles]

    def unit(t: Fraction) -> str:
        return "cycle" if t == 1 else "cycles"

    return Exercise(
        kind="ecm",
        title="The ECM model",
        question=f"The loop `{body}` (doubles, data in memory) runs on one core. "
        "Per unit of work (8 iterations, one 64-byte cache line per array) the "
        f"core needs $T_{{OL}} = {_show(t_ol)}$ {unit(t_ol)} of arithmetic "
        f"({instructions} arithmetic instruction{'s' if instructions != 1 else ''} "
        "per iteration, a fused multiply-add counted once) and "
        f"$T_{{nOL}} = {_show(t_nol)}$ {unit(t_nol)} of loads and stores. The kernel "
        f"moves {lines} cache line{'s' if lines > 1 else ''} per unit over "
        f"every link{wa}; one line costs {cost[0]} L1–L2, {cost[1]} L2–L3 "
        f"and {cost[2]} L3–memory. Assume no overlap "
        "between the transfers and $T_{nOL}$ (only $T_{OL}$ overlaps). Give "
        "the predicted cycles per unit with the data in L3, with the data in "
        "memory ($T_{ECM}$), and the number of cores $n_s$ at which the memory "
        "bandwidth saturates.",
        fields=(
            Field("t_l3", "cycles per unit, data in L3", t_l3),
            Field(
                "t_ecm",
                "T_ECM (data in memory)",
                t_ecm,
                mistakes=(
                    (
                        t_full,
                        "Here the transfers do not overlap: add T_nOL and all "
                        "transfer times.",
                    ),
                ),
            ),
            Field(
                "n_s",
                "saturation cores n_s",
                Fraction(n_s),
                mistakes=(
                    (
                        Fraction(math.floor(ratio)),
                        "Round up: with ⌊T_ECM / T_L3Mem⌋ cores the memory is "
                        "not yet busy all the time.",
                    ),
                ),
            ),
        ),
        steps=(
            f"Transfers per unit: T_L1L2 = {lines} · {cycles[0]} = "
            f"{_show(transfers[0])}, T_L2L3 = {lines} · {cycles[1]} = "
            f"{_show(transfers[1])}, T_L3Mem = {lines} · {cycles[2]} = "
            f"{_show(transfers[2])} cycles.",
            f"Data in L3: max(T_OL, T_nOL + T_L1L2 + T_L2L3) = max({_show(t_ol)}, "
            f"{_show(t_nol)} + {_show(transfers[0])} + {_show(transfers[1])}) = "
            f"{_show(t_l3)} cycles.",
            "Data in memory: T_ECM = max(T_OL, T_nOL + T_L1L2 + T_L2L3 + "
            f"T_L3Mem) = max({_show(t_ol)}, {_show(t_nol)} + "
            f"{_show(transfers[0])} + {_show(transfers[1])} + "
            f"{_show(transfers[2])}) = {_show(t_ecm)} cycles per unit, "
            f"{_show(t_ecm / 8)} per iteration.",
            f"n cores need T_ECM / n cycles per unit, but the shared memory "
            f"interface needs T_L3Mem = {_show(transfers[2])} whatever n is: "
            f"n_s = ⌈{_show(t_ecm)} / {_show(transfers[2])}⌉ = {n_s}. From there on "
            "the socket runs at the roofline's memory bound.",
        ),
        seed=seed,
        data={"kernel": name, "cycles": cycles},
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    6: {
        "Jacobi and Gauss–Seidel sweep": jacobi_gauss_seidel,
        "one CG step": cg_step,
        "two Newton steps": newton_steps,
        "smoothing factor of damped Jacobi": smoothing_factor_exercise,
        "one regula falsi step": regula_falsi_exercise,
        "one Broyden update": broyden_exercise,
    },
    7: {
        "power iteration step": power_iteration_step,
        "Gershgorin discs": gershgorin_exercise,
        "Givens rotation": givens_exercise,
        "Jacobi rotation": jacobi_rotation_exercise,
    },
    8: {
        "cache lines of access patterns": cache_lines,
        "GFLOP/s of a matrix product": gflops_exercise,
        "tile size for cache blocking": tile_size_exercise,
        "the ECM model": ecm_exercise,
    },
}
