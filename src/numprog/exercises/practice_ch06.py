"""Further practice generators of chapter 6 (see the package docstring).

Hand calculations around iterative methods: the iteration matrices of
Jacobi and Gauss-Seidel and their spectral radii, several Jacobi and
Gauss-Seidel sweeps, the choice of omega in Richardson's iteration, two
steps of steepest descent and of conjugate gradients, the convergence bounds
of both from the eigenvalues of a 2 x 2 matrix, restriction and prolongation
between two grids, a ladder of resistors as a contraction with Banach's
a-priori bound, Newton at a multiple root and the step that repairs it, and
one Newton step for a 2 x 2 system with a chord step after it.

The numbers are drawn so every answer is a small exact fraction. Where the
package has a routine for the task, the answer is its result (converted
with _frac) and the worked steps are recomputed in exact Fraction
arithmetic; the tests check that both agree.
"""

import hashlib
import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _coef,
    _frac,
    _near,
    _pick,
    _shift,
    _show,
)
from numprog.part1.ch06_iterative_methods import iterative as it
from numprog.part1.ch06_iterative_methods import multigrid as mg
from numprog.part1.ch06_iterative_methods import roots as rt

F = Fraction

# Instances that appear in exercises and worked examples elsewhere (a matrix
# with its right-hand side).
# Only SHA-256 digests (first 16 hex digits) of their keys are stored; a
# generator that draws one of them draws again.
_PUBLISHED = frozenset(
    {
        "4e86cf380775fe44",
        "e8b8ed16300d2fba",
    }
)


def _key(kind: str, values) -> str:
    return kind + ":" + ",".join(str(F(v)) for v in values)


def _published(kind: str, values) -> bool:
    """True if the key kind:values (exact fractions) is an excluded instance."""
    digest = hashlib.sha256(_key(kind, values).encode()).hexdigest()[:16]
    return digest in _PUBLISHED


def _small(*values, den: int = 1000, size: float = 1e4) -> bool:
    """All values are fractions with denominator <= den and modulus < size."""
    return all(F(v).denominator <= den and abs(F(v)) < size for v in values)


def _ft(x) -> str:
    """A Fraction in LaTeX: 3, -3, \\frac{3}{4}, -\\frac{3}{4}."""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    sign = "-" if x < 0 else ""
    return f"{sign}\\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"


def _fp(x) -> str:
    """_ft in parentheses when negative (for products and powers)."""
    text = _ft(x)
    return f"({text})" if F(x) < 0 else text


def _mt(rows) -> str:
    """A matrix of Fractions as a LaTeX pmatrix (entries as p/q)."""
    body = r" \\ ".join(" & ".join(_show(F(x)) for x in row) for row in rows)
    return r"\begin{pmatrix}" + body + r"\end{pmatrix}"


def _vt(v) -> str:
    """A column vector as a LaTeX pmatrix."""
    return _mt([[x] for x in v])


def _tup(v) -> str:
    return "(" + ", ".join(_show(F(x)) for x in v) + ")"


def _mul(A, x):
    return [sum((F(a) * F(b) for a, b in zip(row, x, strict=True)), F(0)) for row in A]


def _dot(u, v) -> Fraction:
    return sum((F(a) * F(b) for a, b in zip(u, v, strict=True)), F(0))


def _sub(u, v):
    return [F(a) - F(b) for a, b in zip(u, v, strict=True)]


def _axpy(alpha, x, y):
    """y + alpha x."""
    return [F(b) + F(alpha) * F(a) for a, b in zip(x, y, strict=True)]


def _fracs(v) -> tuple[Fraction, ...]:
    return tuple(_frac(x) for x in v)


# --------------------------------------------------------------------------
# splitting methods
# --------------------------------------------------------------------------


def jacobi_gs_convergence(seed: int) -> Exercise:
    """Iteration matrices and spectral radii of Jacobi and Gauss-Seidel, 2 x 2."""
    rng = np.random.default_rng(seed)
    while True:
        a, d = (int(_pick(rng, [-4, -3, -2, 2, 3, 4, 5])) for _ in range(2))
        b, c = (int(_pick(rng, [-6, -4, -3, -2, -1, 1, 2, 3, 4, 6])) for _ in range(2))
        q = F(b * c, a * d)  # rho_J^2 = rho_GS = |q|
        if abs(q) != 1 and abs(q) < 4:
            break
    A = np.array([[a, b], [c, d]], dtype=float)
    GJ = it.iteration_matrix(A, "jacobi")
    GG = it.iteration_matrix(A, "gauss_seidel")
    rho_j2 = _frac(it.spectral_radius(GJ) ** 2)
    rho_gs = _frac(it.spectral_radius(GG))
    gj = (_frac(GJ[0, 1]), _frac(GJ[1, 0]))
    gg = _frac(GG[1, 1])
    conv = "yes" if rho_gs < 1 else "no"
    return Exercise(
        kind="jacobi_gs_convergence",
        title="Convergence of Jacobi and Gauss–Seidel",
        data={"A": [[a, b], [c, d]]},
        question=f"Let $A = {_mt([[a, b], [c, d]])}$. The Jacobi iteration "
        "matrix is $G_J = I - D^{-1}A$, the Gauss–Seidel one "
        "$G_{GS} = I - (D + L)^{-1}A$. Give the off-diagonal entries "
        "$g_{12}, g_{21}$ of $G_J$, the entry $(G_{GS})_{22}$, the squared "
        "spectral radius $\\rho(G_J)^2$, the spectral radius $\\rho(G_{GS})$, "
        "and say whether the two methods converge for every start vector "
        "(yes/no).",
        fields=(
            Field(
                "gj",
                "$g_{12}, g_{21}$ of $G_J$",
                gj,
                "vector",
                mistakes=(
                    (
                        (-gj[0], -gj[1]),
                        "G = I − D⁻¹A: the off-diagonal entries are −a₁₂/a₁₁ "
                        "and −a₂₁/a₂₂, with a minus sign.",
                    ),
                ),
            ),
            Field("gg", "$(G_{GS})_{22}$", gg),
            Field(
                "rj2",
                "$\\rho(G_J)^2$",
                rho_j2,
                mistakes=(
                    (
                        q,
                        "The eigenvalues of G_J solve λ² = a₁₂a₂₁/(a₁₁a₂₂); "
                        "ρ is their largest modulus, so take the absolute value.",
                    ),
                ),
            ),
            Field(
                "rgs",
                "$\\rho(G_{GS})$",
                rho_gs,
                mistakes=((q, "A spectral radius is a modulus: take |·|."),),
            ),
            Field("conv", "both converge?", conv, "choice", options=("yes", "no")),
        ),
        steps=(
            f"$D^{{-1}}A$ has the rows $(1, {_ft(F(b, a))})$ and "
            f"$({_ft(F(c, d))}, 1)$, so $G_J = I - D^{{-1}}A$ has zeros on the "
            f"diagonal and $g_{{12}} = {_ft(gj[0])}$, $g_{{21}} = {_ft(gj[1])}$.",
            f"The eigenvalues of $G_J$ solve $\\lambda^2 = g_{{12}} g_{{21}} = "
            f"{_ft(q)}$, so $\\rho(G_J)^2 = {_ft(abs(q))}$"
            + (" (two imaginary eigenvalues)." if q < 0 else "."),
            "Gauss–Seidel: $x^{(k+1)}_1 = (b_1 - a_{12} x^{(k)}_2) / a_{11}$ "
            "and $x^{(k+1)}_2 = (b_2 - a_{21} x^{(k+1)}_1) / a_{22}$. The errors "
            "obey $e^{(k+1)}_1 = g_{12} e^{(k)}_2$ and "
            "$e^{(k+1)}_2 = g_{21} e^{(k+1)}_1 = g_{21} g_{12} e^{(k)}_2$, "
            f"so $G_{{GS}} = {_mt([[0, gj[0]], [0, gg]])}$ with the eigenvalues "
            f"$0$ and ${_ft(gg)}$.",
            f"$\\rho(G_{{GS}}) = {_ft(rho_gs)} = \\rho(G_J)^2$: for a "
            "$2 \\times 2$ matrix both methods converge or both diverge, and "
            "Gauss–Seidel gains twice as many digits per step. Here "
            + (
                "$\\rho < 1$: both converge."
                if conv == "yes"
                else "$\\rho > 1$: both diverge."
            )
            + " From $3 \\times 3$ on there are matrices where only one of "
            "them converges.",
        ),
        seed=seed,
    )


def _diag_dominant_3x3(rng):
    A = rng.integers(-1, 2, size=(3, 3)).astype(int)
    np.fill_diagonal(A, rng.choice([2, 4], size=3))
    return A


def jacobi_gs_sweeps(seed: int) -> Exercise:
    """Two Jacobi and two Gauss-Seidel sweeps for a 3 x 3 system."""
    rng = np.random.default_rng(seed)
    while True:
        A = _diag_dominant_3x3(rng)
        xs = rng.integers(-2, 3, size=3)
        if not xs.any():
            continue
        b = A @ xs
        if _published("sweeps", [*A.ravel(), *b]):
            continue
        Af = [[F(int(v)) for v in row] for row in A]
        J = [[F(0)] * 3]
        for _ in range(2):
            x = J[-1]
            J.append(
                [
                    (b[i] - sum(Af[i][j] * x[j] for j in range(3) if j != i)) / Af[i][i]
                    for i in range(3)
                ]
            )
        G = [[F(0)] * 3]
        for _ in range(2):
            x = list(G[-1])
            for i in range(3):
                x[i] = (b[i] - sum(Af[i][j] * x[j] for j in range(3) if j != i)) / Af[
                    i
                ][i]
            G.append(x)
        err_j = max(abs(J[2][i] - xs[i]) for i in range(3))
        err_g = max(abs(G[2][i] - xs[i]) for i in range(3))
        exact = [F(int(v)) for v in xs]
        reached = any(v == exact for v in (J[1], J[2], G[1], G[2]))
        kw = {"tol": 0.0, "maxiter": 2, "keep_iterates": True}
        Jp = it.jacobi(A.astype(float), b.astype(float), **kw).iterates
        Gp = it.gauss_seidel(A.astype(float), b.astype(float), **kw).iterates
        # the solver stops early once a rounded iterate is exact: redraw
        if (
            err_j != err_g
            and not reached
            and len(Jp) == 3
            and len(Gp) == 3
            and _small(*J[1], *J[2], *G[1], *G[2], den=256)
        ):
            break
    closer = "Jacobi" if err_j < err_g else "Gauss–Seidel"

    def vfield(name, label, value, other, hint):
        return Field(name, label, value, "vector", mistakes=((other, hint),))

    jac_hint = (
        "That is the Gauss–Seidel value: Jacobi computes every component from "
        "the old vector only."
    )
    gs_hint = (
        "That is the Jacobi value: Gauss–Seidel uses each new component at "
        "once in the following rows."
    )
    return Exercise(
        kind="jacobi_gs_sweeps",
        title="Two Jacobi and two Gauss–Seidel sweeps",
        data={"A": A.tolist(), "b": b.tolist(), "x_star": xs.tolist()},
        question=f"Solve $Ax = b$ with $A = {_mt(A)}$ and $b = {_vt(b)}$ "
        "iteratively from $x^{(0)} = 0$: two Jacobi sweeps and two "
        "Gauss–Seidel sweeps. Give $x^{(1)}$ and $x^{(2)}$ of both methods. "
        f"The exact solution is $x^* = {_vt(xs)}$: which method is closer to "
        "it after two sweeps in the maximum norm (Jacobi/Gauss–Seidel)?",
        fields=(
            vfield("J1", "Jacobi $x^{(1)}$", _fracs(Jp[1]), tuple(G[1]), jac_hint),
            vfield("J2", "Jacobi $x^{(2)}$", _fracs(Jp[2]), tuple(G[2]), jac_hint),
            vfield("G1", "Gauss–Seidel $x^{(1)}$", _fracs(Gp[1]), tuple(J[1]), gs_hint),
            vfield("G2", "Gauss–Seidel $x^{(2)}$", _fracs(Gp[2]), tuple(J[2]), gs_hint),
            Field(
                "closer",
                "closer to $x^*$",
                closer,
                "choice",
                options=("Jacobi", "Gauss–Seidel"),
            ),
        ),
        steps=(
            "Row $i$ is solved for $x_i$: the new $x_i = (b_i - \\sum_{j \\ne i} "
            "a_{ij} x_j) / a_{ii}$, so that equation $i$ holds exactly for the "
            "current values of the other components.",
            f"Jacobi uses the old vector in all three rows: $x^{{(1)}} = "
            f"{_vt(J[1])}$, $x^{{(2)}} = {_vt(J[2])}$.",
            f"Gauss–Seidel overwrites $x_1$ first and uses it in rows 2 and 3, "
            f"then $x_2$ in row 3: $x^{{(1)}} = {_vt(G[1])}$, "
            f"$x^{{(2)}} = {_vt(G[2])}$.",
            f"Errors in the maximum norm after two sweeps: Jacobi ${_ft(err_j)}$, "
            f"Gauss–Seidel ${_ft(err_g)}$, so {closer} is closer.",
        ),
        seed=seed,
    )


def _integer_eigen_matrix(rng):
    """A 2 x 2 integer matrix S diag(l1, l2) S^-1 with det S = 1."""
    while True:
        lam = sorted(
            int(v) for v in rng.choice([1, 2, 3, 4, 5, 6], size=2, replace=False)
        )
        k, m = int(_pick(rng, [-2, -1, 1, 2])), int(_pick(rng, [-1, 0, 1]))
        S = np.array([[1, k], [0, 1]]) @ np.array([[1, 0], [m, 1]])
        Sinv = np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]])
        A = S @ np.diag(lam) @ Sinv
        if np.max(np.abs(A)) <= 9:
            return A.astype(int), lam


def richardson_steps(seed: int) -> Exercise:
    """Richardson's iteration: which omega works, which is best, what it gains."""
    rng = np.random.default_rng(seed)
    while True:
        A, (l1, l2) = _integer_eigen_matrix(rng)
        k = int(_pick(rng, [2, 2, 4]))
        best = F(2, l1 + l2)
        rho = F(l2 - l1, l1 + l2)
        if _small(rho**k):
            break
    Ad = A.astype(float)
    G = it.iteration_matrix(Ad, "richardson", float(best))
    rho_lib = _frac(it.spectral_radius(G))
    # k is even and both eigenvalues of G have modulus rho: G^k = rho^k I
    c_lib = _frac(np.linalg.matrix_power(G, k)[0, 0])
    pair = (F(1, l2), F(1, l1))
    tr, det = l1 + l2, l1 * l2
    return Exercise(
        kind="richardson_steps",
        title="Richardson's iteration: choosing ω",
        data={"A": A.tolist(), "k": k},
        question="Richardson's iteration $x^{(j+1)} = x^{(j)} + "
        "\\omega\\,(b - Ax^{(j)})$ is applied to a system with "
        f"$A = {_mt(A)}$. The right-hand side does not matter here. Give the "
        "eigenvalues of $A$ in increasing order; the number "
        "$\\omega_{max}$ such that the iteration converges for every start "
        "exactly if $0 < \\omega < \\omega_{max}$; the best constant "
        "$\\omega^*$, which makes $\\rho(I - \\omega A)$ smallest; and "
        "$\\rho(I - \\omega^* A)$. With $\\omega^*$ the error after "
        f"${k}$ steps is a multiple $e^{{({k})}} = c\\,e^{{(0)}}$ of the "
        "starting error, for every start: give $c$. Finally, $\\omega$ may "
        "change from step to step. Then two steps are enough to reach the "
        "solution from every start: give the two values of $\\omega$ in "
        "increasing order.",
        fields=(
            Field("lam", "eigenvalues of $A$", (F(l1), F(l2)), "vector"),
            Field(
                "wmax",
                "$\\omega_{max}$",
                F(2, l2),
                mistakes=(
                    (
                        F(1, l2),
                        "1 − ωλ may be negative: |1 − ωλ| < 1 holds up to ωλ = 2.",
                    ),
                    (
                        F(2, l1),
                        "Every eigenvalue needs |1 − ωλ| < 1; the largest one "
                        "gives the tightest limit.",
                    ),
                ),
            ),
            Field(
                "best",
                "$\\omega^*$",
                best,
                mistakes=(
                    (
                        F(1, l2),
                        "That removes the error of λ_max but is slow for λ_min: "
                        "balance the two factors.",
                    ),
                    (
                        F(1, l1 + l2),
                        "Solve 1 − ωλ_min = −(1 − ωλ_max): a factor 2 is missing.",
                    ),
                ),
            ),
            Field(
                "rho",
                "$\\rho(I - \\omega^* A)$",
                rho_lib,
                mistakes=(
                    (
                        -rho,
                        "A spectral radius is a modulus: take the absolute value.",
                    ),
                    (
                        max(best * l1, best * l2),
                        "That is the spectral radius of ωA; the error is "
                        "multiplied by I − ωA.",
                    ),
                ),
            ),
            Field(
                "c",
                "$c$",
                c_lib,
                mistakes=(
                    (rho, f"That is one step; {k} steps multiply {k} factors."),
                    (k * rho, "The factors multiply, they do not add up."),
                ),
            ),
            Field(
                "pair",
                "two values of $\\omega$",
                pair,
                "vector",
                mistakes=(
                    (
                        (best, best),
                        "With ω* in both steps the error is only multiplied by "
                        "ρ². Let each step remove one eigenvector.",
                    ),
                    (
                        (F(1, l1), F(1, l2)),
                        "The right values, but in increasing order.",
                    ),
                ),
            ),
        ),
        steps=(
            f"$\\lambda^2 - {tr}\\lambda + {det} = 0$ (trace and determinant) "
            f"gives $\\lambda_{{min}} = {l1}$ and $\\lambda_{{max}} = {l2}$.",
            "The error satisfies $e^{(j+1)} = (I - \\omega A)\\,e^{(j)}$. The "
            "part of it along an eigenvector is multiplied by "
            "$1 - \\omega\\lambda$, and $|1 - \\omega\\lambda| < 1$ means "
            "$0 < \\omega < 2/\\lambda$. The largest eigenvalue decides: "
            f"$\\omega_{{max}} = {_ft(F(2, l2))}$.",
            "The larger of the two moduli is smallest where they are equal: "
            "$1 - \\omega\\lambda_{min} = -(1 - \\omega\\lambda_{max})$, so "
            "$\\omega^* = 2/(\\lambda_{min} + \\lambda_{max}) = "
            f"{_ft(best)}$ and $\\rho = 1 - {_ft(best)} \\cdot {l1} = {_ft(rho)}$.",
            f"The two factors are now ${_ft(rho)}$ and ${_ft(-rho)}$. An even "
            "number of steps removes the sign, so both parts of the error are "
            f"multiplied by $c = ({_ft(rho)})^{k} = {_ft(rho**k)}$.",
            "A step with $\\omega = 1/\\lambda$ multiplies the part that belongs "
            "to $\\lambda$ by 0. One step for each eigenvalue, in any order, "
            f"leaves no error: $\\omega = {_ft(pair[0])}$ and ${_ft(pair[1])}$. "
            "For an $n \\times n$ matrix this takes $n$ steps and all "
            "eigenvalues; Krylov methods such as CG get there without knowing "
            "them.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# gradient methods
# --------------------------------------------------------------------------


def _spd_2x2(rng):
    while True:
        a, c = (int(v) for v in rng.integers(1, 7, size=2))
        bb = int(rng.integers(-3, 4))
        if a * c - bb * bb > 0:
            b = [int(v) for v in rng.integers(-4, 5, size=2)]
            if any(b):
                return [[a, bb], [bb, c]], b


def steepest_descent_two_steps(seed: int) -> Exercise:
    """Two steps of steepest descent on a 2 x 2 SPD system from x0 = 0."""
    rng = np.random.default_rng(seed)
    while True:
        A, b = _spd_2x2(rng)
        if _published("sd", [*A[0], *A[1], *b]):
            continue
        r0 = [F(v) for v in b]
        a0 = _dot(r0, r0) / _dot(r0, _mul(A, r0))
        x1 = _axpy(a0, r0, [F(0), F(0)])
        r1 = _sub(b, _mul(A, x1))
        if not any(r1):
            continue  # b is an eigenvector: done in one step
        a1 = _dot(r1, r1) / _dot(r1, _mul(A, r1))
        x2 = _axpy(a1, r1, x1)
        if _small(a0, a1, *x1, *r1, *x2, den=1000):
            break
    run = it.steepest_descent(np.array(A, float), np.array(b, float), tol=0.0,
                              maxiter=2, keep_iterates=True)  # fmt: skip
    X = run.iterates
    flipped = _dot(r0, _mul(A, r0)) / _dot(r0, r0)
    return Exercise(
        kind="steepest_descent_two_steps",
        title="Two steps of steepest descent",
        data={"A": A, "b": b},
        question=f"Minimise $f(x) = \\frac{{1}}{{2}} x^T A x - b^T x$ for "
        f"$A = {_mt(A)}$ and $b = {_vt(b)}$ by steepest descent from "
        "$x^{(0)} = 0$: with $r^{(k)} = b - Ax^{(k)}$, "
        "$\\alpha_k = r^{(k)T} r^{(k)} / r^{(k)T} A r^{(k)}$ and "
        "$x^{(k+1)} = x^{(k)} + \\alpha_k r^{(k)}$. Give $\\alpha_0$, $x^{(1)}$, "
        "$r^{(1)}$, $\\alpha_1$ and $x^{(2)}$.",
        fields=(
            Field(
                "a0",
                "$\\alpha_0$",
                a0,
                mistakes=(
                    (
                        flipped,
                        "The fraction is upside down: α = rᵀr / rᵀAr.",
                    ),
                ),
            ),
            Field(
                "x1",
                "$x^{(1)}$",
                _fracs(X[1]),
                "vector",
                mistakes=(
                    (
                        tuple(-v for v in x1),
                        "The residual b − Ax is the negative gradient: step along +r.",
                    ),
                ),
            ),
            Field(
                "r1",
                "$r^{(1)}$",
                tuple(r1),
                "vector",
                mistakes=(
                    (tuple(-v for v in r1), "The residual is b − Ax, not Ax − b."),
                ),
            ),
            Field("a1", "$\\alpha_1$", a1),
            Field("x2", "$x^{(2)}$", _fracs(X[2]), "vector"),
        ),
        steps=(
            f"$r^{{(0)}} = b = {_vt(r0)}$, $Ar^{{(0)}} = {_vt(_mul(A, r0))}$, "
            f"$\\alpha_0 = {_ft(_dot(r0, r0))} / {_fp(_dot(r0, _mul(A, r0)))} "
            f"= {_ft(a0)}$, $x^{{(1)}} = {_vt(x1)}$.",
            f"$r^{{(1)}} = b - Ax^{{(1)}} = {_vt(r1)}$. It is orthogonal to "
            "$r^{(0)}$: the line search stops where the new gradient is "
            "perpendicular to the old direction.",
            f"$Ar^{{(1)}} = {_vt(_mul(A, r1))}$, $\\alpha_1 = "
            f"{_ft(_dot(r1, r1))} / {_fp(_dot(r1, _mul(A, r1)))} = {_ft(a1)}$, "
            f"$x^{{(2)}} = x^{{(1)}} + \\alpha_1 r^{{(1)}} = {_vt(x2)}$.",
            "The step length comes from setting the derivative of "
            "$f(x + \\alpha r)$ in $\\alpha$ to zero: "
            "$-r^T r + \\alpha\\, r^T A r = 0$.",
        ),
        seed=seed,
    )


def cg_two_steps(seed: int) -> Exercise:
    """Both CG steps on a 2 x 2 SPD system: x2 is the exact solution."""
    rng = np.random.default_rng(seed)
    while True:
        A, b = _spd_2x2(rng)
        if _published("sd", [*A[0], *A[1], *b]):
            continue
        r0 = [F(v) for v in b]
        p0 = list(r0)
        a0 = _dot(r0, r0) / _dot(p0, _mul(A, p0))
        x1 = _axpy(a0, p0, [F(0), F(0)])
        r1 = _axpy(-a0, _mul(A, p0), r0)
        if not any(r1):
            continue
        beta = _dot(r1, r1) / _dot(r0, r0)
        p1 = _axpy(beta, p0, r1)
        a1 = _dot(r1, r1) / _dot(p1, _mul(A, p1))
        x2 = _axpy(a1, p1, x1)
        # steepest descent's second step, for the hint
        s1 = _dot(r1, r1) / _dot(r1, _mul(A, r1))
        sd2 = _axpy(s1, r1, x1)
        # steepest descent's x2 (a listed mistake) must not pass as a decimal
        if _small(a0, beta, a1, *x1, *r1, *p1, *x2, den=1000) and not (
            _near(tuple(sd2), tuple(x2)) or _near(1 / beta, beta)
        ):
            break
    run = it.cg(np.array(A, float), np.array(b, float), tol=0.0, maxiter=2,
                keep_iterates=True, keep_directions=True)  # fmt: skip
    return Exercise(
        kind="cg_two_steps",
        title="Two steps of conjugate gradients",
        data={"A": A, "b": b},
        question=f"Run CG for $Ax = b$, $A = {_mt(A)}$, $b = {_vt(b)}$, from "
        "$x_0 = 0$ ($r_0 = p_0 = b$). Step: $\\alpha_k = r_k^T r_k / p_k^T A p_k$, "
        "$x_{k+1} = x_k + \\alpha_k p_k$, $r_{k+1} = r_k - \\alpha_k A p_k$, "
        "$\\beta_k = r_{k+1}^T r_{k+1} / r_k^T r_k$, "
        "$p_{k+1} = r_{k+1} + \\beta_k p_k$. Give $x_1$, $r_1$, $\\beta_0$, "
        "$p_1$ and $x_2$.",
        fields=(
            Field("x1", "$x_1$", _fracs(run.iterates[1]), "vector"),
            Field("r1", "$r_1$", _fracs(run.residual_vectors[1]), "vector"),
            Field(
                "beta",
                "$\\beta_0$",
                beta,
                mistakes=(
                    (
                        1 / beta,
                        "β₀ = r₁ᵀr₁ / r₀ᵀr₀: the new residual is in the numerator.",
                    ),
                ),
            ),
            Field("p1", "$p_1$", _fracs(run.directions[1]), "vector"),
            Field(
                "x2",
                "$x_2$",
                _fracs(run.iterates[2]),
                "vector",
                mistakes=(
                    (
                        tuple(sd2),
                        "That is steepest descent's second step: CG walks along "
                        "p₁ = r₁ + β₀p₀, not along r₁.",
                    ),
                ),
            ),
        ),
        steps=(
            f"$Ap_0 = {_vt(_mul(A, p0))}$, $\\alpha_0 = {_ft(_dot(r0, r0))} / "
            f"{_fp(_dot(p0, _mul(A, p0)))} = {_ft(a0)}$, $x_1 = {_vt(x1)}$, "
            f"$r_1 = r_0 - \\alpha_0 A p_0 = {_vt(r1)}$ (the first step equals "
            "steepest descent's).",
            f"$\\beta_0 = {_ft(_dot(r1, r1))} / {_ft(_dot(r0, r0))} = {_ft(beta)}$, "
            f"$p_1 = r_1 + \\beta_0 p_0 = {_vt(p1)}$; check $p_1^T A p_0 = 0$.",
            f"$\\alpha_1 = {_ft(_dot(r1, r1))} / {_fp(_dot(p1, _mul(A, p1)))} = "
            f"{_ft(a1)}$, $x_2 = x_1 + \\alpha_1 p_1 = {_vt(x2)}$.",
            "$Ax_2 = b$: with two $A$-conjugate directions in $\\mathbb{R}^2$ "
            "CG is done after $n = 2$ steps (in exact arithmetic).",
        ),
        seed=seed,
    )


def _is_square(q: Fraction) -> bool:
    return all(round(np.sqrt(v)) ** 2 == v for v in (q.numerator, q.denominator))


def _square_ratio_spd() -> list[tuple[int, int, int, int, int]]:
    """Symmetric [[a, b], [b, c]] with integer eigenvalues l1 < l2, l2/l1 a square."""
    out = []
    for a in range(1, 26):
        for c in range(1, 26):
            for b in range(-12, 13):
                disc = (a - c) ** 2 + 4 * b * b
                root = round(np.sqrt(disc))
                if b == 0 or root * root != disc or (a + c - root) % 2:
                    continue
                l1, l2 = (a + c - root) // 2, (a + c + root) // 2
                if l1 <= 0:
                    continue
                kappa = F(l2, l1)
                # q = (kappa - 1)/(kappa + 1) with q^2 still a small fraction
                q = (kappa - 1) / (kappa + 1)
                if _is_square(kappa) and q.denominator**2 <= 1000:
                    out.append((a, b, c, l1, l2))
    return out


_SQUARE_RATIO_SPD = _square_ratio_spd()


def descent_rate_bounds(seed: int) -> Exercise:
    """Error bounds of steepest descent and CG from the eigenvalues, 2 x 2 SPD."""
    rng = np.random.default_rng(seed)
    a, b, c, l1, l2 = _SQUARE_RATIO_SPD[int(rng.integers(len(_SQUARE_RATIO_SPD)))]
    q_den = ((F(l2, l1) - 1) / (F(l2, l1) + 1)).denominator
    k = int(rng.integers(2, 4)) if q_den**3 <= 1000 else 2
    A = [[a, b], [b, c]]
    lam = np.linalg.eigvalsh(np.array(A, float))
    lmin, lmax = _frac(lam[0]), _frac(lam[1])
    kappa = lmax / lmin
    q_sd = (kappa - 1) / (kappa + 1)
    root = F(round(np.sqrt(kappa.numerator)), round(np.sqrt(kappa.denominator)))
    q_cg = (root - 1) / (root + 1)
    return Exercise(
        kind="descent_rate_bounds",
        title="Convergence bounds of steepest descent and CG",
        data={"A": A, "k": k},
        question=f"The matrix $A = {_mt(A)}$ is symmetric positive definite. "
        "Give its eigenvalues $\\lambda_{min} < \\lambda_{max}$ and its condition "
        "number $\\kappa = \\lambda_{max} / \\lambda_{min}$. In the energy norm "
        "$\\|e\\|_A = \\sqrt{e^T A e}$ every steepest-descent step shrinks the error "
        "by at least the factor $q = (\\kappa - 1)/(\\kappa + 1)$: give $q$ and the "
        f"guaranteed factor $q^{k}$ after {k} steps. CG's bound "
        "$\\|e_k\\|_A \\leq 2\\,q_{CG}^k\\,\\|e_0\\|_A$ has "
        "$q_{CG} = (\\sqrt{\\kappa} - 1)/(\\sqrt{\\kappa} + 1)$: give $q_{CG}$.",
        fields=(
            Field("lmin", "$\\lambda_{min}$", lmin),
            Field("lmax", "$\\lambda_{max}$", lmax),
            Field(
                "kappa",
                "$\\kappa$",
                kappa,
                mistakes=((1 / kappa, "κ = λmax / λmin is at least 1."),),
            ),
            Field(
                "q",
                "$q$",
                q_sd,
                mistakes=(
                    (1 / q_sd, "Upside down: q = (κ − 1)/(κ + 1) is below 1."),
                    (
                        (root - 1) / (root + 1),
                        "That is CG's factor with √κ; steepest descent has κ.",
                    ),
                ),
            ),
            Field(
                "qk",
                f"$q^{k}$",
                q_sd**k,
                mistakes=(
                    (q_sd, f"After {k} steps the factor is q to the power {k}."),
                ),
            ),
            Field(
                "q_cg",
                "$q_{CG}$",
                q_cg,
                mistakes=((q_sd, "CG's factor uses √κ, not κ."),),
            ),
        ),
        steps=(
            f"Characteristic polynomial $\\lambda^2 - {a + c}\\lambda + "
            f"{_fp(a * c - b * b)} = 0$, roots $\\lambda_{{min}} = {l1}$ and "
            f"$\\lambda_{{max}} = {l2}$, so $\\kappa = {_ft(kappa)}$.",
            f"$q = ({_ft(kappa)} - 1)/({_ft(kappa)} + 1) = {_ft(q_sd)}$ and "
            f"$q^{k} = {_ft(q_sd**k)}$.",
            f"$\\sqrt{{\\kappa}} = {_ft(root)}$, $q_{{CG}} = ({_ft(root)} - 1)/"
            f"({_ft(root)} + 1) = {_ft(q_cg)}$: smaller than $q$, because "
            "CG's rate depends on $\\sqrt{\\kappa}$ and steepest descent's on "
            "$\\kappa$.",
            "Steepest descent is at least as good as Richardson's step "
            "$\\alpha = 2/(\\lambda_{min} + \\lambda_{max})$, which multiplies every "
            "eigencomponent of the error by at most $q$ in modulus.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# multigrid: moving vectors between grids
# --------------------------------------------------------------------------


def restrict_prolong(seed: int) -> Exercise:
    """Full weighting, injection and linear interpolation on 7 / 3 points."""
    rng = np.random.default_rng(seed)
    while True:
        r = [int(v) for v in rng.integers(-6, 7, size=7)]
        ec = [int(v) for v in rng.integers(-5, 6, size=3)]
        if any(r[0::2]) and any(v % 2 for v in ec):
            break
    fw = _fracs(mg.restrict_1d(r))
    inj = _fracs(mg.restrict_1d(r, "injection"))
    pro = _fracs(mg.prolong_1d(ec))
    fw_x = [F(r[2 * j] + 2 * r[2 * j + 1] + r[2 * j + 2], 4) for j in range(3)]
    no_div = tuple(4 * v for v in fw_x)
    mean3 = tuple(F(r[2 * j] + r[2 * j + 1] + r[2 * j + 2], 3) for j in range(3))
    even = tuple(F(r[2 * j]) for j in range(3))
    copy_only = (0, ec[0], 0, ec[1], 0, ec[2], 0)
    no_bc = (
        ec[0],
        ec[0],
        F(ec[0] + ec[1], 2),
        ec[1],
        F(ec[1] + ec[2], 2),
        ec[2],
        ec[2],
    )
    return Exercise(
        kind="restrict_prolong",
        title="Restriction and prolongation",
        data={"r": r, "ec": ec},
        question="A fine grid with 7 interior points $x_1, \\dots, x_7$ and the "
        "coarse grid of the even points $x_2, x_4, x_6$ (both with zero "
        f"boundary values). Restrict the fine vector $r = {_tup(r)}$ to the "
        "coarse grid with full weighting (stencil $\\frac{1}{4}(1, 2, 1)$) "
        "and with injection, and interpolate the coarse vector "
        f"$e_c = {_tup(ec)}$ linearly to the fine grid.",
        fields=(
            Field(
                "fw",
                "full weighting $r_c$",
                fw,
                "vector",
                mistakes=(
                    (no_div, "Divide by 4: the weights 1, 2, 1 sum to 4."),
                    (mean3, "Full weighting counts the centre twice: (1, 2, 1)/4."),
                ),
            ),
            Field(
                "inj",
                "injection $r_c$",
                inj,
                "vector",
                mistakes=(
                    (
                        even,
                        "The coarse points sit on the even fine points x₂, x₄, x₆.",
                    ),
                ),
            ),
            Field(
                "pro",
                "interpolated $e$ on 7 points",
                pro,
                "vector",
                mistakes=(
                    (
                        tuple(F(v) for v in copy_only),
                        "Points between two coarse points take their mean, they "
                        "are not zero.",
                    ),
                    (
                        tuple(F(v) for v in no_bc),
                        "Next to the boundary the other neighbour is the "
                        "boundary value 0.",
                    ),
                ),
            ),
        ),
        steps=(
            "Coarse point $j$ sits on the fine point $x_{2j}$. Full weighting: "
            "$(r_c)_j = \\frac{1}{4}(r_{2j-1} + 2 r_{2j} + r_{2j+1})$, so "
            f"$r_c = {_tup(fw_x)}$.",
            f"Injection copies $r_2, r_4, r_6$: $r_c = {_tup(inj)}$. It ignores "
            "the neighbours, so an oscillation on the fine grid survives "
            "(aliased to a smooth mode); full weighting averages it away.",
            "Linear interpolation copies the coarse values to $x_2, x_4, x_6$ "
            "and puts the mean of the two neighbours (0 at the boundary) in "
            f"between: $e = {_tup(pro)}$.",
            "Full weighting is $\\frac{1}{2}P^T$ for the interpolation matrix "
            "$P$. It reproduces every linear vector at the coarse points: "
            "$\\frac{1}{4}(r_{2j-1} + 2 r_{2j} + r_{2j+1}) = r_{2j}$. Linear "
            "interpolation of the samples of a linear function is exact at "
            "$x_2, \\dots, x_6$, but at $x_1$ and $x_7$ it interpolates towards "
            "the boundary value 0, so it is exact there only if the function "
            "vanishes at that boundary.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# nonlinear equations
# --------------------------------------------------------------------------


# (R, S) for which R^2 + 4 R S is a square, so that the ladder resistance
# x = R + S x / (S + x) is an integer; every multiple of a pair works too
_LADDERS = ((1, 2), (1, 6), (4, 3), (9, 4), (9, 10), (16, 5), (25, 6))


def _steps_needed(L: Fraction, first: Fraction, tol: Fraction) -> int:
    """Smallest k >= 0 with L^k first <= tol, for 0 < L < 1."""
    k, bound = 0, first
    while bound > tol:
        k, bound = k + 1, bound * L
    return k


def fixed_point_check(seed: int) -> Exercise:
    """An infinite ladder of resistors: a contraction and its a-priori bound."""
    rng = np.random.default_rng(seed)
    while True:
        R, S = _pick(rng, _LADDERS)
        scale = int(rng.integers(1, max(2, 25 // R + 1)))
        R, S = scale * R, scale * S
        tol = F(1, int(_pick(rng, [10, 20, 50, 100, 200, 500, 1000])))

        def g(x, R=R, S=S):
            return R + F(S) * x / (S + x)

        def dg(x, S=S):
            return F(S * S) / (S + x) ** 2

        a, b = F(R), F(R + S)
        image = (g(a), g(b))
        L = dg(a)
        star = F(R + math.isqrt(R * R + 4 * R * S), 2)
        x0, x1 = b, g(b)
        first = abs(x1 - x0) / (1 - L)
        k = _steps_needed(L, first, tol)
        # not a matter of rounding
        clear = first * L**k <= F(99, 100) * tol and (
            first * L ** (k - 1) >= F(101, 100) * tol
        )
        if clear and 3 <= k <= 25 and _small(*image, L, dg(star)):
            break
    chk = rt.contraction_check(
        lambda x: R + S * x / (S + x), float(a), float(b),
        dg=lambda x: S**2 / (S + x) ** 2,
    )  # fmt: skip
    before, after = (chk.a_priori_bound(j, float(x1 - x0)) for j in (k - 1, k))
    no_quotient = _steps_needed(L, abs(x1 - x0), tol)
    local = _steps_needed(dg(star), abs(x1 - x0) / (1 - dg(star)), tol)
    return Exercise(
        kind="fixed_point_check",
        title="A resistor ladder as a fixed point",
        data={"R": R, "S": S, "tol": tol},
        question="A ladder circuit is built from identical sections: a resistor "
        f"$R = {R}$ in series, then a resistor $S = {S}$ across the two wires (all "
        "values in ohms). "
        "If the rest of the ladder has the resistance $x$, putting one more "
        "section in front of it gives $g(x) = R + \\frac{S\\,x}{S + x}$, so "
        "$x_{k+1} = g(x_k)$ adds one section per step. Start with one section "
        f"that is open at its end, $x_0 = R + S = {R + S}$. Give the image "
        "$[g(R), g(R + S)]$ of the interval $[R, R + S]$ under the increasing "
        "function $g$; the largest slope $L = \\max |g'|$ on this interval; the "
        "resistance $x^*$ of the infinite ladder; and the smallest $k$ for "
        "which the a-priori bound "
        "$|x_k - x^*| \\leq \\frac{L^k}{1 - L}\\,|x_1 - x_0|$ guarantees an "
        f"error of at most ${_ft(tol)}$. By which factor does the error really "
        "shrink per section in the long run?",
        fields=(
            Field("image", "$g(R), g(R + S)$", _fracs(chk.image), "vector"),
            Field(
                "L",
                "$L$",
                _frac(chk.lipschitz),
                mistakes=(
                    (
                        dg(b),
                        "g'(x) = S²/(S + x)² decreases: its maximum is at the "
                        "left end x = R.",
                    ),
                    (
                        F(S, S + R),
                        "Square it: the derivative of S x/(S + x) is S²/(S + x)².",
                    ),
                    (
                        dg(star),
                        "That is the slope at x*; L is the largest slope on the "
                        "whole interval.",
                    ),
                ),
            ),
            Field(
                "star",
                "$x^*$",
                star,
                mistakes=(
                    (
                        R - star,
                        "That root of x² − R x − R S = 0 is negative; a "
                        "resistance is positive.",
                    ),
                    (x1, "That is the ladder with two sections, not the limit."),
                ),
            ),
            Field(
                "k",
                "smallest $k$",
                F(k),
                mistakes=(
                    (F(no_quotient), "Do not forget the factor 1/(1 − L)."),
                    (
                        F(local),
                        "The bound needs the L of the whole interval, not the "
                        "slope at x*.",
                    ),
                    (F(k - 1), "For this k the bound is still too large."),
                ),
            ),
            Field(
                "q",
                "long-run factor",
                dg(star),
                mistakes=(
                    (
                        L,
                        "L is the worst case on the interval; near the limit the "
                        "slope at x* counts.",
                    ),
                ),
            ),
        ),
        steps=(
            f"$g(R) = {R} + {_ft(F(R * S, R + S))} = {_ft(image[0])}$ and "
            f"$g(R + S) = {R} + {_ft(F(S * (R + S), R + 2 * S))} = "
            f"{_ft(image[1])}$. The image lies inside $[{R}, {R + S}]$: $g$ maps "
            "the interval into itself.",
            "$g'(x) = \\frac{S^2}{(S + x)^2}$ is positive and decreasing, so $L = "
            f"g'(R) = ({S}/{S + R})^2 = {_ft(L)} < 1$. Both "
            "conditions of Banach's theorem hold: there is exactly one fixed "
            "point in the interval, and the ladder converges to it.",
            f"$x = g(x)$ means $x^2 - R\\,x - R\\,S = 0$, here $x^2 - {_coef(R)}x - "
            f"{R * S} = 0$ with the positive root $x^* = {_ft(star)}$.",
            f"$x_1 = {_ft(x1)}$, $|x_1 - x_0| = {_ft(abs(x1 - x0))}$ and "
            f"$|x_1 - x_0|/(1 - L) = {_ft(first)}$. The bound is about "
            f"{before:.3g} for $k = {k - 1}$ and {after:.3g} for $k = {k}$, so "
            f"$k = {k}$ is the first one below ${_ft(tol)}$.",
            f"Close to the limit the error is multiplied by $g'(x^*) = "
            f"({S}/{S + star})^2 = {_ft(dg(star))}$ per "
            f"section, less than $L = {_ft(L)}$: the a-priori bound is safe but "
            "pessimistic.",
        ),
        seed=seed,
    )


def newton_multiple_root(seed: int) -> Exercise:
    """Newton at an m-fold root: the error ratio, and the step that repairs it."""
    rng = np.random.default_rng(seed)
    while True:
        m = int(_pick(rng, [2, 2, 3]))
        r = int(rng.integers(-3, 4))
        s = r + int(_pick(rng, [-5, -4, -3, -2, 2, 3, 4, 5]))
        x0 = r + int(_pick(rng, [-3, -2, -1, 1, 2, 3]))

        def step(x, m=m, r=r, s=s):
            """f / f' for f = (x - r)^m (x - s)."""
            return (x - r) * (x - s) / (m * (x - s) + (x - r))

        if F(x0 - r, s - r) >= 1:  # at s or beyond it, Newton runs to s
            continue
        if m * (x0 - s) + (x0 - r) == 0:
            continue
        x1 = F(x0) - step(F(x0))
        if x1 in (r, s) or m * (x1 - s) + (x1 - r) == 0:
            continue
        x2 = x1 - step(x1)
        q1, q2 = (x1 - r) / (x0 - r), (x2 - r) / (x1 - r)
        y1 = F(x0) - m * step(F(x0))
        qy = (y1 - r) / (x0 - r)
        # the plain errors shrink with one sign, the repaired step does better
        if 0 < q1 < 1 and 0 < q2 < 1 and abs(qy) < q1 and _small(x1, x2, q1, q2, y1):
            break

    def f(x):
        return (x - r) ** m * (x - s)

    def df(x):
        return (x - r) ** (m - 1) * (m * (x - s) + (x - r))

    run = rt.newton(f, df, float(x0), tol=0.0, maxiter=2).iterates
    x1_lib, x2_lib = _frac(run[1]), _frac(run[2])
    q_lib = ((x1_lib - r) / (x0 - r), (x2_lib - r) / (x1_lib - r))
    y1_lib = x0 + m * (x1_lib - x0)
    lim = 1 - F(1, m)
    times = {2: "double", 3: "triple"}[m]
    fr, fs = _shift("x", r, "-"), _shift("x", s, "-")
    inner = "" if m == 2 else f"^{m - 1}"
    return Exercise(
        kind="newton_multiple_root",
        title="Newton at a multiple root",
        data={"m": m, "r": r, "s": s, "x0": x0},
        question=f"$f(x) = {fr}^{m}{fs}$ has a {times} root at $r = {r}$. Do two "
        f"steps of Newton's method from $x_0 = {x0}$: give $x_1$ and the error "
        "ratios $\\frac{x_1 - r}{x_0 - r}$ and $\\frac{x_2 - r}{x_1 - r}$. Which "
        "limit does this ratio approach if you go on? The repaired step "
        f"$y = x_0 - {m}\\,f(x_0)/f'(x_0)$ takes the {times} root into account: "
        "give $y$ and its error ratio $\\frac{y - r}{x_0 - r}$.",
        fields=(
            Field(
                "x1",
                "$x_1$",
                x1_lib,
                mistakes=(
                    (
                        F(x0) + step(F(x0)),
                        "Newton subtracts: x₁ = x₀ − f(x₀)/f'(x₀).",
                    ),
                ),
            ),
            Field(
                "q",
                "the two error ratios",
                q_lib,
                "vector",
                mistakes=(
                    (
                        (1 / q1, 1 / q2),
                        "Upside down: divide the new error by the old one.",
                    ),
                ),
            ),
            Field(
                "lim",
                "limit of the ratio",
                lim,
                mistakes=(
                    (F(0), "That holds at a simple root, where Newton is quadratic."),
                    (
                        F(1, m),
                        "Newton removes the fraction 1/m of the error; what is "
                        "left is 1 − 1/m.",
                    ),
                ),
            ),
            Field(
                "y",
                "repaired step $y$",
                y1_lib,
                mistakes=((x1, "That is the plain step: multiply f/f' by m."),),
            ),
            Field(
                "qy",
                "error ratio of $y$",
                (y1_lib - r) / (x0 - r),
                mistakes=(
                    (q1, "That is the ratio of the plain step."),
                    ((x0 - r) / (y1 - r), "Divide the new error by the old one."),
                ),
            ),
        ),
        steps=(
            f"$f'(x) = {fr}{inner}\\,({m}{fs} + {fr})$, so the common factor "
            f"cancels: $f/f' = {fr}{fs} / ({m}{fs} + {fr})$.",
            f"$x_1 = {x0} - {_fp(step(F(x0)))} = {_ft(x1)}$ and "
            f"$x_2 = {_ft(x1)} - {_fp(step(x1))} = {_ft(x2)}$. The errors are "
            f"${x0 - r}$, ${_ft(x1 - r)}$ and ${_ft(x2 - r)}$ with the ratios "
            f"${_ft(q1)}$ and ${_ft(q2)}$.",
            f"Close to $r$ the function behaves like $C(x - r)^{m}$ with "
            f"$f/f' \\approx (x - r)/{m}$: every step leaves the fraction "
            f"$1 - 1/{m} = {_ft(lim)}$ of the error. Newton converges only "
            "linearly here, because $f'(r) = 0$.",
            f"$y = {x0} - {m} \\cdot {_fp(step(F(x0)))} = {_ft(y1)}$, error ratio "
            f"${_ft(qy)}$. The step ${m}\\,f/f'$ cancels the linear part of the "
            "error, and repeating it converges quadratically again. At the "
            f"simple root $x = {s}$ the plain method needs no repair.",
        ),
        seed=seed,
    )


def _newton_reaches(Fx, Jx, x0, root, steps: int = 40) -> bool:
    """Whether Newton's method (in floats) from x0 converges to `root`; the
    system may have other roots, and x0 must not lie in their basin."""
    x = np.array(x0, dtype=float)
    for _ in range(steps):
        J = np.array(Jx(x), dtype=float)
        if abs(np.linalg.det(J)) < 1e-12:
            return False
        x = x - np.linalg.solve(J, np.array(Fx(x), dtype=float))
    return bool(np.allclose(x, root, atol=1e-9))


def newton_system_step(seed: int) -> Exercise:
    """One Newton step for a 2 x 2 system, then one chord step with J(x0).

    The system is built around an integer root x* (a simple one: J(x*) is
    invertible), and x0 lies next to it: Newton from x0 converges to x*,
    and both steps bring the residual and the distance to x* down.
    """
    rng = np.random.default_rng(seed)
    while True:
        alpha = int(_pick(rng, [-2, -1, 1, 2]))
        p, q = (int(w) for w in rng.integers(-3, 4, size=2))
        du, dv = (int(w) for w in rng.integers(-1, 2, size=2))
        g1, g2 = p * p + q * q, p * q + alpha * p  # F(p, q) = 0
        u, v = p + du, q + dv
        # det J(x*) = 2 (p² - q² - alpha q): a simple root
        if (p, q) == (0, 0) or (du, dv) == (0, 0) or p * p == q * (q + alpha):
            continue

        def Fx(x, alpha=alpha, g1=g1, g2=g2):
            return [x[0] ** 2 + x[1] ** 2 - g1, x[0] * x[1] + alpha * x[0] - g2]

        def Jx(x, alpha=alpha):
            return [[2 * x[0], 2 * x[1]], [x[1] + alpha, x[0]]]

        J0 = Jx([F(u), F(v)])
        det = J0[0][0] * J0[1][1] - J0[0][1] * J0[1][0]
        F0 = Fx([F(u), F(v)])
        if det == 0 or not any(F0):
            continue

        def solve(M, rhs, det=det):
            return [
                (M[1][1] * rhs[0] - M[0][1] * rhs[1]) / det,
                (-M[1][0] * rhs[0] + M[0][0] * rhs[1]) / det,
            ]

        s = solve(J0, [-F0[0], -F0[1]])
        x1 = [u + s[0], v + s[1]]
        F1 = Fx(x1)
        s2 = solve(J0, [-F1[0], -F1[1]])
        x2 = [x1[0] + s2[0], x1[1] + s2[1]]

        def norm2(w):
            return w[0] * w[0] + w[1] * w[1]

        def dist2(x, p=p, q=q):
            return norm2([x[0] - p, x[1] - q])

        if (
            _small(*s, *F1, *x2, den=1000, size=1e3)
            and norm2(Fx(x2)) < norm2(F1) < norm2(F0)
            and dist2(x2) < dist2(x1) < dist2([u, v])
            and _newton_reaches(Fx, Jx, (u, v), (p, q))
        ):
            break

    def Fn(x):
        return np.array([x[0] ** 2 + x[1] ** 2 - g1, x[0] * x[1] + alpha * x[0] - g2])

    def Jn(x):
        return np.array([[2 * x[0], 2 * x[1]], [x[1] + alpha, x[0]]])

    newton = rt.newton_system(Fn, Jn, [u, v], tol=0.0, maxiter=1)
    chord = rt.newton_system(Fn, Jn, [u, v], tol=0.0, maxiter=2, jacobian_every=None)
    a_tex = f"{'+' if alpha > 0 else '-'} {'' if abs(alpha) == 1 else abs(alpha)}x_1"
    if g2:
        a_tex += f" {'-' if g2 > 0 else '+'} {abs(g2)}"
    return Exercise(
        kind="newton_system_step",
        title="One Newton step for a 2 × 2 system",
        data={"alpha": alpha, "g": (g1, g2), "x0": (u, v), "root": (p, q)},
        question="Solve $F(x) = 0$ for $F(x) = \\begin{pmatrix} x_1^2 + x_2^2 - "
        f"{g1} \\\\ x_1 x_2 {a_tex} \\end{{pmatrix}}$ with Newton's method "
        f"from $x^{{(0)}} = {_vt([u, v])}$. Give $F(x^{{(0)}})$, the Jacobian "
        "$J(x^{(0)})$ row by row, the step $s$ from $J(x^{(0)})\\,s = "
        "-F(x^{(0)})$ and $x^{(1)} = x^{(0)} + s$. Then do one chord step: "
        "$x^{(2)} = x^{(1)} + s'$ with $J(x^{(0)})\\,s' = -F(x^{(1)})$ (the old "
        "Jacobian is reused).",
        fields=(
            Field("F0", "$F(x^{(0)})$", tuple(F0), "vector"),
            Field("J1", "row 1 of $J(x^{(0)})$", tuple(J0[0]), "vector"),
            Field("J2", "row 2 of $J(x^{(0)})$", tuple(J0[1]), "vector"),
            Field(
                "s",
                "$s$",
                tuple(s),
                "vector",
                mistakes=(
                    (
                        tuple(-w for w in s),
                        "The right-hand side is −F(x⁽⁰⁾): mind the minus sign.",
                    ),
                ),
            ),
            Field("x1", "$x^{(1)}$", _fracs(newton.iterates[1]), "vector"),
            Field("x2", "chord $x^{(2)}$", _fracs(chord.iterates[2]), "vector"),
        ),
        steps=(
            f"$F(x^{{(0)}}) = {_vt(F0)}$ and $J(x) = \\begin{{pmatrix}} 2x_1 & 2x_2 "
            f"\\\\ x_2 {'+' if alpha > 0 else '-'} {abs(alpha)} & x_1 "
            "\\end{pmatrix}$, "
            f"so $J(x^{{(0)}}) = {_mt(J0)}$ with determinant ${_ft(det)}$.",
            f"Solve $J(x^{{(0)}})\\,s = {_vt([-F0[0], -F0[1]])}$ (by elimination "
            f"or Cramer's rule): $s = {_vt(s)}$, $x^{{(1)}} = {_vt(x1)}$.",
            f"$F(x^{{(1)}}) = {_vt(F1)}$. The chord method solves with the same "
            f"matrix: $s' = {_vt(s2)}$, $x^{{(2)}} = {_vt(x2)}$.",
            "Reusing $J(x^{(0)})$ and its LU factors makes each further step cost "
            "$O(d^2)$ instead of $O(d^3)$, but near a simple root the chord "
            "method converges only linearly; Newton with a fresh Jacobian in "
            "every step converges quadratically there.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    6: {
        "convergence of Jacobi and Gauss–Seidel": jacobi_gs_convergence,
        "two Jacobi and two Gauss–Seidel sweeps": jacobi_gs_sweeps,
        "Richardson's iteration: choosing ω": richardson_steps,
        "two steps of steepest descent": steepest_descent_two_steps,
        "two steps of conjugate gradients": cg_two_steps,
        "convergence bounds of steepest descent and CG": descent_rate_bounds,
        "restriction and prolongation": restrict_prolong,
        "a resistor ladder as a fixed point": fixed_point_check,
        "Newton at a multiple root": newton_multiple_root,
        "one Newton step for a 2 × 2 system": newton_system_step,
    }
}
