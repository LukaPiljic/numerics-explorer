"""Further practice generators of chapter 7 (see the package docstring).

Hand calculations around the symmetric eigenvalue problem: the eigenpairs
of a symmetric 2 x 2 matrix and how its eigenvectors react to a small gap,
the Rayleigh quotient as a bound for the extreme eigenvalues, power
iteration with a shift (and where it fails), one step of inverse and
Rayleigh quotient iteration, Gershgorin discs tightened by a diagonal scaling
and the condition bound they give, QR with one Givens rotation (as a solver
and as a step of the QR iteration), one Householder step of the reduction to
tridiagonal form, and the storage and error of a truncated SVD.

The numbers are drawn so every answer is a small exact fraction: the 2 x 2
matrices come from pairs (d, b) with d^2 + 4 b^2 a perfect square (integer
eigenvalues), rotations and reflections from Pythagorean triples (rational
c and s). The answers are computed in exact Fraction arithmetic and the
tests check them against the package (power_iteration with a shift,
inverse_iteration, gershgorin_discs, givens_qr, givens_solve,
householder_steps, low_rank_approximation) and NumPy. Draws whose
answers would need large denominators are drawn again.
"""

import hashlib
import itertools
import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _frac,
    _near,
    _pick,
    _pr,
    _tex_mat,
    _tex_vec,
    _tup,
)
from numprog.part1.ch07_eigenvalues import eigen as eg

F = Fraction

# (d, b) with d^2 + 4 b^2 = root^2 and d, root of the same parity: the
# matrix [[a, b], [b, a + d]] has the integer eigenvalues a + (d +- root) / 2
_PAIRS = ((3, 2), (0, 1), (0, 2), (6, 4), (8, 3), (5, 6), (9, 6), (15, 4))
_SMALL_PAIRS = ((3, 2), (0, 1), (0, 2), (6, 4), (8, 3))
_TRIPLES = ((3, 4, 5), (5, 12, 13), (8, 15, 17))
_MAX_DEN = 1000

# Instances that appear in exercises elsewhere (a matrix for the
# Gershgorin bound). Only SHA-256 digests (first 16 hex digits) of their keys
# are stored; a generator that draws one of them draws again.
_PUBLISHED = frozenset({"902ca43edcb37eae"})


def _digest(kind: str, values) -> str:
    """Digest of the key kind:values (exact fractions)."""
    key = kind + ":" + ",".join(str(F(v)) for v in values)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _published(kind: str, values) -> bool:
    """True if the key kind:values is an excluded instance."""
    return _digest(kind, values) in _PUBLISHED


def _tx(x) -> str:
    """A Fraction in LaTeX: 3, -3, \\frac{3}{4}, -\\frac{3}{4}."""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    sign = "-" if x < 0 else ""
    return f"{sign}\\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"


def _small(*values) -> bool:
    """All values exact with denominator <= 1000 and modulus < 1e4."""
    flat = []
    for v in values:
        flat.extend(v if isinstance(v, list | tuple) else [v])
    return all(F(v).denominator <= _MAX_DEN and abs(F(v)) < 10_000 for v in flat)


def _mv(M, x) -> list[Fraction]:
    return [
        sum((F(M[i][j]) * x[j] for j in range(len(x))), F(0)) for i in range(len(M))
    ]


def _dot(x, y) -> Fraction:
    return sum((F(a) * b for a, b in zip(x, y, strict=True)), F(0))


def _rq(M, x) -> Fraction:
    """Rayleigh quotient x^T M x / x^T x."""
    return _dot(x, _mv(M, x)) / _dot(x, x)


def _sym2(rng: np.random.Generator, pairs=_PAIRS, a_range=(-2, 3)):
    """[[a, b], [b, c]] with integer eigenvalues lo < hi."""
    d, b = _pick(rng, pairs)
    d *= _pick(rng, [-1, 1])
    b *= _pick(rng, [-1, 1])
    a = int(rng.integers(*a_range))
    c = a + d
    root = math.isqrt(d * d + 4 * b * b)
    lo, hi = F(a + c - root, 2), F(a + c + root, 2)
    return [[F(a), F(b)], [F(b), F(c)]], lo, hi


def _parallel(x, y) -> bool:
    return x[0] * y[1] - x[1] * y[0] == 0


def _solve2(M, r) -> list[Fraction]:
    """Exact solution of a 2 x 2 system (Cramer's rule)."""
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [
        (r[0] * M[1][1] - M[0][1] * r[1]) / det,
        (M[0][0] * r[1] - M[1][0] * r[0]) / det,
    ]


# --------------------------------------------------------------------------
# eigenpairs by hand and the sensitivity of eigenvectors
# --------------------------------------------------------------------------


def symmetric_eigenpairs(seed: int) -> Exercise:
    """Eigenvalues and an eigenvector of a symmetric 2 x 2 matrix by hand."""
    rng = np.random.default_rng(seed)
    A, lo, hi = _sym2(rng)
    (a, b), (_, c) = A
    tr, det = a + c, a * c - b * b
    y = (hi - a) / b  # (1, y) is an eigenvector for hi
    return Exercise(
        kind="symmetric_eigenpairs",
        title="Eigenpairs of a symmetric 2 × 2 matrix",
        data={"A": A},
        question=f"Let $A = {_tex_mat(A)}$. Write the characteristic polynomial "
        "as $\\lambda^2 - t\\,\\lambda + d$ and give $t$ and $d$, both "
        "eigenvalues $\\lambda_1 < \\lambda_2$, and the second entry $y$ of the "
        "eigenvector $(1, y)^T$ of $\\lambda_2$.",
        fields=(
            Field("t", "$t$", tr),
            Field(
                "d",
                "$d$",
                det,
                mistakes=(
                    (a * c + b * b, "$d = \\det A = a_{11} a_{22} - a_{12}^2$."),
                ),
            ),
            Field("l1", "$\\lambda_1$", lo, mistakes=((hi, "Order: λ₁ < λ₂."),)),
            Field("l2", "$\\lambda_2$", hi, mistakes=((lo, "Order: λ₁ < λ₂."),)),
            Field(
                "y",
                "$y$",
                y,
                mistakes=(
                    (
                        (hi - c) / b,
                        "Row 1 of $(A - \\lambda_2 I)x = 0$ reads "
                        "$(a_{11} - \\lambda_2) + a_{12}\\,y = 0$.",
                    ),
                    (
                        (lo - a) / b,
                        "That is the eigenvector of $\\lambda_1$.",
                    ),
                ),
            ),
        ),
        steps=(
            f"$t = a_{{11}} + a_{{22}} = {_tx(tr)}$ and "
            f"$d = a_{{11}} a_{{22}} - a_{{12}}^2 = {_tx(det)}$.",
            f"$\\lambda = t/2 \\pm \\sqrt{{t^2/4 - d}}$ gives "
            f"$\\lambda_1 = {_tx(lo)}$ and $\\lambda_2 = {_tx(hi)}$ (real, "
            "because $A$ is symmetric).",
            f"Row 1 of $(A - \\lambda_2 I) x = 0$: "
            f"${_tx(a - hi)} + {_pr(b)}\\,y = 0$, so $y = {_tx(y)}$.",
            f"The eigenvector of $\\lambda_1$ is $(1, {_tx((lo - a) / b)})^T$; "
            "the product of the two slopes is $-1$: the eigenvectors are "
            "orthogonal.",
        ),
        seed=seed,
    )


def eigenvector_sensitivity(seed: int) -> Exercise:
    """A small gap: eigenvalues move a little, eigenvectors a lot."""
    rng = np.random.default_rng(seed)
    gap, eta = _pick(rng, [p for p in _PAIRS if p[0] != 0])
    eta *= _pick(rng, [-1, 1])
    d0 = int(rng.integers(-3, 4))
    A = [[F(d0), F(eta)], [F(eta), F(d0 + gap)]]
    root = math.isqrt(gap * gap + 4 * eta * eta)
    lo, hi = F(2 * d0 + gap - root, 2), F(2 * d0 + gap + root, 2)
    move = hi - (d0 + gap)  # = d0 - lo
    slope = (lo - d0) / eta  # eigenvector (1, slope) of lo, the one near d0
    return Exercise(
        kind="eigenvector_sensitivity",
        title="Eigenvalues and eigenvectors under a perturbation",
        data={"A": A, "gap": gap, "eta": eta, "d": d0},
        question=f"The diagonal matrix $D = {_tex_mat([[d0, 0], [0, d0 + gap]])}$ "
        f"is perturbed by $E = {_tex_mat([[0, eta], [eta, 0]])}$. For "
        "$A = D + E$ give the eigenvalues $\\lambda_1 < \\lambda_2$, how far "
        "each moved from its diagonal entry, the bound "
        "$\\Vert E \\Vert_2$ for that move, and the slope $y$ of the "
        f"eigenvector $(1, y)^T$ of $\\lambda_1$ (on $D$ it was $(1, 0)^T$).",
        fields=(
            Field("l1", "$\\lambda_1$", lo),
            Field("l2", "$\\lambda_2$", hi),
            Field(
                "move",
                "$|\\Delta\\lambda|$",
                move,
                mistakes=((abs(eta), "That is the bound; compute the actual move."),),
            ),
            Field("bound", "$\\Vert E \\Vert_2$", F(abs(eta))),
            Field(
                "y",
                "$y$",
                slope,
                mistakes=(
                    ((hi - d0) / eta, "That is the eigenvector of $\\lambda_2$."),
                ),
            ),
        ),
        steps=(
            f"$\\lambda_{{1,2}} = {_tx(F(2 * d0 + gap, 2))} \\mp "
            f"\\frac{{1}}{{2}}\\sqrt{{{gap}^2 + 4 \\cdot {_pr(eta)}^2}}$ "
            f"$= {_tx(lo)}$ and ${_tx(hi)}$.",
            f"Each eigenvalue moved by ${_tx(move)}$, within "
            f"$\\Vert E \\Vert_2 = {abs(eta)}$ (Weyl): symmetric eigenvalues "
            "are well conditioned, whatever the gap.",
            f"Row 1 of $(A - \\lambda_1 I) x = 0$: ${_tx(d0 - lo)} + "
            f"{_pr(eta)}\\,y = 0$, so $y = {_tx(slope)}$. The eigenvector turned "
            f"by an angle $\\varphi$ with $|\\tan 2\\varphi| = 2|\\eta|/|\\delta| = "
            f"{_tx(abs(F(2 * eta, gap)))}$ ($\\delta = {gap}$ the gap).",
            "For a fixed $\\eta$ and a gap $\\delta \\to 0$, "
            "$|\\tan 2\\varphi| \\to \\infty$: the eigenvectors turn by "
            "almost 45° however small $E$ is. Where $\\eta$ and $\\delta$ both "
            "go to 0, the limit of the eigenvectors depends on $\\eta/\\delta$: "
            "at a double eigenvalue they are not continuous in $A$. An "
            "eigenvector is only as well conditioned as its eigenvalue is "
            "separated.",
        ),
        seed=seed,
    )


def rayleigh_bounds(seed: int) -> Exercise:
    """Rayleigh quotients as bounds for the extreme eigenvalues."""
    rng = np.random.default_rng(seed)
    while True:
        B = rng.integers(-2, 3, size=(3, 3))
        A = np.triu(B, 1) + np.triu(B, 1).T + np.diag(rng.integers(-3, 7, size=3))
        x = [F(int(v)) for v in rng.integers(-1, 3, size=3)]
        y = [F(int(v)) for v in rng.integers(-1, 3, size=3)]
        if not any(x) or not any(y):
            continue
        if np.linalg.matrix_rank(np.array([x, y], dtype=float)) < 2:
            continue
        M = [[F(int(v)) for v in row] for row in A]
        rx, ry = _rq(M, x), _rq(M, y)
        if rx != ry and _small(rx, ry):
            break
    lo_bound, hi_bound = max(rx, ry), min(rx, ry)
    plain = (_dot(x, _mv(M, x)), "Divide by $x^T x$.")
    return Exercise(
        kind="rayleigh_bounds",
        title="Rayleigh quotients bound the extreme eigenvalues",
        data={"A": A, "x": x, "y": y},
        question=f"For the symmetric matrix $A = {_tex_mat(M)}$ compute the "
        "Rayleigh quotients $r(x) = x^T A x / x^T x$ of "
        f"$x = {_tex_vec(x)}$ and $y = {_tex_vec(y)}$. Then give the best lower "
        "bound for $\\lambda_{\\max}$ and the best upper bound for "
        "$\\lambda_{\\min}$ that these two numbers prove.",
        fields=(
            Field("rx", "$r(x)$", rx, mistakes=(plain,)),
            Field(
                "ry",
                "$r(y)$",
                ry,
                mistakes=((_dot(y, _mv(M, y)), "Divide by $y^T y$."),),
            ),
            Field(
                "lmax",
                "$\\lambda_{\\max} \\ge$",
                lo_bound,
                mistakes=((hi_bound, "Every r lies below λ_max: take the larger."),),
            ),
            Field(
                "lmin",
                "$\\lambda_{\\min} \\le$",
                hi_bound,
                mistakes=((lo_bound, "Every r lies above λ_min: take the smaller."),),
            ),
        ),
        steps=(
            f"$x^T A x = {_tx(_dot(x, _mv(M, x)))}$, $x^T x = {_tx(_dot(x, x))}$, "
            f"so $r(x) = {_tx(rx)}$.",
            f"$y^T A y = {_tx(_dot(y, _mv(M, y)))}$, $y^T y = {_tx(_dot(y, y))}$, "
            f"so $r(y) = {_tx(ry)}$.",
            "Why bounds: write $x = \\sum_i c_i u_i$ in the orthonormal "
            "eigenbasis. Then $r(x) = \\sum_i \\lambda_i c_i^2 / \\sum_i c_i^2$ "
            "is a weighted mean of the eigenvalues, so "
            "$\\lambda_{\\min} \\le r(x) \\le \\lambda_{\\max}$. "
            "$r(x) = \\lambda_{\\max}$ exactly when $x$ is an eigenvector of "
            "$\\lambda_{\\max}$ (likewise for $\\lambda_{\\min}$).",
            f"Hence $\\lambda_{{\\max}} \\ge {_tx(lo_bound)}$ and "
            f"$\\lambda_{{\\min}} \\le {_tx(hi_bound)}$.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# vector iterations by hand
# --------------------------------------------------------------------------

_LIMITS = ("largest", "smallest", "none")


def shifted_power_iteration(seed: int) -> Exercise:
    """Two steps of power iteration on A - mu I, its limit and its rate."""
    rng = np.random.default_rng(seed)
    case = _pick(rng, ["below", "above", "midpoint"])
    while True:
        A, lo, hi = _sym2(rng, _SMALL_PAIRS)
        mid = (lo + hi) / 2
        if case == "midpoint":
            mu = mid
        else:
            step = F(int(rng.integers(1, 5)), 2)
            mu = mid - step if case == "below" else mid + step
        if mu in (lo, hi):
            continue
        x0 = [F(int(v)) for v in rng.choice([-2, -1, 1, 2], size=2)]
        if _parallel(x0, _mv(A, x0)):
            continue  # x0 is an eigenvector
        B = [[A[0][0] - mu, A[0][1]], [A[1][0], A[1][1] - mu]]
        w1 = _mv(B, x0)
        w2 = _mv(B, w1)
        rho1, rho2 = _rq(A, w1), _rq(A, w2)
        if _small(w1, rho1, rho2, rho1 - mu, _rq(A, x0)):
            break
    if case == "midpoint":
        limit, target, other, q = "none", None, None, F(1)
    else:
        target, other = (hi, lo) if mu < mid else (lo, hi)
        limit = "largest" if target == hi else "smallest"
        q = abs(other - mu) / abs(target - mu)
    near = "smallest" if abs(lo - mu) < abs(hi - mu) else "largest"
    if case == "midpoint":
        last = (
            f"$\\mu = {_tx(mu)}$ is the midpoint: $A - \\mu I$ has the "
            f"eigenvalues $\\pm {_tx(hi - mu)}$, equal in modulus. The iterate "
            "swings between two directions ($w^{(2)}$ is a multiple of "
            "$x^{(0)}$), but the squares of its components along the "
            "eigenvectors never change, so every estimate equals "
            f"$r(x^{{(0)}}) = {_tx(_rq(A, x0))}$: a weighted mean of the two "
            "eigenvalues, not an eigenvalue. No eigenvalue dominates: rate "
            "$q = 1$."
        )
    else:
        last = (
            f"The shifted eigenvalues are ${_tx(lo - mu)}$ and ${_tx(hi - mu)}$; "
            f"the larger modulus belongs to $\\lambda = {_tx(target)}$, the "
            f"{limit} eigenvalue. Rate $q = {_tx(abs(other - mu))} / "
            f"{_tx(abs(target - mu))} = {_tx(q)}$ per step for the vector."
        )
    return Exercise(
        kind="shifted_power_iteration",
        title="Power iteration with a shift",
        data={"A": A, "x0": x0, "mu": mu, "case": case},
        question=f"The matrix $A = {_tex_mat(A)}$ has the eigenvalues "
        f"${_tx(lo)}$ and ${_tx(hi)}$. Run power iteration on $A - \\mu I$ "
        f"with $\\mu = {_tx(mu)}$ from $x^{{(0)}} = {_tex_vec(x0)}$ without "
        "normalising: $w^{(1)} = (A - \\mu I) x^{(0)}$ and "
        "$w^{(2)} = (A - \\mu I) w^{(1)}$. Give $w^{(1)}$, the eigenvalue "
        "estimates $\\rho_k = r(w^{(k)})$ for $A$ with "
        "$r(w) = w^T A w / w^T w$, the eigenvalue of $A$ the iteration "
        "converges to (largest, smallest or none) and the rate $q$ of the "
        "vector error.",
        fields=(
            Field(
                "w1",
                "$w^{(1)}$",
                tuple(w1),
                "vector",
                mistakes=((tuple(_mv(A, x0)), "Multiply by $A - \\mu I$, not $A$."),),
            ),
            Field(
                "rho1",
                "$\\rho_1$",
                rho1,
                mistakes=(
                    (
                        rho1 - mu,
                        "That is the Rayleigh quotient of $A - \\mu I$: "
                        "add $\\mu$ back.",
                    ),
                    (
                        _rq(A, x0),
                        "That is the estimate of $x^{(0)}$ itself; "
                        "$\\rho_1$ belongs to $w^{(1)}$.",
                    ),
                ),
            ),
            Field(
                "rho2",
                "$\\rho_2$",
                rho2,
                mistakes=(
                    (
                        rho2 - mu,
                        "That is the Rayleigh quotient of $A - \\mu I$: "
                        "add $\\mu$ back.",
                    ),
                ),
            ),
            Field(
                "limit",
                "limit (largest, smallest, none)",
                limit,
                "choice",
                options=_LIMITS,
                mistakes=(
                    (
                        (
                            near,
                            "Without inversion the eigenvalue farthest from "
                            "$\\mu$ wins; the nearest one is what inverse "
                            "iteration finds.",
                        ),
                    )
                    if case != "midpoint"
                    else (
                        (
                            "largest",
                            "At the midpoint both shifted eigenvalues have the "
                            "same modulus: no eigenvalue dominates.",
                        ),
                        (
                            "smallest",
                            "At the midpoint both shifted eigenvalues have the "
                            "same modulus: no eigenvalue dominates.",
                        ),
                    )
                ),
            ),
            Field(
                "q",
                "rate $q$",
                q,
                mistakes=(
                    ((1 / q, "q < 1: the farther eigenvalue's distance divides."),)
                    if q != 1
                    else ()
                ),
            ),
        ),
        steps=(
            f"$A - \\mu I = {_tex_mat(B)}$, "
            f"$w^{{(1)}} = {_tex_vec(w1)}$, $w^{{(2)}} = {_tex_vec(w2)}$.",
            f"$\\rho_1 = r(w^{{(1)}}) = {_tx(rho1)}$ and "
            f"$\\rho_2 = r(w^{{(2)}}) = {_tx(rho2)}$. The quotient does not "
            "depend on the length of $w$, so normalising can be skipped; use "
            "$A$, not $A - \\mu I$, or add $\\mu$ back.",
            last,
            "A shift without inversion can only reach the two ends of the "
            "spectrum; an eigenvalue in the middle needs inverse iteration.",
        ),
        seed=seed,
    )


def inverse_iteration_step(seed: int) -> Exercise:
    """One step of inverse iteration (fixed shift) or of RQI."""
    rng = np.random.default_rng(seed)
    variant = _pick(rng, ["inverse", "inverse", "rqi"])
    while True:
        A, lo, hi = _sym2(rng, _PAIRS)
        x0 = [F(int(v)) for v in rng.choice([-2, -1, 1, 2], size=2)]
        if _parallel(x0, _mv(A, x0)):
            continue
        if variant == "rqi":
            mu = _rq(A, x0)
            if abs(lo - mu) == abs(hi - mu):
                continue  # the midpoint: r(w) = mu, RQI does not move
        else:
            mu = F(int(rng.integers(int(lo) - 1, int(hi) + 2)))
            if mu in (lo, hi) or abs(lo - mu) == abs(hi - mu):
                continue
        B = [[A[0][0] - mu, A[0][1]], [A[1][0], A[1][1] - mu]]
        w = _solve2(B, x0)
        rho = _rq(A, w)
        # the inverted estimate (a listed mistake) must not pass as a decimal
        # for r(w): near an eigenvalue it can be as close to it as r(w) is
        inverted = mu + 1 / (rho - mu) if rho != mu else rho + 1
        if _small(w, rho, mu, rho - mu, _mv(B, x0)) and not _near(inverted, rho):
            break
    near, far = (lo, hi) if abs(lo - mu) < abs(hi - mu) else (hi, lo)
    shift_text = (
        f"the fixed shift $\\mu = {_tx(mu)}$"
        if variant == "inverse"
        else "the shift $\\mu = r(x^{(0)})$, the Rayleigh quotient of "
        "$x^{(0)}$ (one step of Rayleigh quotient iteration)"
    )
    fields = [
        Field(
            "w",
            "$w$",
            tuple(w),
            "vector",
            mistakes=(
                (
                    tuple(_mv(B, x0)),
                    "Solve with $A - \\mu I$; do not multiply by it.",
                ),
            ),
        ),
        Field(
            "rho",
            "$r(w)$",
            rho,
            mistakes=(
                (rho - mu, "Use $A$ in the quotient (or add $\\mu$ back)."),
                (
                    inverted,
                    "No inversion of the estimate is needed: $r(w)$ is "
                    "already an eigenvalue estimate for $A$.",
                ),
            ),
        ),
    ]
    if variant == "rqi":
        fields.insert(0, Field("mu", "$\\mu = r(x^{(0)})$", mu))
    else:
        fields.append(
            Field(
                "q",
                "rate $q$",
                abs(near - mu) / abs(far - mu),
                mistakes=((abs(far - mu) / abs(near - mu), "q < 1."),),
            )
        )
    tail = (
        f"Inverse iteration converges to the eigenvalue nearest to $\\mu$, "
        f"${_tx(near)}$, at rate $q = |{_tx(near)} - \\mu| / |{_tx(far)} - \\mu| "
        f"= {_tx(abs(near - mu) / abs(far - mu))}$ per step."
        if variant == "inverse"
        else f"Already $r(w) = {_tx(rho)}$ is close to the eigenvalue "
        f"${_tx(near)}$; the next shift is $r(w)$, so the error is cubed per "
        "step."
    )
    return Exercise(
        kind="inverse_iteration_step",
        title="One step of inverse iteration"
        if variant == "inverse"
        else "One step of Rayleigh quotient iteration",
        data={"A": A, "x0": x0, "mu": mu, "variant": variant},
        question=f"Let $A = {_tex_mat(A)}$ (eigenvalues ${_tx(lo)}$ and "
        f"${_tx(hi)}$) and $x^{{(0)}} = {_tex_vec(x0)}$. With {shift_text}, "
        "solve $(A - \\mu I)\\,w = x^{(0)}$ and give $w$ and its Rayleigh "
        "quotient $r(w) = w^T A w / w^T w$"
        + (
            ", and the rate $q$ of the vector error."
            if variant == "inverse"
            else ". Give $\\mu$ first."
        ),
        fields=tuple(fields),
        steps=(
            (
                f"$r(x^{{(0)}}) = {_tx(_dot(x0, _mv(A, x0)))} / "
                f"{_tx(_dot(x0, x0))} = {_tx(mu)}$."
                if variant == "rqi"
                else f"$\\mu = {_tx(mu)}$ is no eigenvalue, so "
                "$A - \\mu I$ is invertible."
            ),
            f"$A - \\mu I = {_tex_mat(B)}$; solving gives $w = {_tex_vec(w)}$ "
            "(in practice an LU factorisation, never an inverse).",
            f"$r(w) = {_tx(_dot(w, _mv(A, w)))} / {_tx(_dot(w, w))} = {_tx(rho)}$.",
            tail,
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Gershgorin discs, definiteness and the condition number
# --------------------------------------------------------------------------

_YES_NO = ("yes", "no")


def _published_matrix(A) -> bool:
    """True if A, or A with its rows and columns renumbered, is excluded."""
    A = np.asarray(A)
    return any(
        _published("gersh", (int(v) for v in A[np.ix_(order, order)].ravel()))
        for order in itertools.permutations(range(A.shape[0]))
    )


def gershgorin_condition(seed: int) -> Exercise:
    """Discs that reach 0, tightened by a diagonal scaling D A D^-1."""
    rng = np.random.default_rng(seed)
    helps = rng.random() < 0.7
    while True:
        n = int(_pick(rng, [3, 3, 4]))
        t = F(1, int(_pick(rng, [2, 2, 3])))
        j = int(rng.integers(n))
        B = rng.integers(-2, 3, size=(n, n))
        off = np.triu(B, 1) + np.triu(B, 1).T
        radii = np.sum(np.abs(off), axis=1)
        diag = radii + rng.integers(1, 7, size=n)
        diag[j] = radii[j] - int(rng.integers(0, 3))
        A = off + np.diag(diag)
        if radii.min() == 0 or diag.min() <= 0:
            continue
        if _published_matrix(A):
            continue
        lo0, hi0 = int(np.min(diag - radii)), int(np.max(diag + radii))
        # the scaled matrix: row j times t, column j divided by t
        d = [t if i == j else F(1) for i in range(n)]
        C = [[d[i] * int(A[i, k]) / d[k] for k in range(n)] for i in range(n)]
        disc = eg.gershgorin_discs([[float(v) for v in row] for row in C])
        rad = [_frac(v) for v in disc[1]]
        lo1 = min(int(c) - v for c, v in zip(diag, rad, strict=True))
        hi1 = max(int(c) + v for c, v in zip(diag, rad, strict=True))
        if (lo1 > 0) == helps:
            break
    spd = "yes" if lo1 > 0 else "no"
    M = [[F(int(v)) for v in row] for row in A]
    upper = min(F(hi0), hi1)
    # row j scaled but column j left alone, and the scaling the wrong way round
    row_only = [t * int(v) if i == j else F(int(v)) for i, v in enumerate(radii)]
    inverse = [
        sum(abs(int(A[i, k])) * d[k] / d[i] for k in range(n) if k != i)
        for i in range(n)
    ]
    if spd == "yes":
        kappa = upper / lo1
        mistakes = (
            (
                F(max(hi0, hi1)) / lo1,
                "Both intervals hold, so the smaller upper end is a valid $u$.",
            ),
            (
                F(int(diag.max()), int(diag.min())),
                "Not the centres: take the ends of the intervals.",
            ),
            (1 / kappa, "$\\kappa_2 \\ge 1$: the larger end divides."),
            (F(0), "The scaled discs keep away from 0, so there is a bound."),
        )
        tail = (
            f"The scaled interval starts at ${_tx(lo1)} > 0$, so $A$ is positive "
            "definite. Every eigenvalue lies in both intervals, so the smaller "
            f"upper end counts: $\\kappa_2(A) \\le {_tx(upper)} / {_pr(lo1)} = "
            f"{_tx(kappa)}$. This is a bound for $A$, not for $DAD^{{-1}}$, "
            "which is not symmetric."
        )
    else:
        kappa = F(0)
        no_bound = "Both intervals reach 0: there is no bound, enter 0."
        mistakes = tuple(
            (upper / v, no_bound) for v in (F(lo0), lo1, abs(lo1)) if v != 0
        )
        tail = (
            f"Both intervals reach 0 or below (${lo0}$ and ${_tx(lo1)}$), so they "
            "prove neither definiteness nor a condition bound: the answer is 0. "
            "$A$ may still be positive definite, and another $D$ may show it."
        )
    d_text = ", ".join(_tx(v) for v in d)
    return Exercise(
        kind="gershgorin_condition",
        title="Gershgorin discs after a diagonal scaling",
        data={"A": A, "d": tuple(d)},
        question=f"Let $A = {_tex_mat(M)}$ and "
        f"$D = \\mathrm{{diag}}({d_text})$. The matrix $DAD^{{-1}}$ has the same "
        "eigenvalues as the symmetric matrix $A$, but other Gershgorin discs. "
        "Give the smallest interval $[\\ell, u]$ that contains all discs of $A$, the "
        "disc radii of $DAD^{-1}$ row by row, and the smallest interval "
        "$[\\ell', u']$ that contains all its discs. Do the two intervals "
        "together prove that $A$ is positive definite (yes/no)? If they do, "
        "give the best bound for $\\kappa_2(A) = "
        "\\lambda_{\\max}/\\lambda_{\\min}$ that follows from both; enter 0 "
        "if there is none.",
        fields=(
            Field(
                "plain",
                "$\\ell, u$ from $A$",
                (F(lo0), F(hi0)),
                "vector",
                mistakes=(
                    (
                        (F(int(diag.min())), F(int(diag.max()))),
                        "Those are the centres: subtract and add the radii.",
                    ),
                ),
            ),
            Field(
                "radii",
                "radii of $DAD^{-1}$",
                tuple(rad),
                "vector",
                mistakes=(
                    (
                        tuple(row_only),
                        "$D^{-1}$ on the right divides column "
                        f"{j + 1} by ${_tx(t)}$ as well.",
                    ),
                    (
                        tuple(inverse),
                        "That is $D^{-1}AD$: entry $(i, k)$ of $DAD^{-1}$ is "
                        "$d_i a_{ik} / d_k$.",
                    ),
                    (
                        tuple(F(int(v)) for v in radii),
                        "Those are the radii of $A$; the scaling changes them.",
                    ),
                ),
            ),
            Field(
                "scaled",
                "$\\ell', u'$ from $DAD^{-1}$",
                (lo1, hi1),
                "vector",
                mistakes=(((F(lo0), F(hi0)), "Use the radii of the scaled matrix."),),
            ),
            Field(
                "spd",
                "do the intervals prove $A$ positive definite? (yes/no)",
                spd,
                "choice",
                mistakes=(
                    (
                        "no" if spd == "yes" else "yes",
                        f"$\\ell' = {_tx(lo1)} > 0$: every eigenvalue is positive."
                        if spd == "yes"
                        else "Both intervals reach 0 or below, so they prove "
                        "nothing; $A$ may still be positive definite.",
                    ),
                ),
                options=_YES_NO,
            ),
            Field(
                "kappa",
                "bound for $\\kappa_2(A)$ (0 if none)",
                kappa,
                mistakes=mistakes,
            ),
        ),
        steps=(
            f"$A$ has the centres {_tup(diag)} and the radii {_tup(radii)}, so all "
            f"its discs lie in $[{lo0}, {hi0}]$. Row {j + 1} is the one that "
            "reaches 0.",
            "Entry $(i, k)$ of $DAD^{-1}$ is $d_i a_{ik} / d_k$: row "
            f"{j + 1} is multiplied by ${_tx(t)}$ and column {j + 1} by "
            f"${_tx(1 / t)}$, the diagonal stays. $DAD^{{-1}} = {_tex_mat(C)}$ "
            f"with the radii {_tup(rad)}.",
            "Intervals of the scaled discs: "
            + ", ".join(
                f"$[{_tx(int(c) - v)}, {_tx(int(c) + v)}]$"
                for c, v in zip(diag, rad, strict=True)
            )
            + f"; all of them lie in $[{_tx(lo1)}, {_tx(hi1)}]$. The scaling "
            f"shrinks disc {j + 1} and pays for it with larger discs in the "
            "rows that couple to it.",
            tail,
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Givens QR: as a solver and as one step of the QR iteration
# --------------------------------------------------------------------------


def _triple(rng: np.random.Generator) -> tuple[int, int, int]:
    p, q, r = _pick(rng, _TRIPLES)
    if rng.integers(2):
        p, q = q, p
    return p * _pick(rng, [-1, 1]), q * _pick(rng, [-1, 1]), r


def givens_solve_2x2(seed: int) -> Exercise:
    """QR of a 2 x 2 matrix with one Givens rotation, then solve A x = b."""
    rng = np.random.default_rng(seed)
    while True:
        p, q, r = _triple(rng)
        u, v = (int(t) for t in rng.integers(-4, 5, size=2))
        b = [F(int(t)) for t in rng.integers(-5, 6, size=2)]
        if p * v - q * u == 0 or not any(b):
            continue
        break
    A = [[F(p), F(u)], [F(q), F(v)]]
    c, s = (_frac(t) for t in eg.givens_rotation(p, q))
    r12, r22 = c * u + s * v, -s * u + c * v
    qtb = [c * b[0] + s * b[1], -s * b[0] + c * b[1]]
    x2 = qtb[1] / r22
    x1 = (qtb[0] - r12 * x2) / r
    gtb = [c * b[0] - s * b[1], s * b[0] + c * b[1]]  # G^T b: Q mixed up
    wrong_x2 = b[1] / r22
    wrong_x = [(b[0] - r12 * wrong_x2) / r, wrong_x2]
    return Exercise(
        kind="givens_solve_2x2",
        title="QR with one Givens rotation, and a solve",
        data={"A": A, "b": b},
        question=f"Factor $A = {_tex_mat(A)}$ as $A = QR$ with one Givens "
        "rotation $G = \\begin{pmatrix} c & s \\\\ -s & c \\end{pmatrix}$ "
        "that zeros $a_{21}$ ($G A = R$, $r_{11} > 0$, $Q = G^T$). Then solve "
        f"$A x = b$ for $b = {_tex_vec(b)}$ via $R x = Q^T b$. Give $c$, $s$, "
        "the first row of $R$, $r_{22}$, $Q^T b$ and $x$.",
        fields=(
            Field("c", "$c$", c, mistakes=((s, "c = a₁₁ / r, s = a₂₁ / r."),)),
            Field("s", "$s$", s, mistakes=((c, "c = a₁₁ / r, s = a₂₁ / r."),)),
            Field("R1", "row 1 of $R$", (F(r), r12), "vector"),
            Field("r22", "$r_{22}$", r22, mistakes=((-r22, "Row 2 of G is (−s, c)."),)),
            Field(
                "qtb",
                "$Q^T b$",
                tuple(qtb),
                "vector",
                mistakes=((tuple(gtb), "$Q = G^T$, so $Q^T b = G b$."),),
            ),
            Field(
                "x",
                "$x$",
                (x1, x2),
                "vector",
                mistakes=((tuple(wrong_x), "Solve $R x = Q^T b$, not $R x = b$."),),
            ),
        ),
        steps=(
            f"$r = \\sqrt{{{_pr(p)}^2 + {_pr(q)}^2}} = {r}$, "
            f"$c = {_tx(c)}$, $s = {_tx(s)}$.",
            f"$R = G A = {_tex_mat([[F(r), r12], [F(0), r22]])}$.",
            f"$Q^T b = G b = {_tex_vec(qtb)}$; $Q = G^T$ is never needed "
            "explicitly, the rotation is applied to $b$.",
            f"Back substitution: $x_2 = {_tx(qtb[1])} / {_pr(r22)} = {_tx(x2)}$, "
            f"$x_1 = ({_tx(qtb[0])} - {_pr(r12)} \\cdot {_pr(x2)}) / {r} = "
            f"{_tx(x1)}$. No pivoting is needed: rotations are orthogonal and "
            "cannot blow up entries.",
        ),
        seed=seed,
    )


def qr_step(seed: int) -> Exercise:
    """One unshifted QR step A_1 = R Q of a symmetric 2 x 2 matrix."""
    rng = np.random.default_rng(seed)
    while True:
        p, q, r = _triple(rng)
        d = int(rng.integers(-6, 7))
        # trace 0: eigenvalues +-r of equal modulus, the QR step only flips
        # the sign of the off-diagonal entry and never converges
        if p * d - q * q != 0 and p + d != 0:
            break
    A = [[F(p), F(q)], [F(q), F(d)]]
    c, s = (_frac(t) for t in eg.givens_rotation(p, q))
    G = [[c, s], [-s, c]]
    R = [[F(r), c * q + s * d], [F(0), -s * q + c * d]]
    Qm = [[c, -s], [s, c]]  # Q = G^T
    A1 = [
        [sum(R[i][k] * Qm[k][j] for k in range(2)) for j in range(2)] for i in range(2)
    ]
    return Exercise(
        kind="qr_step",
        title="One step of the QR iteration",
        data={"A": A},
        question=f"Do one unshifted step of the QR iteration on "
        f"$A = {_tex_mat(A)}$: factor $A = QR$ with one Givens rotation "
        "($r_{11} > 0$, $Q = G^T$), then form $A_1 = R Q$. Give $r_{12}$, "
        "$r_{22}$ and the entries $a'_{11}$, $a'_{12}$, $a'_{22}$ of $A_1$.",
        fields=(
            Field("r12", "$r_{12}$", R[0][1]),
            Field(
                "r22",
                "$r_{22}$",
                R[1][1],
                mistakes=((-R[1][1], "Row 2 of G is (−s, c)."),),
            ),
            Field(
                "a11",
                "$a'_{11}$",
                A1[0][0],
                mistakes=((A[0][0], "$A_1 = R Q$: multiply in reverse order."),),
            ),
            Field(
                "a12",
                "$a'_{12}$",
                A1[0][1],
                mistakes=((A[0][1], "$A_1 = R Q$: multiply in reverse order."),),
            ),
            Field("a22", "$a'_{22}$", A1[1][1]),
        ),
        steps=(
            f"$c = {_tx(c)}$, $s = {_tx(s)}$ ($r = {r}$), $G = {_tex_mat(G)}$.",
            f"$R = G A = {_tex_mat(R)}$.",
            f"$A_1 = R\\,G^T = {_tex_mat(A1)}$.",
            f"Checks: $A_1 = Q^T A Q$ is symmetric and has the same trace "
            f"${_tx(A1[0][0] + A1[1][1])}$ and determinant; the off-diagonal "
            f"entry went from ${_tx(A[0][1])}$ to ${_tx(A1[0][1])}$. Repeated "
            "steps drive it to 0 like $|\\lambda_2/\\lambda_1|^k$ "
            "($|\\lambda_2| < |\\lambda_1|$).",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Householder reduction: one step on a 3 x 3 matrix
# --------------------------------------------------------------------------


def householder_step(seed: int) -> Exercise:
    """The one Householder step that makes a symmetric 3 x 3 tridiagonal."""
    rng = np.random.default_rng(seed)
    p, q, r = _triple(rng)
    a11 = int(rng.integers(-3, 6))
    a22, a23, a33 = (int(t) for t in rng.integers(-4, 5, size=3))
    A = [
        [F(a11), F(p), F(q)],
        [F(p), F(a22), F(a23)],
        [F(q), F(a23), F(a33)],
    ]
    sigma = 1 if p >= 0 else -1
    u = (F(p + sigma * r), F(q))
    # H' x = -sigma r e_1 with H' = -sigma [[p, q], [q, -p]] / r
    H = [[F(-sigma * p, r), F(-sigma * q, r)], [F(-sigma * q, r), F(sigma * p, r)]]
    Bm = [[F(a22), F(a23)], [F(a23), F(a33)]]
    HB = [
        [sum(H[i][k] * Bm[k][j] for k in range(2)) for j in range(2)] for i in range(2)
    ]
    T2 = [
        [sum(HB[i][k] * H[k][j] for k in range(2)) for j in range(2)] for i in range(2)
    ]
    t21 = F(-sigma * r)
    return Exercise(
        kind="householder_step",
        title="One Householder step to tridiagonal form",
        data={"A": A},
        question=f"Reduce $A = {_tex_mat(A)}$ to tridiagonal form with one "
        "Householder step. Reflect $x = (a_{21}, a_{31})^T$ with "
        "$H' = I - 2 u u^T / u^T u$, $u = x + \\mathrm{sign}(a_{21}) "
        "\\Vert x \\Vert_2 e_1$, and form $T = H A H$ with "
        "$H = \\mathrm{diag}(1, H')$. Give $u$, $t_{21}$ and the entries "
        "$t_{22}$, $t_{23}$, $t_{33}$.",
        fields=(
            Field(
                "u",
                "$u$",
                u,
                "vector",
                mistakes=(
                    (
                        (F(p - sigma * r), F(q)),
                        "That is the other mirror, onto "
                        "$+\\mathrm{sign}(a_{21}) \\Vert x \\Vert e_1$: valid, "
                        "but it subtracts nearly equal numbers when x is "
                        "close to the axis.",
                    ),
                ),
            ),
            Field(
                "t21",
                "$t_{21}$",
                t21,
                mistakes=(
                    (
                        -t21,
                        "With the stable sign, $H' x = -\\mathrm{sign}(a_{21}) "
                        "\\Vert x \\Vert e_1$.",
                    ),
                ),
            ),
            Field("t22", "$t_{22}$", T2[0][0]),
            Field("t23", "$t_{23}$", T2[0][1]),
            Field("t33", "$t_{33}$", T2[1][1]),
        ),
        steps=(
            f"$\\Vert x \\Vert_2 = \\sqrt{{{_pr(p)}^2 + {_pr(q)}^2}} = {r}$, so "
            f"$u = {_tex_vec(u)}$ and $u^T u = {_tx(_dot(u, u))}$.",
            f"$H' = I - 2 u u^T / u^T u = {_tex_mat(H)}$ maps $x$ to "
            f"$({_tx(t21)}, 0)^T$.",
            "$H = \\mathrm{diag}(1, H')$ leaves row and column 1 alone, so "
            f"$t_{{11}} = {a11}$, $t_{{21}} = t_{{12}} = {_tx(t21)}$ and "
            "$t_{31} = t_{13} = 0$. A reflection that also touched row 1 "
            "would refill these zeros when applied from the right.",
            f"The trailing block is $H' {_tex_mat(Bm)} H' = {_tex_mat(T2)}$. "
            f"Check: the trace ${_tx(a11 + a22 + a33)}$ is kept. The other "
            "mirror ($u = x - \\mathrm{sign}(a_{21}) \\Vert x \\Vert e_1$) is "
            "$-H'$: it flips the sign of $t_{21}$ and leaves the block alone.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# truncated SVD
# --------------------------------------------------------------------------


def truncated_svd(seed: int) -> Exercise:
    """Storage and error of a rank-k approximation from the singular values."""
    rng = np.random.default_rng(seed)
    m, n = (int(t) for t in rng.choice(np.arange(20, 91, 10), size=2, replace=False))
    r = int(rng.integers(4, 7))
    s = sorted(int(t) for t in rng.choice(np.arange(1, 21), size=r, replace=False))[
        ::-1
    ]
    k = int(rng.integers(1, r - 1))
    tau = _pick(rng, [F(1, 2), F(1, 4), F(1, 5), F(1, 10)])
    storage = k * (m + n + 1)
    err2 = F(s[k])
    errf = F(sum(t * t for t in s[k:]))
    kmin = next(j for j in range(r + 1) if (s[j] if j < r else 0) <= tau * s[0])
    s_tex = ", ".join(str(t) for t in s)
    return Exercise(
        kind="truncated_svd",
        title="Rank-k approximation: storage and error",
        data={"m": m, "n": n, "s": s, "k": k, "tau": tau},
        question=f"A matrix $A \\in \\mathbb{{R}}^{{{m} \\times {n}}}$ has the "
        f"nonzero singular values ${s_tex}$. Keep the first $k = {k}$ terms, "
        "$A_k = \\sum_{i \\le k} \\sigma_i u_i v_i^T$. How many numbers "
        "store $A_k$ (vectors and singular values), what are "
        "$\\Vert A - A_k \\Vert_2$ and $\\Vert A - A_k \\Vert_F^2$, and what "
        "is the smallest rank $j$ with "
        f"$\\Vert A - A_j \\Vert_2 \\le {_tx(tau)}\\,\\Vert A \\Vert_2$?",
        fields=(
            Field(
                "storage",
                "storage",
                F(storage),
                mistakes=(
                    (k * (m + n), "The k singular values are stored too."),
                    (m * n, "That is the full matrix; A_k needs k(m + n + 1)."),
                ),
            ),
            Field(
                "err2",
                "$\\Vert A - A_k \\Vert_2$",
                err2,
                mistakes=((F(s[k - 1]), "The error is the first dropped value."),),
            ),
            Field(
                "errf",
                "$\\Vert A - A_k \\Vert_F^2$",
                errf,
                mistakes=(
                    (F(sum(s[k:])), "Square the dropped singular values."),
                    (
                        F(sum(t * t for t in s[k - 1 :])),
                        "Start the sum at the first dropped value.",
                    ),
                ),
            ),
            Field(
                "kmin",
                "smallest rank $j$",
                F(kmin),
                mistakes=(
                    (
                        (kmin + 1),
                        "The error of $A_j$ is $\\sigma_{j+1}$, not $\\sigma_j$.",
                    ),
                    (
                        (kmin - 1),
                        f"For $j = {kmin - 1}$ the error is "
                        f"$\\sigma_{{{kmin}}} = {s[kmin - 1]}$, still above "
                        f"${_tx(tau * s[0])}$.",
                    ),
                ),
            ),
        ),
        steps=(
            f"$A_k$ needs $k$ columns $u_i$ ({m} numbers each), $k$ rows "
            f"$v_i^T$ ({n} each) and $k$ singular values: "
            f"${k} \\cdot ({m} + {n} + 1) = {storage}$ instead of "
            f"${m} \\cdot {n} = {m * n}$.",
            f"Eckart–Young: $\\Vert A - A_k \\Vert_2 = \\sigma_{{{k + 1}}} = "
            f"{s[k]}$, and $\\Vert A - A_k \\Vert_F^2 = "
            + " + ".join(f"{t}^2" for t in s[k:])
            + f" = {errf}$. No other rank-{k} matrix is closer.",
            f"$\\Vert A \\Vert_2 = \\sigma_1 = {s[0]}$, so we need "
            f"$\\sigma_{{j+1}} \\le {_tx(tau * s[0])}$ (with "
            f"$\\sigma_{{{r + 1}}} = 0$): the smallest such $j$ is {kmin}.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    7: {
        "Eigenpairs of a symmetric 2 × 2 matrix": symmetric_eigenpairs,
        "Eigenvector sensitivity": eigenvector_sensitivity,
        "Rayleigh quotient bounds": rayleigh_bounds,
        "Shifted power iteration": shifted_power_iteration,
        "Inverse iteration step": inverse_iteration_step,
        "Gershgorin discs after scaling": gershgorin_condition,
        "Givens QR and solve": givens_solve_2x2,
        "QR iteration step": qr_step,
        "Householder step": householder_step,
        "Truncated SVD": truncated_svd,
    }
}
