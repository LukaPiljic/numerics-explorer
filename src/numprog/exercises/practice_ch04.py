"""Further practice generators of chapter 4 (see the package docstring).

Hand calculations around direct solvers and conditioning: an LR
factorisation without pivoting reused for a second right-hand side, back
substitution, Gaussian elimination on an augmented matrix, the critical
values of a parameter in a square system, a parabola from two values and a
slope, elimination with three significant digits when a badly scaled row
misleads the pivot search, matrix norms and the condition number, 2-norms of
diagonal and orthogonal matrices, the perturbation bound, LDL^T, Givens
rotations that give the residual norms of growing least-squares problems, the
Thomas algorithm, a linear colour correction from two colour pairs and a
spring constant as a least-squares fit through the origin.

The numbers are drawn so every answer is a small exact fraction. The
answers come from the package (linear_direct, conditioning, the Givens
rotation of chapter 7, least squares of chapter 2) and are converted with
_frac; worked steps are recomputed in exact Fraction arithmetic, and the
tests check that both agree.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from numprog.exercises.core import (
    Exercise,
    Field,
    _coef,
    _frac,
    _pick,
    _pr,
    _shift,
    _show,
    _tex_mat,
    _tex_vec,
    _tup,
)
from numprog.part1.ch01_floating_point.formats import FloatSystem
from numprog.part1.ch02_interpolation import least_squares as ls
from numprog.part1.ch04_direct_solvers import conditioning as cd
from numprog.part1.ch04_direct_solvers import linear_direct as la
from numprog.part1.ch07_eigenvalues import eigen

F = Fraction

# Matrices and point sets of instances that appear in exercises elsewhere. Only
# SHA-256 digests (first 16 hex digits) of their keys are stored; a generator
# that draws one of them draws again.
_PUBLISHED = frozenset(
    {
        "63fc514777a31984",
        "112e16e597b9d2a7",
        "d614f5d4202e6707",
        "2d0b45760c2cfb5c",
        "9c194d5153ffb9c0",
        "60b6bd82a592c927",
        "49e6d4a84fbfc4b6",
        "cb5553879be9b8a0",
        "69f5d4c5b5b6e162",
        "f7a94e59268de6b7",
        "8c6df36e5736e322",
        "5042376f1479888d",
    }
)


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _published_matrix(M) -> bool:
    """True if the digest of the matrix M (rows of exact numbers) is stored."""
    key = "M:" + ";".join(",".join(str(F(v)) for v in row) for row in M)
    return _digest(key) in _PUBLISHED


def _published_points(points) -> bool:
    """True if the digest of the point set (pairs of exact numbers) is stored."""
    pts = sorted((F(a), F(b)) for a, b in points)
    return _digest("P:" + ";".join(f"{a},{b}" for a, b in pts)) in _PUBLISHED


def _fr(M) -> list[list[Fraction]]:
    """A float matrix of the library as exact Fractions."""
    return [[_frac(v) for v in row] for row in np.asarray(M)]


def _fv(v) -> tuple[Fraction, ...]:
    return tuple(_frac(x) for x in np.asarray(v))


def _int_mat(M) -> list[list[Fraction]]:
    return [[F(int(v)) for v in row] for row in np.asarray(M)]


def _matvec(M, x) -> list[Fraction]:
    return [sum((a * b for a, b in zip(row, x, strict=True)), F(0)) for row in M]


def _matmul(A, B) -> list[list[Fraction]]:
    cols = list(zip(*B, strict=True))
    return [
        [sum((a * b for a, b in zip(row, c, strict=True)), F(0)) for c in cols]
        for row in A
    ]


def _small(values, den: int = 60, size: int = 200) -> bool:
    return all(F(v).denominator <= den and abs(F(v)) <= size for v in values)


def _dec(x: Fraction) -> str:
    """A terminating decimal fraction as a decimal string: 0.002, -1500, 0.333."""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    digits = 0
    while (x * 10**digits).denominator != 1:
        digits += 1
        if digits > 12:
            raise ValueError(f"{x} is not a short decimal fraction")
    sign = "-" if x < 0 else ""
    text = f"{abs(x.numerator) * 10**digits // x.denominator:0{digits + 1}d}"
    return f"{sign}{text[:-digits]}.{text[-digits:]}"


def _pdec(x: Fraction) -> str:
    """_dec with parentheses around negative numbers."""
    text = _dec(x)
    return f"({text})" if text.startswith("-") else text


def _near(x: Fraction, answer: Fraction) -> bool:
    """x differs from the answer, but typed as a decimal with 4 significant
    digits it could pass the relative 1e-3 tolerance of the answer check."""
    return x != answer and abs(x - answer) <= F(2, 1000) * abs(answer)


@dataclass(frozen=True)
class _DecimalField(Field):
    """A number box whose answer is a short decimal fraction (a result of
    decimal arithmetic): the solution shows it as 1.4, not as 7/5."""

    @property
    def display(self) -> str:
        return _dec(self.answer)


def _tex_dec_mat(rows) -> str:
    body = r" \\ ".join(" & ".join(_dec(v) for v in row) for row in rows)
    return r"\begin{pmatrix}" + body + r"\end{pmatrix}"


_SUB = "₀₁₂₃₄₅₆₇₈₉"


def _sub(i: int) -> str:
    return "".join(_SUB[int(c)] for c in str(i))


# --------------------------------------------------------------------------
# LR factorisation and triangular systems by hand
# --------------------------------------------------------------------------


def lr_two_right_hand_sides(seed: int) -> Exercise:
    """3 x 3 LR without pivoting, both substitutions, then a second b."""
    rng = np.random.default_rng(seed)
    while True:
        L0 = np.eye(3)
        L0[np.tril_indices(3, -1)] = rng.integers(-2, 3, size=3)
        R0 = np.triu(rng.integers(-3, 4, size=(3, 3))).astype(float)
        np.fill_diagonal(R0, rng.choice([1.0, 2.0, -1.0, -2.0, 3.0], size=3))
        A = L0 @ R0
        if np.count_nonzero(L0[np.tril_indices(3, -1)]) < 2 or np.max(np.abs(A)) > 12:
            continue
        if A[1, 0] == 0 and A[2, 0] == 0:
            continue
        if _published_matrix(A):
            continue
        x0 = rng.integers(-3, 4, size=3).astype(float)
        x1 = rng.integers(-3, 4, size=3).astype(float)
        if not np.any(x0) or not np.any(x1) or np.array_equal(x0, x1):
            continue
        b, c = A @ x0, A @ x1
        break
    L, R = la.lu_doolittle(A)
    y = la.forward_substitution(L, b, unit_diagonal=True)
    x = la.back_substitution(R, y)
    yc = la.forward_substitution(L, c, unit_diagonal=True)
    xc = la.back_substitution(R, yc)
    Lf, Rf = _fr(L), _fr(R)
    # typical slips: adding instead of subtracting in L y = b, forgetting r_ii
    y_plus = la.forward_substitution(2 * np.eye(3) - L, b, unit_diagonal=True)
    x_nodiv = la.back_substitution(np.triu(R, 1) + np.eye(3), y)
    fields = []
    for name, label, i, j in (
        ("l21", r"$\ell_{21}$", 1, 0),
        ("l31", r"$\ell_{31}$", 2, 0),
        ("l32", r"$\ell_{32}$", 2, 1),
    ):
        mistakes = ()
        if j == 0 and A[i, 0] != 0:
            mistakes = (
                (
                    F(int(A[0, 0])) / F(int(A[i, 0])),
                    "The multiplier is the entry to eliminate divided by the "
                    "pivot: ℓ = a_i1 / a_11, not the other way round.",
                ),
            )
        fields.append(Field(name, label, Lf[i][j], mistakes=mistakes))
    fields += [
        Field(
            "r1", r"row 1 of $R$: $(r_{11}, r_{12}, r_{13})$", tuple(Rf[0]), "vector"
        ),
        Field("r2", r"$(r_{22}, r_{23})$", tuple(Rf[1][1:]), "vector"),
        Field("r3", r"$r_{33}$", Rf[2][2]),
        Field(
            "y",
            r"$y$ with $L y = b$",
            _fv(y),
            "vector",
            mistakes=(
                (
                    _fv(y_plus),
                    "L y = b means y_i = b_i − Σ ℓ_ij y_j: subtract the "
                    "multiples of the earlier y_j.",
                ),
            ),
        ),
        Field(
            "x",
            r"$x$ with $R x = y$",
            _fv(x),
            "vector",
            mistakes=(
                (_fv(x_nodiv), "Divide by the diagonal entry r_ii in every row."),
            ),
        ),
        Field(
            "xc",
            r"$x$ with $A x = c$",
            _fv(xc),
            "vector",
            mistakes=(
                (
                    _fv(yc),
                    "That is y for c; the back substitution R x = y is still missing.",
                ),
            ),
        ),
    ]
    A_ex = _int_mat(A)
    return Exercise(
        kind="lr_two_rhs",
        title="LR factorisation and two right-hand sides",
        data={"A": A_ex, "b": _fv(b), "c": _fv(c)},
        question=f"Compute $A = L R$ without pivoting ($L$ unit lower triangular, "
        f"$R$ upper triangular) for $A = {_tex_mat(A_ex)}$. Then solve "
        f"$A x = b$ with $b = {_tex_vec(_fv(b))}$ by forward substitution "
        "$L y = b$ and back substitution $R x = y$, and finally $A x = c$ for "
        f"$c = {_tex_vec(_fv(c))}$ with the same factors.",
        fields=tuple(fields),
        steps=(
            "Row by row, comparing $a_{ij} = \\sum_k \\ell_{ik} r_{kj}$: row 1 of "
            "$R$ is row 1 of $A$; then $\\ell_{21} = a_{21} / r_{11}$ and "
            "$r_{2j} = a_{2j} - \\ell_{21} r_{1j}$; then $\\ell_{31}$, "
            "$\\ell_{32} = (a_{32} - \\ell_{31} r_{12}) / r_{22}$ and "
            "$r_{33} = a_{33} - \\ell_{31} r_{13} - \\ell_{32} r_{23}$. These "
            "are the operations of Gaussian elimination in another order.",
            f"$L = {_tex_mat(Lf)}$, $R = {_tex_mat(Rf)}$.",
            f"Forward: $y_1 = b_1$, $y_2 = b_2 - \\ell_{{21}} y_1$, "
            f"$y_3 = b_3 - \\ell_{{31}} y_1 - \\ell_{{32}} y_2$, so "
            f"$y = {_tex_vec(_fv(y))}$ (no division: the diagonal of $L$ is 1).",
            f"Backward: $x_3 = y_3 / r_{{33}}$, then upwards, "
            f"$x = {_tex_vec(_fv(x))}$.",
            f"For $c$ only the two substitutions are needed: "
            f"$y = {_tex_vec(_fv(yc))}$, $x = {_tex_vec(_fv(xc))}$. The two "
            "substitutions cost about $2n^2$ flops, a new factorisation about "
            "$\\frac{2}{3}n^3$. The ratio is $n/3$: for $n = 3$ both are 18 "
            "flops, but for $n = 1000$ the substitutions are 333 times cheaper.",
        ),
        seed=seed,
    )


def back_substitution_exercise(seed: int) -> Exercise:
    """Back substitution with an upper triangular 3 x 3 matrix."""
    rng = np.random.default_rng(seed)
    while True:
        R = np.triu(rng.integers(-3, 4, size=(3, 3))).astype(float)
        np.fill_diagonal(R, rng.choice([1.0, 2.0, 3.0, -2.0, 4.0], size=3))
        b = rng.integers(-6, 7, size=3).astype(float)
        if np.count_nonzero(np.triu(R, 1)) < 2:
            continue
        x = la.back_substitution(R, b)
        if all(_frac(v).denominator <= 36 for v in x):
            break
    unit = la.back_substitution(np.triu(R, 1) + np.eye(3), b)
    Rf = _int_mat(R)
    xf = _fv(x)
    hint = "Divide by the diagonal entry r_ii in every row."
    return Exercise(
        kind="back_substitution",
        title="Back substitution",
        data={"R": Rf, "b": _fv(b)},
        question=f"Solve $R x = b$ for $R = {_tex_mat(Rf)}$ and "
        f"$b = {_tex_vec(_fv(b))}$ by back substitution.",
        fields=tuple(
            Field(
                f"x{i + 1}", f"$x_{i + 1}$", xf[i], mistakes=((_frac(unit[i]), hint),)
            )
            for i in range(3)
        ),
        steps=(
            f"Start at the bottom: the last row contains only $x_3$, so "
            f"$x_3 = b_3 / r_{{33}} = {_show(xf[2])}$.",
            f"Row 2: $x_2 = (b_2 - r_{{23}} x_3) / r_{{22}} = {_show(xf[1])}$.",
            f"Row 1: $x_1 = (b_1 - r_{{12}} x_2 - r_{{13}} x_3) / r_{{11}} = "
            f"{_show(xf[0])}$. In total $n^2$ flops.",
        ),
        seed=seed,
    )


def augmented_elimination(seed: int) -> Exercise:
    """Gaussian elimination on a sparse 4 x 4 augmented matrix [A | b]."""
    rng = np.random.default_rng(seed)
    while True:
        A = rng.integers(-2, 4, size=(4, 4)).astype(float)
        A[rng.random((4, 4)) < 0.45] = 0.0
        np.fill_diagonal(A, rng.choice([1.0, 2.0, 3.0, -1.0], size=4))
        if np.count_nonzero(A) > 11 or np.count_nonzero(np.tril(A, -1)) < 2:
            continue
        if _published_matrix(A):
            continue
        try:
            _, R = la.lu_nopivot(A)
        except ValueError:
            continue
        piv = np.diag(R)
        if np.any(np.abs(piv) < 1e-12) or not _small(map(_frac, piv), 12, 50):
            continue
        x0 = rng.integers(-3, 4, size=4).astype(float)
        if np.count_nonzero(x0) < 3:
            continue
        b = A @ x0
        break
    x = la.gauss_solve(A, b, pivoting=False)
    xf, pf = _fv(x), _fv(piv)
    Af = _int_mat(A)
    rows = r" \\ ".join(
        " & ".join(_show(v) for v in row) + r" & \vert & " + _show(_frac(bi))
        for row, bi in zip(Af, b, strict=True)
    )
    return Exercise(
        kind="augmented_elimination",
        title="Gaussian elimination on [A | b]",
        data={"A": Af, "b": _fv(b)},
        question="Solve the system by Gaussian elimination on the augmented "
        f"matrix $\\begin{{pmatrix}}{rows}\\end{{pmatrix}}$ (the column after "
        "the bar is $b$), without row swaps. Give the pivots "
        "$(r_{11}, r_{22}, r_{33}, r_{44})$ and the solution.",
        fields=(
            Field("pivots", "pivots $(r_{11}, r_{22}, r_{33}, r_{44})$", pf, "vector"),
            Field(
                "x",
                "$x = (x_1, x_2, x_3, x_4)$",
                xf,
                "vector",
                mistakes=(
                    (
                        tuple(reversed(xf)),
                        "Back substitution finds x₄ first, but give the answer "
                        "in the order x₁, x₂, x₃, x₄.",
                    ),
                ),
            ),
        ),
        steps=(
            "Work column by column. In column k subtract "
            "$\\ell_{ik} = a_{ik} / a_{kk}$ times row k from every row $i > k$, "
            "the entry after the bar included. Zeros already in place save "
            "their row operation.",
            f"The pivots are {_tup(pf)}; the last row reads "
            f"${_show(pf[3])}\\, x_4 = {_show(pf[3] * xf[3])}$.",
            f"Back substitution from the bottom gives $x = {_tex_vec(xf)}$. "
            "Check: $A x = b$.",
        ),
        seed=seed,
    )


def _alpha(c: int) -> str:
    """alpha + c in LaTeX, the sign folded in."""
    if c == 0:
        return "\\alpha"
    return f"\\alpha {'-' if c < 0 else '+'} {abs(c)}"


def _plus(first: str, c: int, symbol: str) -> str:
    """first + c symbol in LaTeX, without a term for c = 0."""
    if c == 0:
        return first
    return f"{first} {'-' if c < 0 else '+'} {_coef(F(abs(c)))}{symbol}"


def parametric_system(seed: int) -> Exercise:
    """A 3 x 3 system with a parameter: its two critical values and one solve.

    Without the first unknown the system reads y + alpha z = s and
    (alpha - p - q) y - p q z = -q s. Elimination leaves the pivot
    -(alpha - p)(alpha - q) and the right-hand side -s (alpha - p): at
    alpha = p both vanish, at alpha = q only the pivot does.
    """
    rng = np.random.default_rng(seed)
    while True:
        p, q = (int(v) for v in rng.choice(np.arange(-4, 5), size=2, replace=False))
        s = int(_pick(rng, [-6, -4, -3, -2, 2, 3, 4, 6]))
        al = int(rng.integers(-5, 6))
        a, b, r1 = (int(v) for v in rng.integers(-4, 5, size=3))
        m2, m3 = (int(_pick(rng, [-3, -2, -1, 1, 2, 3])) for _ in range(2))
        if al in (p, q) or a == 0 or b == 0:
            continue
        x3 = F(s, al - q)
        x2 = s - al * x3
        x1 = r1 - a * x2 - b * x3
        if x3.denominator <= 2 and _small([x1, x2, x3], 2, 40):
            break
    t = -q * s
    # row = (fixed part, multiple of alpha); the last entry is the right-hand side
    fixed = [
        [1, a, b, r1],
        [m2, m2 * a + 1, m2 * b, m2 * r1 + s],
        [m3, m3 * a - p - q, m3 * b - p * q, m3 * r1 + t],
    ]
    slope = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]]
    order = [int(i) for i in rng.permutation(3)]
    fixed, slope = [fixed[i] for i in order], [slope[i] for i in order]
    at = [
        [F(c + k * al) for c, k in zip(cs, ks, strict=True)]
        for cs, ks in zip(fixed, slope, strict=True)
    ]
    x = _fv(
        la.gauss_solve(
            [[float(v) for v in row[:3]] for row in at], [float(row[3]) for row in at]
        )
    )
    body = r" \\ ".join(
        " & ".join(_alpha(c) if k else str(c) for c, k in zip(cs, ks, strict=True))
        for cs, ks in zip(
            [row[:3] for row in fixed], [row[:3] for row in slope], strict=True
        )
    )
    place = [order.index(i) + 1 for i in range(3)]
    f_p, f_q = _shift("\\alpha", p, "-"), _shift("\\alpha", q, "-")
    pivot = f"{f_p}\\,{f_q}"
    lin = f"({_alpha(-p - q)})" if p + q else "\\alpha"
    lin_x2 = lin + "\\, x_2"
    swapped = (
        "Swapped: with a zero pivot, a right-hand side that is also zero gives "
        "infinitely many solutions, any other one gives none."
    )
    return Exercise(
        kind="parametric_system",
        title="For which parameter is the system solvable?",
        data={"fixed": fixed, "slope": slope, "alpha": al},
        question=f"The matrix of $\\begin{{pmatrix}}{body}\\end{{pmatrix}} x = "
        f"{_tex_vec([F(row[3]) for row in fixed])}$ contains the parameter "
        "$\\alpha$ twice. The system has exactly one solution for all "
        "$\\alpha$ except two values. For which value has it no solution, for "
        f"which infinitely many? Also solve it for $\\alpha = {al}$.",
        fields=(
            Field(
                "none",
                "no solution for $\\alpha =$",
                F(q),
                mistakes=((F(p), swapped), (F(-q), "Check the sign of the root.")),
            ),
            Field(
                "many",
                "infinitely many solutions for $\\alpha =$",
                F(p),
                mistakes=((F(q), swapped), (F(-p), "Check the sign of the root.")),
            ),
            Field(
                "x",
                f"$x = (x_1, x_2, x_3)$ for $\\alpha = {al}$",
                x,
                "vector",
                mistakes=((tuple(reversed(x)), "Give x in the order x₁, x₂, x₃."),),
            ),
        ),
        steps=(
            f"Take row {place[0]} as the pivot row, it has a 1 in front of $x_1$ "
            f"and no parameter. Subtract {_pr(F(m2))} times this row from row "
            f"{place[1]} and {_pr(F(m3))} times it from row {place[2]}. That "
            f"leaves $x_2 + \\alpha\\, x_3 = {s}$ and "
            f"${_plus(lin_x2, -p * q, 'x_3')} = {t}$.",
            f"Eliminate $x_2$ with the first of these: the last equation becomes "
            f"$-{pivot}\\, x_3 = {-s}\\,{f_p}$, since "
            f"${-p * q} - \\alpha\\,{lin} = -{pivot}$.",
            f"For $\\alpha = {p}$ it reads $0 = 0$: $x_3$ is free, there are "
            f"infinitely many solutions. For $\\alpha = {q}$ it reads "
            f"$0 = {-s * (q - p)}$: no solution. For every other value "
            f"$x_3 = {s} / {f_q}$ is determined.",
            f"For $\\alpha = {al}$: $x_3 = {_show(x[2])}$, $x_2 = {s} - "
            f"{_pr(F(al))} \\cdot {_pr(x[2])} = {_show(x[1])}$, and row "
            f"{place[0]} gives $x_1 = {_show(x[0])}$.",
        ),
        seed=seed,
    )


def parabola_from_conditions(seed: int) -> Exercise:
    """A parabola from two values and one slope: a 3 x 3 system and its gap."""
    rng = np.random.default_rng(seed)
    while True:
        x1, x2 = sorted(
            int(v) for v in rng.choice(np.arange(-3, 5), size=2, replace=False)
        )
        x3 = int(rng.integers(-3, 5))
        y1, y2, m = (int(v) for v in rng.integers(-6, 9, size=3))
        if 2 * x3 == x1 + x2:
            continue  # singular
        V = np.array([[1, x1, x1**2], [1, x2, x2**2], [0, 1, 2 * x3]], dtype=float)
        c = _fv(la.gauss_solve(V, [float(y1), float(y2), float(m)]))
        if c[2] != 0 and _small(c, 6, 40):
            break
    det = F((x2 - x1) * (2 * x3 - x1 - x2))
    gap = F(x1 + x2, 2)
    # the last row with x3 instead of 2 x3
    wrong_c: tuple[tuple[object, str], ...] = ()
    if x3 != x1 + x2:
        W = V.copy()
        W[2, 2] = x3
        bad = _fv(np.linalg.solve(W, [float(y1), float(y2), float(m)]))
        wrong_c = (
            (bad, "The derivative of c₂ x² is 2 c₂ x: the last row ends in 2x₃."),
        )
    chord, lever = F(y2 - y1, x2 - x1), F(2 * x3 - x1 - x2)
    return Exercise(
        kind="parabola_from_conditions",
        title="A parabola from two values and a slope",
        data={"x": (x1, x2, x3), "y": (y1, y2, m)},
        question="A parabola $p(x) = c_0 + c_1 x + c_2 x^2$ is to satisfy "
        f"$p({x1}) = {y1}$, $p({x2}) = {y2}$ and, for its slope, "
        f"$p'({x3}) = {m}$. Write the three conditions, in this order, as "
        "$V c = d$ with $c = (c_0, c_1, c_2)$. Give $\\det V$ and $c$. If the "
        f"slope were prescribed at another position $x_3$ instead of at ${x3}$, "
        "for which $x_3$ would $V$ be singular?",
        fields=(
            Field(
                "det",
                "$\\det V$",
                det,
                mistakes=(
                    (-det, "Check the sign: keep the order value, value, slope."),
                ),
            ),
            Field(
                "c",
                "$c = (c_0, c_1, c_2)$",
                c,
                "vector",
                mistakes=(
                    *wrong_c,
                    (tuple(reversed(c)), "Give c in the order c₀, c₁, c₂."),
                ),
            ),
            Field(
                "gap",
                "singular for $x_3 =$",
                gap,
                mistakes=(
                    (F(x1 + x2), "The last factor is 2x₃ − x₁ − x₂: divide by 2."),
                ),
            ),
        ),
        steps=(
            f"The rows are $(1, x_1, x_1^2)$, $(1, x_2, x_2^2)$ and, since "
            f"$p'(x) = c_1 + 2 c_2 x$, $(0, 1, 2 x_3)$: "
            f"$V = {_tex_mat(_int_mat(V))}$, $d = {_tex_vec([F(y1), F(y2), F(m)])}$.",
            f"Row 2 minus row 1 is $(0, {x2 - x1}, {x2**2 - x1**2})$; divided by "
            f"$x_2 - x_1 = {x2 - x1}$ it reads ${_plus('c_1', x1 + x2, 'c_2')} = "
            f"{_show(chord)}$, the slope of the chord.",
            f"Subtract this from the slope row ${_plus('c_1', 2 * x3, 'c_2')} = "
            f"{m}$: ${_coef(lever)}c_2 = {_show(m - chord)}$"
            + ("" if lever == 1 else f", so $c_2 = {_show(c[2])}$")
            + f". Then $c_1 = {_show(c[1])}$ and $c_0 = {_show(c[0])}$.",
            "The pivots give $\\det V = (x_2 - x_1)(2 x_3 - x_1 - x_2) = "
            f"{_show(det)}$.",
            f"It vanishes for $x_3 = (x_1 + x_2) / 2 = {_show(gap)}$: at the "
            "midpoint every parabola has the slope of its chord, so a slope "
            "prescribed there repeats the first two conditions or contradicts "
            "them.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Elimination with three significant digits
# --------------------------------------------------------------------------


_DEC3 = FloatSystem(10, 3, -20, 20)


class _TieWatch:
    """A FloatSystem that also notes whether a rounding hit an exact tie."""

    def __init__(self, system: FloatSystem) -> None:
        self.system = system
        self.tie = False

    def round(self, x) -> Fraction:
        lo, hi = self.system.round(x, "down"), self.system.round(x, "up")
        if lo != hi and F(x) - lo == hi - F(x):
            self.tie = True
        return self.system.round(x)


def _ftex_q(a: Fraction, b: Fraction) -> str:
    """The quotient a / b, reduced, in LaTeX: 1, \\frac{1}{3}."""
    x = F(a) / F(b)
    return (
        _show(x)
        if x.denominator == 1
        else f"\\frac{{{x.numerator}}}{{{x.denominator}}}"
    )


def three_digit_elimination(seed: int) -> Exercise:
    """2 x 2 elimination in three digits: a badly scaled row wins the pivot."""
    rng = np.random.default_rng(seed)
    while True:
        big = F(int(_pick(rng, [1, 2, 3, 4, 5, 6, 8, -1, -2, -3, -4]))) * int(
            _pick(rng, [1000, 10000])
        )
        p = F(int(_pick(rng, [3, 4, 5, 6, 7, 8, 9, -4, -5, -7])))
        q = F(int(_pick(rng, [1, 2, 3, 4, 5, -1, -2, -3])))
        r = F(int(_pick(rng, [1, 2, 3, 4, -1, -2, -3])))
        if abs(q) >= abs(p):
            continue  # ordinary column pivoting must choose the scaled-up row
        b_big = F(int(rng.integers(-9, 10))) * _pick(rng, [1000, 10000])
        b_small = F(int(rng.integers(-9, 10)))
        det = p * r - big * q
        if det == 0 or b_big == 0:
            continue
        exact = [(b_big * r - big * b_small) / det, (p * b_small - q * b_big) / det]
        if abs(exact[0]) < F(1, 10) or abs(exact[1]) < F(1, 10):
            continue
        rows, rhs = [[p, big], [q, r]], [b_big, b_small]
        watch = _TieWatch(_DEC3)
        try:
            col = la.gauss_solve_rounded(rows, rhs, watch, pivoting=False)
            sca = la.gauss_solve_rounded(rows[::-1], rhs[::-1], watch, pivoting=False)
        except (ValueError, OverflowError):
            continue
        if watch.tie or not _small([*col.x, *sca.x], 1000, 9999):
            continue
        # column pivoting loses the well-scaled row completely ...
        if col.R[1][1] != -_DEC3.round(col.multipliers[0][1] * big):
            continue
        if col.y[1] != -_DEC3.round(col.multipliers[0][1] * b_big):
            continue
        # ... and must be visibly wrong, scaled pivoting close
        if abs(col.x[0] - exact[0]) < abs(exact[0]) / 5:
            continue
        if any(abs(v - w) > abs(w) / 100 for v, w in zip(sca.x, exact, strict=True)):
            continue
        # the exact solution, typed with many digits, must not pass for a
        # 3-digit result that differs from its rounded value
        if any(
            _near(w, v) and v != _DEC3.round(w)
            for xs in (col.x, sca.x)
            for v, w in zip(xs, exact, strict=True)
        ):
            continue
        break
    first = bool(rng.integers(0, 2))  # the row with the large entries on top?
    A = rows if first else rows[::-1]
    b = rhs if first else rhs[::-1]
    big_row, small_row = (1, 2) if first else (2, 1)
    l_col, l_sca = col.multipliers[0][1], sca.multipliers[0][1]
    exact_rd = [_DEC3.round(v) for v in exact]
    round_hint = (
        "Round after every single operation (multiplier, product, "
        "difference, quotient), not only at the end."
    )
    col_hint = (
        "That is the result of scaled pivoting. Ordinary column pivoting only "
        "looks at |a_i1| and takes the larger one."
    )
    sca_hint = (
        "That is the result of ordinary column pivoting. Divide |a_i1| by the "
        "largest entry of its row before you compare."
    )
    exact_dec = ", ".join(f"{float(v):.5g}" for v in exact)
    ratio_big = f"${_ftex_q(abs(p), abs(big))}$"
    ratio_small = f"${_ftex_q(abs(q), max(abs(q), abs(r)))}$"
    return Exercise(
        kind="three_digit_elimination",
        title="Elimination with three significant digits",
        data={"A": A, "b": b, "exact": exact, "small_row": small_row},
        question=f"Solve ${_tex_mat(A)} x = {_tex_vec(b)}$ by Gaussian "
        "elimination in decimal arithmetic with 3 significant digits: round "
        "every intermediate result to 3 digits (e.g. $4.5678 \\to 4.57$, "
        "$-82361 \\to -82400$). (a) Column pivoting: the row with the larger "
        "$|a_{i1}|$ is the pivot row. (b) Scaled pivoting: the row with the "
        "larger quotient $|a_{i1}| / \\max_j |a_{ij}|$ is the pivot row; the "
        "scaling only decides the order, the elimination works with the original "
        "rows. Decimal answers such as 0.333 are fine.",
        fields=(
            _DecimalField(
                "x1_col",
                "(a) $x_1$ with column pivoting",
                col.x[0],
                mistakes=((sca.x[0], col_hint), (exact_rd[0], round_hint)),
            ),
            _DecimalField(
                "x2_col",
                "(a) $x_2$ with column pivoting",
                col.x[1],
                mistakes=((sca.x[1], col_hint), (exact_rd[1], round_hint)),
            ),
            Field(
                "row",
                "(b) number of the pivot row (1 or 2)",
                F(small_row),
                mistakes=((F(big_row), "Compare the quotients, not the |a_i1|."),),
            ),
            _DecimalField(
                "x1_sca",
                "(b) $x_1$ with scaled pivoting",
                sca.x[0],
                mistakes=((col.x[0], sca_hint), (exact_rd[0], round_hint)),
            ),
            _DecimalField(
                "x2_sca",
                "(b) $x_2$ with scaled pivoting",
                sca.x[1],
                mistakes=((col.x[1], sca_hint), (exact_rd[1], round_hint)),
            ),
        ),
        steps=(
            f"(a) ${_show(abs(p))} > {_show(abs(q))}$, so row {big_row} is the "
            f"pivot row. $\\ell = \\mathrm{{rd}}({_dec(q)} / {_pdec(p)}) = "
            f"{_dec(l_col)}$, then $\\mathrm{{rd}}({_dec(r)} - \\mathrm{{rd}}("
            f"{_pdec(l_col)} \\cdot {_pdec(big)})) = {_dec(col.R[1][1])}$ in the "
            f"matrix and $\\mathrm{{rd}}({_dec(b_small)} - \\mathrm{{rd}}("
            f"{_pdec(l_col)} \\cdot {_pdec(b_big)})) = {_dec(col.y[1])}$ on the "
            f"right: next to the huge numbers, row {small_row} is rounded away.",
            f"Back substitution: $x_2 = {_dec(col.x[1])}$ and $x_1 = "
            f"\\mathrm{{rd}}(\\mathrm{{rd}}({_dec(b_big)} - \\mathrm{{rd}}("
            f"{_pdec(big)} \\cdot {_pdec(col.x[1])})) / {_pdec(p)}) = "
            f"{_dec(col.x[0])}$.",
            f"(b) The quotients are {ratio_big} for row {big_row} and "
            f"{ratio_small} for row {small_row}: row {small_row} is the "
            f"pivot row. $\\ell = \\mathrm{{rd}}({_dec(p)} / {_pdec(q)}) = "
            f"{_dec(l_sca)}$, and $x = ({_dec(sca.x[0])}, {_dec(sca.x[1])})$.",
            f"The exact solution is about $({exact_dec})$. Divided by its largest "
            f"entry, row {big_row} starts with a number of size only "
            f"{ratio_big}: multiplying an equation by a large factor "
            "changes nothing in the problem, but it deceives column pivoting.",
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Norms, condition and perturbations
# --------------------------------------------------------------------------


def matrix_norms(seed: int) -> Exercise:
    """||A||_1, ||A||_inf, ||A^-1||_inf and condition numbers of a 2 x 2 A."""
    rng = np.random.default_rng(seed)
    while True:
        A = rng.integers(-6, 7, size=(2, 2)).astype(float)
        d = round(np.linalg.det(A))
        if d not in (-4, -3, -2, -1, 1, 2, 3, 4) or np.count_nonzero(A) < 3:
            continue
        n1, ninf = cd.induced_norm(A, 1), cd.induced_norm(A, np.inf)
        if n1 == ninf or _published_matrix(A):
            continue
        break
    Af = _int_mat(A)
    inv = [[Af[1][1] / d, -Af[0][1] / d], [-Af[1][0] / d, Af[0][0] / d]]
    inv_inf = max(abs(inv[0][0]) + abs(inv[0][1]), abs(inv[1][0]) + abs(inv[1][1]))
    k_inf = _frac(cd.condition_number(A, np.inf))
    k_1 = _frac(cd.condition_number(A, 1))
    no_abs = F(int(max(np.sum(A, axis=1))))
    swap = "Swapped: ||A||₁ is the largest column sum, ||A||_∞ the largest row sum."
    return Exercise(
        kind="matrix_norms",
        title="Matrix norms and the condition number",
        data={"A": Af},
        question=f"For $A = {_tex_mat(Af)}$ compute $\\Vert A\\Vert_1$, "
        "$\\Vert A\\Vert_\\infty$, $\\Vert A^{-1}\\Vert_\\infty$ and the "
        "condition numbers $\\kappa_\\infty(A)$ and $\\kappa_1(A)$.",
        fields=(
            Field(
                "n1", "$\\Vert A\\Vert_1$", _frac(n1), mistakes=((_frac(ninf), swap),)
            ),
            Field(
                "ninf",
                "$\\Vert A\\Vert_\\infty$",
                _frac(ninf),
                mistakes=(
                    (_frac(n1), swap),
                    (no_abs, "Add the absolute values |a_ij|, not the signed entries."),
                ),
            ),
            Field("inv_inf", "$\\Vert A^{-1}\\Vert_\\infty$", inv_inf),
            Field(
                "k_inf",
                "$\\kappa_\\infty(A)$",
                k_inf,
                mistakes=(
                    (
                        _frac(n1) * inv_inf,
                        "Use the same norm for A and A⁻¹: κ_∞ = ||A||_∞ ||A⁻¹||_∞.",
                    ),
                ),
            ),
            Field("k_1", "$\\kappa_1(A)$", k_1),
        ),
        steps=(
            f"Column sums of $|a_{{ij}}|$: the largest is "
            f"$\\Vert A\\Vert_1 = {_show(_frac(n1))}$. Row sums: "
            f"$\\Vert A\\Vert_\\infty = {_show(_frac(ninf))}$.",
            f"$\\det A = {d}$, so $A^{{-1}} = \\frac{{1}}{{{d}}}"
            f"{_tex_mat([[Af[1][1], -Af[0][1]], [-Af[1][0], Af[0][0]]])} = "
            f"{_tex_mat(inv)}$ and $\\Vert A^{{-1}}\\Vert_\\infty = "
            f"{_show(inv_inf)}$.",
            f"$\\kappa_\\infty = \\Vert A\\Vert_\\infty \\Vert A^{{-1}}"
            f"\\Vert_\\infty = {_show(k_inf)}$ and $\\kappa_1 = {_show(k_1)}$. "
            "Both are at least 1: the ratio of the largest to the smallest "
            "stretch of a unit vector.",
        ),
        seed=seed,
    )


_TRIPLES = ((3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13), (8, 15, 17), (15, 8, 17))


def special_norms(seed: int) -> Exercise:
    """2-norm, determinant and kappa_2 of a diagonal or orthogonal matrix."""
    rng = np.random.default_rng(seed)
    kind = int(rng.integers(0, 3))
    if kind == 0:
        n = int(_pick(rng, [2, 3]))
        while True:
            d = [F(int(v)) for v in rng.choice([-6, -4, -3, -2, -1, 1, 2, 3, 5], n)]
            if len({abs(v) for v in d}) == n and any(v < 0 for v in d):
                break
        M = [[d[i] if i == j else F(0) for j in range(n)] for i in range(n)]
        name = "diagonal"
        why = "For a diagonal $D$, $\\Vert D\\Vert_2 = \\max_i |d_{ii}|$."
    else:
        a, b, c = _pick(rng, _TRIPLES)
        cs, sn = F(a, c) * _pick(rng, [1, -1]), F(b, c) * _pick(rng, [1, -1])
        if kind == 1:
            M = [[cs, -sn], [sn, cs]]
            name = "a rotation"
        else:
            M = [[cs, sn], [sn, -cs]]
            name = "a reflection"
        why = (
            "$Q^T Q = I$, so $\\Vert Q x\\Vert_2 = \\Vert x\\Vert_2$ for every "
            "$x$: $\\Vert Q\\Vert_2 = 1$."
        )
    Mf = np.array([[float(v) for v in row] for row in M])
    norm2 = _frac(cd.induced_norm(Mf, 2))
    kappa2 = _frac(cd.condition_number(Mf, 2))
    det = _frac(np.linalg.det(Mf))
    signed_max = max(M[i][i] for i in range(len(M)))
    mistakes_norm = (
        ((signed_max, "Take the largest |d_ii|, the absolute value."),)
        if kind == 0
        else ()
    )
    det_hint = (
        "det of a diagonal matrix: the product of the diagonal, signs included.",
        "A rotation keeps orientation: det = c² + s² = 1.",
        "A reflection reverses orientation: det = −1.",
    )[kind]
    return Exercise(
        kind="special_norms",
        title="2-norms of diagonal and orthogonal matrices",
        data={"M": M, "kind": ("diagonal", "rotation", "reflection")[kind]},
        question=f"Give $\\Vert A\\Vert_2$, $\\det A$ and $\\kappa_2(A)$ for "
        f"$A = {_tex_mat(M)}$.",
        fields=(
            Field("norm2", "$\\Vert A\\Vert_2$", norm2, mistakes=mistakes_norm),
            Field("det", "$\\det A$", det, mistakes=((-det, det_hint),)),
            Field("kappa2", "$\\kappa_2(A)$", kappa2),
        ),
        steps=(
            f"$A$ is {name}. {why}",
            f"$\\det A = {_show(det)}$, the product of the diagonal entries."
            if kind == 0
            else f"$\\det A = {_show(det)}$. For an orthogonal matrix "
            "$\\det(Q)^2 = \\det(Q^T Q) = 1$, so $\\det Q = \\pm 1$.",
            f"$\\kappa_2 = \\Vert A\\Vert_2 \\Vert A^{{-1}}\\Vert_2 = {_show(kappa2)}$"
            + (
                " (largest over smallest $|d_{ii}|$)."
                if kind == 0
                else ": orthogonal matrices are perfectly conditioned, the "
                "reason why QR never amplifies errors."
            ),
        ),
        seed=seed,
    )


def perturbation_exercise(seed: int) -> Exercise:
    """The bound 2 eps kappa / (1 - eps kappa) for perturbed A and b."""
    rng = np.random.default_rng(seed)
    q = _pick(
        rng,
        [F(2), F(4), F(5), F(8), F(10), F(20), F(25), F(50), F(200), F(500)]
        + [F(1, 2), F(1)],
    )
    k = int(_pick(rng, [3, 4])) if q >= 2 else 3  # kappa stays below 10^4
    eps = F(1, 10**k)
    kappa = F(10**k) / q
    norm_A = _pick(rng, [F(2), F(4), F(5), F(10)])
    norm_inv = kappa / norm_A
    product = eps * kappa
    meaningful = "yes" if product < 1 else "no"
    fields = [
        Field(
            "kappa",
            "$\\kappa(A)$",
            kappa,
            mistakes=((norm_A / norm_inv, "κ = ||A|| · ||A⁻¹||, a product."),),
        ),
        Field("ek", "$\\varepsilon\\, \\kappa(A)$", product),
        Field(
            "ok",
            "is $A + \\delta A$ guaranteed nonsingular? (yes / no)",
            meaningful,
            "choice",
            mistakes=(
                (
                    "yes" if meaningful == "no" else "no",
                    "A + δA is nonsingular whenever ||δA|| < 1 / ||A⁻¹||, "
                    "i.e. ε κ < 1.",
                ),
            ),
            options=("yes", "no"),
        ),
    ]
    if product < 1:
        bound = _frac(cd.perturbation_bound(float(kappa), float(eps)))
        fields.append(
            Field(
                "bound",
                "bound for $\\Vert\\delta x\\Vert / \\Vert x\\Vert$",
                bound,
                mistakes=(
                    (2 * product, "Keep the denominator 1 − ε κ."),
                    (
                        product / (1 - product),
                        "Both A and b are perturbed: ε_A + ε_b = 2ε.",
                    ),
                ),
            )
        )
        verdict = (
            f"$\\frac{{2 \\varepsilon \\kappa}}{{1 - \\varepsilon \\kappa}} = "
            f"{_show(bound)}$: "
            + (
                "small: the bound guarantees that $x$ keeps some correct digits."
                if bound < F(1, 10)
                else "the bound guarantees no more than about one correct digit."
                if bound < 1
                else "the bound guarantees nothing: the error may be as large "
                "as $x$ itself or larger."
            )
            + " It is a worst case; the actual error may be much smaller."
        )
    else:
        verdict = (
            "$\\varepsilon \\kappa \\geq 1$: $A + \\delta A$ may be singular and the "
            "theorem gives no bound at all; the data do not determine $x$."
        )
    return Exercise(
        kind="perturbation_bound",
        title="Perturbation bound for a linear system",
        data={"eps": eps, "kappa": kappa},
        question=f"A matrix has $\\Vert A\\Vert = {_show(norm_A)}$ and "
        f"$\\Vert A^{{-1}}\\Vert = {_show(norm_inv)}$. Both $A$ and $b$ are "
        f"known only up to relative errors $\\varepsilon = 10^{{-{k}}}$: "
        "$\\Vert\\delta A\\Vert \\leq \\varepsilon \\Vert A\\Vert$, "
        "$\\Vert\\delta b\\Vert \\leq \\varepsilon \\Vert b\\Vert$. Compute "
        "$\\kappa(A)$ and $\\varepsilon\\, \\kappa(A)$, decide whether "
        "$A + \\delta A$ is guaranteed to be nonsingular and, if so, bound the "
        "relative change of the solution of $A x = b$.",
        fields=tuple(fields),
        steps=(
            f"$\\kappa(A) = \\Vert A\\Vert\\, \\Vert A^{{-1}}\\Vert = "
            f"{_show(kappa)}$, so $\\varepsilon \\kappa = {_show(product)}$.",
            "If $\\varepsilon \\kappa < 1$, then "
            "$\\Vert A^{-1} \\delta A\\Vert < 1$ and $A + \\delta A$ is "
            "nonsingular, and $\\frac{\\Vert\\delta x\\Vert}{\\Vert x\\Vert} "
            "\\leq \\frac{\\kappa}{1 - \\varepsilon \\kappa}"
            "(\\varepsilon + \\varepsilon)$.",
            verdict,
        ),
        seed=seed,
    )


# --------------------------------------------------------------------------
# Symmetric factorisation, QR, structure
# --------------------------------------------------------------------------


def ldlt_exercise(seed: int) -> Exercise:
    """A = L D L^T of a symmetric 3 x 3 matrix (definite or indefinite)."""
    rng = np.random.default_rng(seed)
    while True:
        L0 = np.eye(3)
        L0[np.tril_indices(3, -1)] = rng.integers(-2, 3, size=3)
        d0 = rng.choice([1.0, 2.0, 3.0, 4.0, -1.0, -2.0], size=3)
        if np.count_nonzero(L0[np.tril_indices(3, -1)]) < 2:
            continue
        A = L0 @ np.diag(d0) @ L0.T
        if np.max(np.abs(A)) <= 20 and not _published_matrix(A):
            break
    L, d = la.ldlt(A)
    Lf, df = _fr(L), _fv(d)
    Af = _int_mat(A)
    spd = "yes" if all(v > 0 for v in df) else "no"
    # Sylvester's law of inertia: A has the signs of d as its eigenvalue signs
    if spd == "yes":
        verdict = (
            "All $d_j > 0$: $A$ is positive definite, and "
            "$G = L\\, \\mathrm{diag}(\\sqrt{d_j})$ is its Cholesky factor."
        )
    elif all(v < 0 for v in df):
        verdict = (
            "All $d_j < 0$: $A$ is negative definite ($-A$ is positive "
            "definite). Cholesky stops at once, at the radicand "
            "$a_{11} = d_1 < 0$, while $L D L^T$ exists."
        )
    else:
        verdict = (
            "The $d_j$ have both signs: $A$ is indefinite (by Sylvester's law "
            "of inertia it has as many positive and negative eigenvalues as "
            "$D$ has positive and negative entries). Cholesky would stop at "
            "the first negative radicand $d_j$, while $L D L^T$ exists."
        )
    naive32 = Af[2][1] / df[1]
    return Exercise(
        kind="ldlt",
        title="LDL$^T$ factorisation of a symmetric matrix",
        data={"A": Af},
        question=f"Compute $A = L D L^T$ ($L$ unit lower triangular, "
        f"$D = \\mathrm{{diag}}(d_1, d_2, d_3)$) for the symmetric matrix "
        f"$A = {_tex_mat(Af)}$, without pivoting. Is $A$ positive definite?",
        fields=(
            Field(
                "d",
                "$(d_1, d_2, d_3)$",
                df,
                "vector",
                mistakes=(
                    (
                        tuple(Af[i][i] for i in range(3)),
                        "d_j is the pivot after elimination, d_j = a_jj − Σ ℓ_jk² d_k, "
                        "not a_jj itself.",
                    ),
                ),
            ),
            Field("l21", "$\\ell_{21}$", Lf[1][0]),
            Field("l31", "$\\ell_{31}$", Lf[2][0]),
            Field(
                "l32",
                "$\\ell_{32}$",
                Lf[2][1],
                mistakes=(
                    (naive32, "Subtract ℓ₃₁ ℓ₂₁ d₁ from a₃₂ before dividing by d₂."),
                ),
            ),
            Field(
                "spd",
                "positive definite? (yes / no)",
                spd,
                "choice",
                mistakes=(
                    (
                        "yes" if spd == "no" else "no",
                        "A symmetric A is positive definite exactly when all d_j > 0.",
                    ),
                ),
                options=("yes", "no"),
            ),
        ),
        steps=(
            "Column 1: $d_1 = a_{11}$, $\\ell_{i1} = a_{i1} / d_1$.",
            "Column 2: $d_2 = a_{22} - \\ell_{21}^2 d_1$, "
            "$\\ell_{32} = (a_{32} - \\ell_{31} \\ell_{21} d_1) / d_2$.",
            "Column 3: $d_3 = a_{33} - \\ell_{31}^2 d_1 - \\ell_{32}^2 d_2$.",
            f"$L = {_tex_mat(Lf)}$, $d = {_tup(df)}$. {verdict}",
        ),
        seed=seed,
    )


def _hessenberg_with_rational_rotations(rng: np.random.Generator):
    """An integer 4 x 3 upper Hessenberg A whose three Givens rotations are rational.

    Column by column: the rotations found so far act on the free entries
    above the subdiagonal, which are chosen so that the current diagonal
    entry and the subdiagonal entry are the legs of a Pythagorean triple.
    """
    values = np.arange(-9, 10)
    while True:
        cols, triples = [], []
        for k in range(3):
            a, b, c = _pick(rng, _TRIPLES)
            a, b = a * int(_pick(rng, [1, -1])), b * int(_pick(rng, [1, -1]))
            free = np.meshgrid(*[values] * (k + 1), indexing="ij")
            head = free[0].ravel()  # the running entry times the product of the c's
            scale = 1
            for m, (a0, b0, c0) in enumerate(triples):
                head = -b0 * head + a0 * scale * free[m + 1].ravel()
                scale *= c0
            hits = np.flatnonzero(head == a * scale)
            if len(hits) == 0:
                break
            hit = int(_pick(rng, hits))
            cols.append([int(g.ravel()[hit]) for g in free] + [b] + [0] * (2 - k))
            triples.append((a, b, c))
        if len(cols) == 3 and sum(1 for col in cols for v in col if v) >= 8:
            return [[F(col[i]) for col in cols] for i in range(4)]


def givens_residual_norms(seed: int) -> Exercise:
    """Three rotations on a 4 x 3 Hessenberg matrix: residuals without solving."""
    rng = np.random.default_rng(seed)
    while True:
        A = _hessenberg_with_rational_rotations(rng)
        beta = F(int(_pick(rng, [5, 10, 13, 15, 20, 25, 26, 30, 50])))
        M = [[*row, beta if i == 0 else F(0)] for i, row in enumerate(A)]
        cs: list[tuple[Fraction, Fraction]] = []
        abr: list[tuple[Fraction, Fraction, Fraction]] = []
        res: list[Fraction] = []
        for k in range(3):
            a_, b_ = M[k][k], M[k + 1][k]
            c_f, s_f = eigen.givens_rotation(float(a_), float(b_))
            c_r, s_r = _frac(c_f), _frac(s_f)
            cs.append((c_r, s_r))
            abr.append((a_, b_, c_r * a_ + s_r * b_))
            top = [c_r * u + s_r * v for u, v in zip(M[k], M[k + 1], strict=True)]
            low = [-s_r * u + c_r * v for u, v in zip(M[k], M[k + 1], strict=True)]
            M[k], M[k + 1] = top, low
            res.append(abs(low[3]))
        if all(v.denominator <= 1000 for v in [*res, *(row[3] for row in M)]):
            break
    c_vec, s_vec = (tuple(v) for v in zip(*cs, strict=True))
    diag = tuple(M[k][k] for k in range(3))
    single = tuple(beta * abs(v) for v in s_vec)
    cosines = tuple(
        beta * abs(v)
        for v in (c_vec[0], c_vec[0] * c_vec[1], c_vec[0] * c_vec[1] * c_vec[2])
    )
    return Exercise(
        kind="givens_residual_norms",
        title="Givens rotations and a shrinking residual",
        data={"A": A, "beta": beta},
        question=f"For $A = {_tex_mat(A)}$ and $b = "
        f"{_tex_vec([beta, F(0), F(0), F(0)])}$ let $A_k$ consist of the first $k$ "
        "columns of $A$. Three Givens rotations of the rows (1, 2), then (2, 3), "
        "then (3, 4) make $A$ upper triangular. Rotation $k$ replaces the rows "
        "$k$ and $k + 1$ by $c_k\\, \\mathrm{row}_k + s_k\\, \\mathrm{row}_{k+1}$ "
        "and $-s_k\\, \\mathrm{row}_k + c_k\\, \\mathrm{row}_{k+1}$, with "
        "$c_k = u / r$, $s_k = v / r$, $r = \\sqrt{u^2 + v^2}$, where $u$ is the "
        "current diagonal entry of column $k$ and $v$ the entry below it. Apply "
        "the rotations to $b$ as well, and read off how small the residual "
        "$\\rho_k = \\min_y \\Vert b - A_k y\\Vert_2$ is with the first one, two "
        "and three columns. No least-squares solution $y$ has to be computed.",
        fields=(
            Field(
                "c",
                "$(c_1, c_2, c_3)$",
                c_vec,
                "vector",
                mistakes=(
                    (s_vec, "c belongs to the diagonal entry: c = u / r, s = v / r."),
                ),
            ),
            Field("s", "$(s_1, s_2, s_3)$", s_vec, "vector"),
            Field("diagR", "diagonal of $R$", diag, "vector"),
            Field(
                "rho",
                "$(\\rho_1, \\rho_2, \\rho_3)$",
                tuple(res),
                "vector",
                mistakes=(
                    (
                        single,
                        "Each rotation acts on the entry the previous one left: "
                        "the factors |s_k| multiply up.",
                    ),
                    (
                        cosines,
                        "The entry that moves down is multiplied by −s, not by c.",
                    ),
                ),
            ),
        ),
        steps=(
            *(
                f"Rows {k + 1} and {k + 2}: $u = {_show(u)}$, $v = {_show(v)}$, "
                f"$r = {_show(r)}$, so $c_{k + 1} = {_show(cs[k][0])}$, "
                f"$s_{k + 1} = {_show(cs[k][1])}$."
                for k, (u, v, r) in enumerate(abr)
            ),
            "With $Q^T = G_3 G_2 G_1$ this gives "
            f"$Q^T A = {_tex_mat([row[:3] for row in M])}$ and "
            f"$Q^T b = {_tex_vec([row[3] for row in M])}$.",
            "Rotations keep the 2-norm. After $k$ of them $A_k$ has zeros below "
            "row $k$, so $y$ can cancel the first $k$ entries of the rotated $b$ "
            "but not entry $k + 1$: its absolute value is $\\rho_k$.",
            "Only the first entry of $b$ is nonzero, so "
            "$\\rho_k = |s_k|\\, \\rho_{k-1}$ with $\\rho_0 = \\Vert b\\Vert_2 = "
            f"{_show(beta)}$: $\\rho_1, \\rho_2, \\rho_3 = "
            f"{', '.join(_show(v) for v in res)}$. A full $4 \\times 3$ matrix "
            "would need six rotations instead of three.",
        ),
        seed=seed,
    )


def thomas_exercise(seed: int) -> Exercise:
    """The Thomas algorithm on a 4 x 4 tridiagonal system."""
    rng = np.random.default_rng(seed)
    while True:
        diag = rng.choice([3.0, 4.0, 5.0, -3.0, -4.0], size=4)
        lower = rng.choice([1.0, -1.0, 2.0, 0.0], size=3)
        upper = rng.choice([1.0, -1.0, 2.0, -2.0], size=3)
        A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
        _, R = la.lu_nopivot(A)
        mod = _fv(np.diag(R))
        x0 = rng.integers(-3, 4, size=4).astype(float)
        if np.count_nonzero(lower) < 2 or np.count_nonzero(x0) < 3:
            continue
        if _small(mod, 200, 20) and not _published_matrix(A):
            break
    b = A @ x0
    x = la.thomas(lower, diag, upper, b)
    xf = _fv(x)
    plus = [F(int(diag[0]))]
    for i in range(1, 4):
        plus.append(F(int(diag[i])) + F(int(lower[i - 1] * upper[i - 1])) / plus[-1])
    Af = _int_mat(A)
    return Exercise(
        kind="thomas",
        title="Thomas algorithm",
        data={"A": Af, "b": _fv(b)},
        question=f"Solve the tridiagonal system ${_tex_mat(Af)} x = "
        f"{_tex_vec(_fv(b))}$ with the Thomas algorithm (elimination along "
        "the three diagonals, no pivoting). Give the modified diagonal "
        "$(d_1', d_2', d_3', d_4')$ after the downward sweep and $x$.",
        fields=(
            Field(
                "mod",
                "modified diagonal $(d_1', \\ldots, d_4')$",
                mod,
                "vector",
                mistakes=(
                    (
                        tuple(plus),
                        "Subtract: d_i' = d_i − (ℓ_i / d_{i−1}') u_{i−1}, the "
                        "multiplier times the entry above.",
                    ),
                ),
            ),
            Field(
                "x",
                "$x = (x_1, \\ldots, x_4)$",
                xf,
                "vector",
                mistakes=(
                    (tuple(reversed(xf)), "Give x in the order x₁, x₂, x₃, x₄."),
                ),
            ),
        ),
        steps=(
            "Downward sweep: $m_i = \\ell_i / d_{i-1}'$, "
            "$d_i' = d_i - m_i u_{i-1}$, $b_i' = b_i - m_i b_{i-1}'$ "
            "($\\ell_i$ below, $u_{i-1}$ above the diagonal).",
            f"Modified diagonal: {_tup(mod)}.",
            f"Upward sweep: $x_4 = b_4' / d_4'$, "
            f"$x_i = (b_i' - u_i x_{{i+1}}) / d_i'$, so $x = {_tex_vec(xf)}$. "
            "About $8n$ flops instead of $\\frac{2}{3}n^3$; L and R keep the "
            "band, no fill-in.",
        ),
        seed=seed,
    )


def map_from_point_pairs(seed: int) -> Exercise:
    """A 2 x 2 colour correction H from two colour pairs, used on a third one."""
    rng = np.random.default_rng(seed)
    while True:
        X = rng.integers(0, 10, size=(2, 2)).astype(float)  # columns: colours
        d = round(np.linalg.det(X))
        H = rng.integers(-3, 5, size=(2, 2)).astype(float)
        if d not in (-3, -2, -1, 1, 2, 3) or np.count_nonzero(H) < 3:
            continue
        third = rng.integers(1, 10, size=2).astype(float)
        if np.any(H @ X < 0) or np.any(H @ third < 0):
            continue  # intensities are not negative
        if any(np.array_equal(third, X[:, j]) for j in range(2)):
            continue
        if _published_points([(X[0, 0], X[1, 0]), (X[0, 1], X[1, 1])]):
            continue
        break
    Y = H @ X
    # row i of H solves X^T h_i = (row i of Y)^T: one matrix, two right-hand sides
    P, L, R = la.lu_partial_pivot(X.T)
    rows = la.lu_solve(P, L, R, Y.T)  # columns: h_1, h_2
    h1, h2 = _fv(rows[:, 0]), _fv(rows[:, 1])
    Xf, Yf, tf = _int_mat(X), _int_mat(Y), [F(int(v)) for v in third]
    fixed = _matvec([list(h1), list(h2)], tf)
    turned = _matvec([[h1[0], h2[0]], [h1[1], h2[1]]], tf)

    def col(M, j):
        return f"({_show(M[0][j])}, {_show(M[1][j])})"

    return Exercise(
        kind="map_from_point_pairs",
        title="A linear map from two point pairs",
        data={"X": Xf, "Y": Yf, "third": tf},
        question="A camera mixes its two colour channels (red, green). A linear "
        "correction $y = H x$ with $H \\in \\mathbb{R}^{2 \\times 2}$ is to turn "
        "every measured colour $x$ into the true colour $y$. Two patches with "
        f"known colours fix it: the camera measures $x = {col(Xf, 0)}$ where "
        f"$y = {col(Yf, 0)}$ is true, and $x = {col(Xf, 1)}$ where "
        f"$y = {col(Yf, 1)}$ is true. Set up the linear systems for the entries "
        "of $H$, solve them and give the two rows of $H$. Then correct the "
        f"measured colour $x = {_tup(tf)}$.",
        fields=(
            Field(
                "h1",
                "row 1 $(h_{11}, h_{12})$",
                h1,
                "vector",
                mistakes=(((h1[0], h2[0]), "That is column 1 of H, not row 1."),),
            ),
            Field(
                "h2",
                "row 2 $(h_{21}, h_{22})$",
                h2,
                "vector",
                mistakes=(((h1[1], h2[1]), "That is column 2 of H, not row 2."),),
            ),
            Field(
                "y3",
                f"true colour for $x = {_tup(tf)}$",
                tuple(fixed),
                "vector",
                mistakes=(
                    (tuple(turned), "This used Hᵀ: multiply the rows of H with x."),
                ),
            ),
        ),
        steps=(
            "Each patch gives two equations, four in total for four unknowns. "
            "They split: the true red values involve only $h_{11}, h_{12}$, the "
            "true green values only $h_{21}, h_{22}$.",
            f"Both $2 \\times 2$ systems have the same matrix "
            f"${_tex_mat([[Xf[0][0], Xf[1][0]], [Xf[0][1], Xf[1][1]]])}$ (the "
            "measured colours as rows), so factor it once and solve with two "
            f"right-hand sides: ${_tex_vec([Yf[0][0], Yf[0][1]])}$ and "
            f"${_tex_vec([Yf[1][0], Yf[1][1]])}$.",
            f"$H = {_tex_mat([list(h1), list(h2)])}$. Check: $H$ maps both "
            "measured colours to the true ones.",
            f"The third colour becomes $H x = {_tex_vec(fixed)}$. Two measured "
            "colours that are multiples of each other would not do: the matrix "
            "would be singular.",
        ),
        seed=seed,
    )


def line_through_origin(seed: int) -> Exercise:
    """A spring constant from 4 or 5 readings: slope, residuals, their size."""
    rng = np.random.default_rng(seed)
    while True:
        npts = int(_pick(rng, [4, 5]))
        xs = np.sort(rng.choice(np.arange(1, 9), size=npts, replace=False))
        stiff = int(rng.integers(2, 7)) / 2
        ys = np.rint(stiff * xs + rng.uniform(-1.6, 1.6, size=npts)).astype(int)
        pts = list(zip(xs.tolist(), ys.tolist(), strict=True))
        sxx, sxy = int(np.sum(xs * xs)), int(np.sum(xs * ys))
        if np.any(ys < 1) or _published_points(pts):
            continue
        k = F(sxy, sxx)
        r = [y - k * x for x, y in pts]
        rr = sum((v * v for v in r), F(0))
        if k.denominator > 30 or rr == 0:
            continue
        # no listed mistake may pass for the answer when typed as a decimal
        ratio = F(int(np.sum(ys)), int(np.sum(xs)))
        mean = sum((F(y, x) for x, y in pts), F(0)) / npts
        total = sum(r, F(0))
        absolute = sum((abs(v) for v in r), F(0))
        if not (
            any(_near(m, k) for m in (ratio, mean))
            or any(_near(m, rr) for m in (total, absolute))
        ):
            break
    fit = _frac(ls.lstsq_normal(xs.astype(float)[:, None], ys.astype(float))[0])
    table = ", ".join(f"$F({x}) = {y}$" for x, y in pts)
    return Exercise(
        kind="line_through_origin",
        title="A spring constant by least squares",
        data={"points": pts},
        question="A spring obeys Hooke's law $F = k\\,s$: no extension, no "
        f"force. The force in N was measured at {npts} extensions in cm: {table}. "
        "Write the readings as an overdetermined system $A k = b$ with one "
        "unknown and find the $k$ (in N/cm) that minimises "
        "$\\Vert b - A k\\Vert_2$. Give also the residual vector $r = b - A k$, in "
        "the order of the readings, and $\\Vert r\\Vert_2^2$.",
        fields=(
            Field(
                "k",
                "$k$",
                fit,
                mistakes=(
                    (
                        ratio,
                        "Not Σ F / Σ s: solve the normal equation A^T A k = A^T b.",
                    ),
                    (mean, "The mean of the quotients F / s minimises something else."),
                ),
            ),
            Field(
                "r",
                "$r$",
                tuple(r),
                "vector",
                mistakes=((tuple(-v for v in r), "r = b − A k: measured minus fit."),),
            ),
            Field(
                "rr",
                "$\\Vert r\\Vert_2^2$",
                rr,
                mistakes=(
                    (total, "Square the residuals before you add them."),
                    (absolute, "Add the squares, not the |r_i|."),
                ),
            ),
        ),
        steps=(
            "$A$ is the column of the extensions $s_i$, $b$ the column of the "
            f"forces. $A^T A = \\sum s_i^2 = {sxx}$, "
            f"$A^T b = \\sum s_i F_i = {sxy}$.",
            f"The normal equation is ${sxx}\\, k = {sxy}$, so $k = {_show(k)}$.",
            f"$r = {_tup(r)}$ and $\\Vert r\\Vert_2^2 = {_show(rr)}$. Shorter: "
            "$\\Vert r\\Vert_2^2 = b^T b - k\\, A^T b$, because $r$ is orthogonal "
            "to $A$.",
            f"Check: $A^T r = \\sum s_i r_i = 0$. The plain sum of the residuals "
            f"is {_show(total)}"
            + (", which is a coincidence here" if total == 0 else ", not 0")
            + ": it must vanish only in a fit with an intercept, whose matrix has "
            "a column of ones.",
        ),
        seed=seed,
    )


GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = {
    4: {
        "back substitution": back_substitution_exercise,
        "LR and two right-hand sides": lr_two_right_hand_sides,
        "elimination on [A | b]": augmented_elimination,
        "system with a parameter": parametric_system,
        "parabola from two values and a slope": parabola_from_conditions,
        "elimination with 3 digits": three_digit_elimination,
        "matrix norms and condition": matrix_norms,
        "2-norm of special matrices": special_norms,
        "perturbation bound": perturbation_exercise,
        "LDLᵀ factorisation": ldlt_exercise,
        "Givens rotations and the residual": givens_residual_norms,
        "Thomas algorithm": thomas_exercise,
        "linear map from point pairs": map_from_point_pairs,
        "least squares through the origin": line_through_origin,
    }
}
