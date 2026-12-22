"""Tests for the further chapter-4 practice generators (exercises/practice_ch04)."""

import re
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg

from numprog import exercises as ex
from numprog.exercises import practice_ch04 as p4

GENS = list(p4.GENERATORS[4].items())
SEEDS = range(300)


def _field(e, name):
    return next(f for f in e.fields if f.name == name)


def _floats(v) -> np.ndarray:
    return np.array([float(x) for x in v])


def _mat(M) -> np.ndarray:
    return np.array([[float(v) for v in row] for row in M])


def test_registered_in_the_merged_registry() -> None:
    for name, gen in GENS:
        assert ex.GENERATORS[4][name] is gen
        assert ex.make(name, seed=4).seed == 4
    # names are unique over all chapters (make looks them up by name)
    every = [n for chapter in ex.GENERATORS.values() for n in chapter]
    assert len(every) == len(set(every))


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
        for text in [e.question, *e.steps, *(f.label for f in e.fields)]:
            assert text.count("$") % 2 == 0, (name, seed, text)
            for chunk in _MATH.findall(text):
                assert not any(bad in chunk for bad in _FORBIDDEN), chunk
                if "pmatrix" not in chunk:  # matrices are drawn by pdf.py
                    parser.parse(f"${chunk}$")


@pytest.mark.parametrize(("name", "gen"), GENS, ids=[n for n, _ in GENS])
def test_stored_instances_are_never_drawn(name, gen) -> None:
    for seed in range(200):
        d = gen(seed).data
        for key in ("A", "R", "M"):
            if key in d:
                assert not p4._published_matrix(d[key]), (name, seed)
        if "points" in d:
            assert not p4._published_points(d["points"]), (name, seed)


def test_the_guard_recognises_a_stored_digest(monkeypatch) -> None:
    # invented instances: nothing from the stored table appears here
    points = [(5, 2), (0, 1), (1, 3)]
    point_key = "P:" + ";".join(f"{a},{b}" for a, b in sorted(points))
    table = {p4._digest(point_key), p4._digest("M:7,-1/2;0,11")}
    monkeypatch.setattr(p4, "_PUBLISHED", frozenset(table))
    assert p4._published_points(points)
    assert p4._published_points(points[::-1])  # the order does not matter
    assert not p4._published_points(points[:2])
    assert p4._published_matrix([[7, Fraction(-1, 2)], [0, 11]])
    assert not p4._published_matrix([[7, 0], [0, 11]])


# --------------------------------------------------------------------------
# agreement with independent references (NumPy, SciPy, exact arithmetic)
# --------------------------------------------------------------------------


def test_lr_two_rhs_agrees_with_scipy() -> None:
    for seed in range(150):
        e = p4.lr_two_right_hand_sides(seed)
        A = _mat(e.data["A"])
        P, L, R = scipy.linalg.lu(A)
        if not np.allclose(P, np.eye(3)):
            # SciPy pivots; the factorisation without pivoting is still unique
            L, R = None, None
        if L is not None:
            assert float(_field(e, "l21").answer) == pytest.approx(L[1, 0])
            assert float(_field(e, "l32").answer) == pytest.approx(L[2, 1])
            assert _floats(_field(e, "r1").answer) == pytest.approx(R[0])
        # the factors reproduce A exactly
        Lf = np.eye(3)
        Lf[1, 0], Lf[2, 0], Lf[2, 1] = (
            float(_field(e, k).answer) for k in ("l21", "l31", "l32")
        )
        Rf = np.zeros((3, 3))
        Rf[0] = _floats(_field(e, "r1").answer)
        Rf[1, 1:] = _floats(_field(e, "r2").answer)
        Rf[2, 2] = float(_field(e, "r3").answer)
        assert np.allclose(Lf @ Rf, A)
        x = np.linalg.solve(A, _floats(e.data["b"]))
        assert _floats(_field(e, "x").answer) == pytest.approx(x)
        assert _floats(_field(e, "y").answer) == pytest.approx(Rf @ x)
        xc = np.linalg.solve(A, _floats(e.data["c"]))
        assert _floats(_field(e, "xc").answer) == pytest.approx(xc)


def test_back_substitution_agrees_with_scipy() -> None:
    for seed in range(150):
        e = p4.back_substitution_exercise(seed)
        x = scipy.linalg.solve_triangular(_mat(e.data["R"]), _floats(e.data["b"]))
        got = [float(_field(e, f"x{i}").answer) for i in (1, 2, 3)]
        assert got == pytest.approx(x)


def test_augmented_elimination_agrees_with_numpy() -> None:
    for seed in range(150):
        e = p4.augmented_elimination(seed)
        A = _mat(e.data["A"])
        x = np.linalg.solve(A, _floats(e.data["b"]))
        assert _floats(_field(e, "x").answer) == pytest.approx(x)
        # the product of the pivots is det A (no row swaps)
        assert np.prod(_floats(_field(e, "pivots").answer)) == pytest.approx(
            np.linalg.det(A)
        )
        # each pivot, by an exact elimination without row swaps
        assert _field(e, "pivots").answer == _pivots_no_swaps(e.data["A"]), seed
        assert np.count_nonzero(A) <= 11  # sparse, as promised


def _pivots_no_swaps(A) -> tuple[Fraction, ...]:
    """The diagonal of R of Gaussian elimination without row swaps, exactly."""
    M = [[Fraction(v) for v in row] for row in A]
    n = len(M)
    for k in range(n):
        assert M[k][k] != 0
        for i in range(k + 1, n):
            f = M[i][k] / M[k][k]
            M[i] = [u - f * v for u, v in zip(M[i], M[k], strict=True)]
    return tuple(M[k][k] for k in range(n))


def _rank(M) -> int:
    """Rank by elimination in exact arithmetic."""
    M = [[Fraction(v) for v in row] for row in M]
    rank = 0
    for col in range(len(M[0])):
        piv = next((r for r in range(rank, len(M)) if M[r][col] != 0), None)
        if piv is None:
            continue
        M[rank], M[piv] = M[piv], M[rank]
        for r in range(rank + 1, len(M)):
            f = M[r][col] / M[rank][col]
            M[r] = [u - f * v for u, v in zip(M[r], M[rank], strict=True)]
        rank += 1
    return rank


def test_parametric_system_ranks_at_the_critical_values() -> None:
    rows = set()
    for seed in range(200):
        e = p4.parametric_system(seed)
        fixed, slope = e.data["fixed"], e.data["slope"]
        assert sum(k != 0 for row in slope for k in row) == 2
        rows.add(tuple(any(row) for row in slope))

        def at(alpha, fixed=fixed, slope=slope):
            return [
                [c + k * alpha for c, k in zip(cs, ks, strict=True)]
                for cs, ks in zip(fixed, slope, strict=True)
            ]

        none, many = _field(e, "none").answer, _field(e, "many").answer
        assert none != many
        for alpha in range(-12, 13):  # Rouche-Capelli, exactly
            full = at(Fraction(alpha))
            ranks = _rank([row[:3] for row in full]), _rank(full)
            if alpha == none:
                assert ranks == (2, 3), (seed, alpha)
            elif alpha == many:
                assert ranks == (2, 2), (seed, alpha)
            else:
                assert ranks == (3, 3), (seed, alpha)
        # det is a quadratic in alpha, so these are its only roots
        M = at(Fraction(e.data["alpha"]))
        x = _field(e, "x").answer
        for row in M:
            assert sum(a * v for a, v in zip(row[:3], x, strict=True)) == row[3]
    assert len(rows) == 3  # the row without alpha takes every position


def test_parabola_from_conditions_against_numpy() -> None:
    for seed in range(200):
        e = p4.parabola_from_conditions(seed)
        (x1, x2, x3), (y1, y2, m) = e.data["x"], e.data["y"]
        c0, c1, c2 = _field(e, "c").answer
        assert c0 + c1 * x1 + c2 * x1**2 == y1
        assert c0 + c1 * x2 + c2 * x2**2 == y2
        assert c1 + 2 * c2 * x3 == m
        assert c2 != 0 and x1 != x2

        def V(t, x1=x1, x2=x2):
            return np.array([[1, x1, x1**2], [1, x2, x2**2], [0, 1, 2 * t]], float)

        det = float(_field(e, "det").answer)
        assert det != 0 and det == pytest.approx(np.linalg.det(V(x3)))
        gap = float(_field(e, "gap").answer)
        assert np.linalg.matrix_rank(V(gap)) == 2
        # det V is linear in x3: no second position
        assert np.linalg.det(V(gap + 1)) == pytest.approx(2 * (x2 - x1))


def _rd3(x: Fraction) -> Fraction:
    """Round to 3 significant decimal digits, half away from zero (no ties occur)."""
    if x == 0:
        return x
    e = 0
    a = abs(x)
    while a >= 1000:
        a /= 10
        e += 1
    while a < 100:
        a *= 10
        e -= 1
    m = int(a + Fraction(1, 2))
    return (1 if x > 0 else -1) * Fraction(m) * Fraction(10) ** e


def _gauss2_rounded(A, b, first: int):
    """An independent hand calculation of the 2 x 2 elimination.

    Row `first` (0 or 1) is the pivot row; every entry has at most 3 digits.
    """
    (p, a), (q, c) = A[first], A[1 - first]
    f, g = b[first], b[1 - first]
    ell = _rd3(q / p)
    r22 = _rd3(c - _rd3(ell * a))
    y2 = _rd3(g - _rd3(ell * f))
    x2 = _rd3(y2 / r22)
    return _rd3(_rd3(f - _rd3(a * x2)) / p), x2


def test_three_digit_elimination_agrees_with_a_hand_calculation() -> None:
    small_rows = set()
    for seed in range(200):
        e = p4.three_digit_elimination(seed)
        A, b = e.data["A"], e.data["b"]
        assert all(_rd3(v) == v for v in [*A[0], *A[1], *b])
        # (a) the larger |a_i1|, (b) the larger |a_i1| / max |a_ij|; no ties
        size = [abs(row[0]) for row in A]
        quotient = [abs(row[0]) / max(abs(v) for v in row) for row in A]
        col, scaled = size.index(max(size)), quotient.index(max(quotient))
        assert size[0] != size[1] and {col, scaled} == {0, 1}
        small_rows.add(scaled + 1)
        assert _field(e, "row").answer == scaled + 1
        x_col = [_field(e, k).answer for k in ("x1_col", "x2_col")]
        x_sca = [_field(e, k).answer for k in ("x1_sca", "x2_sca")]
        assert list(_gauss2_rounded(A, b, col)) == x_col
        assert list(_gauss2_rounded(A, b, scaled)) == x_sca
        exact = np.linalg.solve(_mat(A), _floats(b))
        assert _floats(x_sca) == pytest.approx(exact, rel=0.011)
        assert abs(float(x_col[0]) - exact[0]) > 0.19 * abs(exact[0])
        # the matrix is harmless once its rows have the same size
        scale = np.abs(_mat(A)).max(axis=1)
        assert np.linalg.cond(_mat(A) / scale[:, None], np.inf) < 25
    assert small_rows == {1, 2}


def test_matrix_norms_agree_with_numpy() -> None:
    for seed in range(200):
        e = p4.matrix_norms(seed)
        A = _mat(e.data["A"])
        inv = np.linalg.inv(A)
        assert float(_field(e, "n1").answer) == pytest.approx(np.linalg.norm(A, 1))
        assert float(_field(e, "ninf").answer) == pytest.approx(
            np.linalg.norm(A, np.inf)
        )
        assert float(_field(e, "inv_inf").answer) == pytest.approx(
            np.linalg.norm(inv, np.inf)
        )
        assert float(_field(e, "k_inf").answer) == pytest.approx(
            np.linalg.cond(A, np.inf)
        )
        assert float(_field(e, "k_1").answer) == pytest.approx(np.linalg.cond(A, 1))


def test_special_norms_agree_with_numpy() -> None:
    kinds = set()
    for seed in range(200):
        e = p4.special_norms(seed)
        M = _mat(e.data["M"])
        kinds.add(e.data["kind"])
        assert float(_field(e, "norm2").answer) == pytest.approx(np.linalg.norm(M, 2))
        assert float(_field(e, "det").answer) == pytest.approx(np.linalg.det(M))
        assert float(_field(e, "kappa2").answer) == pytest.approx(np.linalg.cond(M, 2))
        if e.data["kind"] != "diagonal":
            assert np.allclose(M.T @ M, np.eye(2))
    assert kinds == {"diagonal", "rotation", "reflection"}


def test_perturbation_bound_matches_the_closed_form() -> None:
    for seed in range(200):
        e = p4.perturbation_exercise(seed)
        # the numbers of the question, not the generator's data
        norm_A, norm_inv = (
            Fraction(v)
            for v in re.findall(
                r"\\Vert A(?:\^\{-1\})?\\Vert = ([0-9/]+)\$", e.question
            )
        )
        (k,) = re.findall(r"\\varepsilon = 10\^\{-(\d+)\}", e.question)
        eps, kappa = Fraction(1, 10 ** int(k)), norm_A * norm_inv
        assert (eps, kappa) == (e.data["eps"], e.data["kappa"]), seed
        assert _field(e, "kappa").answer == kappa
        assert _field(e, "ek").answer == eps * kappa
        ok = _field(e, "ok").answer
        assert (ok == "yes") == (eps * kappa < 1)
        if ok == "yes":
            assert _field(e, "bound").answer == 2 * eps * kappa / (1 - eps * kappa)
        else:
            assert all(f.name != "bound" for f in e.fields)


def test_hints_and_verdicts_fit_the_instance() -> None:
    for seed in range(200):
        e = p4.special_norms(seed)
        ((_, hint),) = _field(e, "det").mistakes
        assert e.data["kind"] in hint  # diagonal, rotation or reflection
    tiers, smallest = set(), Fraction(1)
    for seed in range(300):
        e = p4.perturbation_exercise(seed)
        if _field(e, "ok").answer == "no":
            continue
        bound, verdict = _field(e, "bound").answer, e.steps[-1]
        tier = 0 if bound < Fraction(1, 10) else 1 if bound < 1 else 2
        tiers.add(tier)
        key = (
            "the bound guarantees that $x$ keeps some correct digits",
            "the bound guarantees no more than about one correct digit",
            "the bound guarantees nothing",
        )
        assert key[tier] in verdict, (seed, bound)
        # an upper bound is not the error itself
        assert "worst case; the actual error may be much smaller" in verdict
        for claim in ("the solution keeps", "carries no information"):
            assert claim not in verdict, (seed, verdict)
        smallest = min(smallest, e.data["eps"] * e.data["kappa"])
    assert tiers == {0, 1, 2}
    assert smallest <= Fraction(1, 500)  # the regime eps kappa << 1 occurs


def test_ldlt_agrees_with_scipy() -> None:
    for seed in range(200):
        e = p4.ldlt_exercise(seed)
        A = _mat(e.data["A"])
        lu, d, perm = scipy.linalg.ldl(A, lower=True)
        d_ours = _floats(_field(e, "d").answer)
        L = np.eye(3)
        L[1, 0], L[2, 0], L[2, 1] = (
            float(_field(e, k).answer) for k in ("l21", "l31", "l32")
        )
        assert np.allclose(L @ np.diag(d_ours) @ L.T, A)
        # Sylvester: positive definite iff every leading minor is positive
        spd = all(np.linalg.det(A[:k, :k]) > 0 for k in (1, 2, 3))
        assert (_field(e, "spd").answer == "yes") == spd
        # the inertia agrees with SciPy's (pivoted) factorisation
        assert np.sum(d_ours > 0) == np.sum(np.linalg.eigvalsh(d) > 0)


def test_givens_residual_norms_agree_with_lstsq() -> None:
    for seed in range(200):
        e = p4.givens_residual_norms(seed)
        A, beta = e.data["A"], e.data["beta"]
        assert all(v.denominator == 1 for row in A for v in row)
        assert A[2][0] == A[3][0] == A[3][1] == 0
        assert all(A[k + 1][k] != 0 for k in range(3))  # no rotation is trivial
        c, s = _field(e, "c").answer, _field(e, "s").answer
        # exact rotations of [A | b] make A upper triangular
        M = [[*row, beta if i == 0 else Fraction(0)] for i, row in enumerate(A)]
        for k in range(3):
            assert c[k] ** 2 + s[k] ** 2 == 1
            u, v = M[k], M[k + 1]
            M[k] = [c[k] * a + s[k] * b for a, b in zip(u, v, strict=True)]
            M[k + 1] = [-s[k] * a + c[k] * b for a, b in zip(u, v, strict=True)]
            assert M[k + 1][k] == 0 and M[k][k] > 0
        assert tuple(M[k][k] for k in range(3)) == _field(e, "diagR").answer
        # R agrees with NumPy's QR up to signs, the residuals with lstsq
        Af, b = _mat(A), np.array([float(beta), 0.0, 0.0, 0.0])
        diag = np.abs(np.diag(np.linalg.qr(Af)[1]))
        assert diag == pytest.approx(_floats(_field(e, "diagR").answer))
        for k in range(1, 4):
            y = np.linalg.lstsq(Af[:, :k], b, rcond=None)[0]
            rho = np.linalg.norm(b - Af[:, :k] @ y)
            assert float(_field(e, "rho").answer[k - 1]) == pytest.approx(rho)


def test_thomas_agrees_with_scipy_banded() -> None:
    for seed in range(200):
        e = p4.thomas_exercise(seed)
        A = _mat(e.data["A"])
        ab = np.zeros((3, 4))
        ab[0, 1:] = np.diag(A, 1)
        ab[1] = np.diag(A)
        ab[2, :-1] = np.diag(A, -1)
        x = scipy.linalg.solve_banded((1, 1), ab, _floats(e.data["b"]))
        assert _floats(_field(e, "x").answer) == pytest.approx(x)
        # the modified diagonal is the diagonal of R, its product det A
        mod = _floats(_field(e, "mod").answer)
        assert np.prod(mod) == pytest.approx(np.linalg.det(A))
        assert mod[0] == A[0, 0]
        # entry by entry: d_i' = d_i - l_i u_(i-1) / d_(i-1)', exactly
        Af = e.data["A"]
        d = [Af[0][0]]
        for i in range(1, 4):
            d.append(Af[i][i] - Af[i][i - 1] * Af[i - 1][i] / d[-1])
        assert _field(e, "mod").answer == tuple(d), seed


def test_map_from_point_pairs_maps_the_colours() -> None:
    for seed in range(200):
        e = p4.map_from_point_pairs(seed)
        X, Y = _mat(e.data["X"]), _mat(e.data["Y"])
        assert np.min(X) >= 0 and np.min(Y) >= 0  # intensities
        assert np.linalg.matrix_rank(X) == 2
        H = np.array([_floats(_field(e, "h1").answer), _floats(_field(e, "h2").answer)])
        assert np.allclose(H @ X, Y)
        assert np.allclose(H, np.linalg.solve(X.T, Y.T).T)
        third, fixed = _floats(e.data["third"]), _floats(_field(e, "y3").answer)
        assert fixed == pytest.approx(Y @ np.linalg.solve(X, third), abs=1e-9)
        assert np.min(fixed) >= 0


def test_line_through_origin_agrees_with_lstsq() -> None:
    sizes = set()
    for seed in range(200):
        e = p4.line_through_origin(seed)
        points = e.data["points"]
        sizes.add(len(points))
        xs, ys = (np.array(v, dtype=float) for v in zip(*points, strict=True))
        assert len(set(xs)) == len(xs) and min(xs) > 0 and min(ys) > 0
        k, rss, *_ = np.linalg.lstsq(xs[:, None], ys, rcond=None)
        assert float(_field(e, "k").answer) == pytest.approx(k[0])
        assert _floats(_field(e, "r").answer) == pytest.approx(ys - k[0] * xs)
        assert float(_field(e, "rr").answer) == pytest.approx(rss[0]) and rss[0] > 1e-6
        # the residual is orthogonal to the only column, exactly
        r = _field(e, "r").answer
        assert sum(x * v for (x, _), v in zip(points, r, strict=True)) == 0
    assert sizes == {4, 5}


# --------------------------------------------------------------------------
# regressions from the audit of the chapter-4 exercises
# --------------------------------------------------------------------------


def test_ldlt_verdict_names_the_class_of_the_eigenvalue_signs() -> None:
    """Negative definite is not indefinite: the closing sentence follows the
    signs of the eigenvalues of A (computed by NumPy, not from d)."""
    seen = set()
    for seed in range(600):
        e = p4.ldlt_exercise(seed)
        lam = np.linalg.eigvalsh(_mat(e.data["A"]))
        verdict = e.steps[-1]
        if np.all(lam > 0):
            kind = "positive definite"
        elif np.all(lam < 0):
            kind = "negative definite"
        else:
            kind = "indefinite"
        seen.add(kind)
        assert f"$A$ is {kind}" in verdict, (seed, lam, verdict)
        for other in {"positive definite", "negative definite", "indefinite"} - {kind}:
            assert f"$A$ is {other}" not in verdict, (seed, verdict)
    assert seen == {"positive definite", "negative definite", "indefinite"}


def test_lr_cost_sentence_does_not_compare_18_with_18() -> None:
    for seed in range(50):
        last = p4.lr_two_right_hand_sides(seed).steps[-1]
        assert "2n^2 = 18" not in last
        # (2/3) n^3 / (2 n^2) = n / 3: equal at n = 3, 333 at n = 1000
        assert "The ratio is $n/3$" in last and "333 times cheaper" in last


def test_special_norms_det_sentence_fits_the_kind() -> None:
    for seed in range(200):
        e = p4.special_norms(seed)
        M = e.data["M"]
        det_step = e.steps[1]
        if e.data["kind"] == "diagonal":
            assert "orthogonal" not in det_step, (seed, det_step)
            assert "product of the diagonal entries" in det_step
            # distinct |d_ii| > 0: never orthogonal
            assert len({abs(M[i][i]) for i in range(len(M))}) == len(M)
        else:
            assert "orthogonal" in det_step


def test_three_digit_answers_are_shown_as_decimals() -> None:
    for seed in range(200):
        e = p4.three_digit_elimination(seed)
        answers = e.solution_markdown().split("**Answers**")[1]
        for name in ("x1_col", "x2_col", "x1_sca", "x2_sca"):
            f = _field(e, name)
            shown = f.display
            assert "/" not in shown, (seed, name, shown)
            assert Fraction(shown) == f.answer
            assert f"**{shown}**" in answers
            assert ex.check_field(f, shown)


def test_three_digit_exact_value_passes_only_where_it_rounds_to_the_answer() -> None:
    """Typed with six digits, the exact solution must not pass for a 3-digit
    result that is not its rounded value: then the student skipped the
    rounding of the intermediate results."""
    for seed in range(400):
        e = p4.three_digit_elimination(seed)
        exact = e.data["exact"]
        for name, i in (("x1_col", 0), ("x2_col", 1), ("x1_sca", 0), ("x2_sca", 1)):
            f = _field(e, name)
            if ex.check_field(f, f"{float(exact[i]):.6g}"):
                assert _rd3(exact[i]) == f.answer, (seed, name, exact[i])
