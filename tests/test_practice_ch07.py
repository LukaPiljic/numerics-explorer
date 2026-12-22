"""Tests for the further chapter-7 practice generators (exercises/practice_ch07)."""

from fractions import Fraction

import numpy as np
import pytest

from numprog import exercises as ex
from numprog.exercises import practice_ch07 as p7
from numprog.part1.ch07_eigenvalues import decompositions as dc
from numprog.part1.ch07_eigenvalues import eigen as eg

GENS = list(p7.GENERATORS[7].items())
SEEDS = range(300)


def _field(e, name):
    return next(f for f in e.fields if f.name == name)


def _num(e, name) -> float:
    return float(_field(e, name).answer)


def _vec(e, name) -> np.ndarray:
    return np.array([float(v) for v in _field(e, name).answer])


def _arr(M) -> np.ndarray:
    return np.array([[float(v) for v in row] for row in M])


def test_registered_in_the_merged_registry() -> None:
    for name, gen in GENS:
        assert ex.GENERATORS[7][name] is gen
        assert ex.make(name, seed=4).seed == 4
    # make(name) searches every chapter: the names must be unique
    names = [n for chapter in ex.GENERATORS.values() for n in chapter]
    assert len(names) == len(set(names))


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
        options = next(
            f.options for s in SEEDS for f in gen(s).fields if f.name == field_name
        )
        assert answers == set(options), (name, field_name, answers)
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


@pytest.mark.parametrize(("name", "gen"), GENS, ids=[n for n, _ in GENS])
def test_typesets_without_problems_for_many_seeds(name, gen) -> None:
    # the printable worksheet: no raw TeX, nothing too wide, no missing glyph
    from numprog.exercises import pdf

    for seed in range(40):
        e = gen(seed)
        blanks = "\n".join(f"- {f.label}: ______________" for f in e.fields)
        text = (
            f"## Exercise 1: {e.title}\n\n{e.question}\n\n{blanks}\n\n"
            f"{e.solution_markdown()}\n"
        )
        result = pdf.typeset_markdown(text, render=False)
        assert result.problems == (), (name, seed, result.problems)
        for chunk in (e.question, *e.steps, *(f.label for f in e.fields)):
            assert chunk.count("$") % 2 == 0, (name, seed, chunk)
            assert not any(bad in chunk for bad in _FORBIDDEN), (name, chunk)


_FORBIDDEN = ("aligned", "cases", "array", "bmatrix", "\\left", "\\right", "\\text")


# --------------------------------------------------------------------------
# agreement with the library and NumPy
# --------------------------------------------------------------------------


def test_symmetric_eigenpairs_match_numpy() -> None:
    for seed in range(200):
        e = p7.symmetric_eigenpairs(seed)
        A = _arr(e.data["A"])
        w, V = np.linalg.eigh(A)
        assert [_num(e, "l1"), _num(e, "l2")] == pytest.approx(w, abs=1e-12)
        assert _num(e, "t") == pytest.approx(np.trace(A))
        assert _num(e, "d") == pytest.approx(np.linalg.det(A))
        assert _num(e, "y") == pytest.approx(V[1, 1] / V[0, 1], abs=1e-12)


def test_eigenvector_sensitivity_matches_numpy_and_weyl() -> None:
    for seed in range(200):
        e = p7.eigenvector_sensitivity(seed)
        A = _arr(e.data["A"])
        d, gap = e.data["d"], e.data["gap"]
        w, V = np.linalg.eigh(A)
        assert [_num(e, "l1"), _num(e, "l2")] == pytest.approx(w, abs=1e-12)
        D = np.sort([d, d + gap])
        assert np.abs(w - D) == pytest.approx([_num(e, "move")] * 2, abs=1e-12)
        assert _num(e, "move") <= _num(e, "bound") == np.linalg.norm(A - np.diag(D), 2)
        # the eigenvector of lambda_1 belongs to the diagonal entry d
        v = V[:, 0] if gap > 0 else V[:, 1]
        y = _num(e, "y") if gap > 0 else (w[1] - d) / e.data["eta"]
        assert y == pytest.approx(v[1] / v[0], abs=1e-12)
        # tan 2 phi = 2 eta / delta for the eigenvector near (1, 0)
        near = V[:, np.argmin(np.abs(w - d))]
        phi = np.arctan(near[1] / near[0])
        assert abs(np.tan(2 * phi)) == pytest.approx(abs(2 * e.data["eta"] / gap))


def test_rayleigh_bounds_bracket_the_spectrum() -> None:
    for seed in range(200):
        e = p7.rayleigh_bounds(seed)
        A = np.asarray(e.data["A"], dtype=float)
        w = np.linalg.eigvalsh(A)
        for name, x in (("rx", e.data["x"]), ("ry", e.data["y"])):
            x = np.array([float(v) for v in x])
            assert _num(e, name) == pytest.approx(x @ A @ x / (x @ x))
        assert w[-1] >= _num(e, "lmax") - 1e-12
        assert w[0] <= _num(e, "lmin") + 1e-12
        # the best bounds exactly: containment alone passes swapped answers
        M = [[Fraction(int(v)) for v in row] for row in e.data["A"]]

        def r(x, M=M):
            x = [Fraction(v) for v in x]
            Mx = [sum(M[i][k] * x[k] for k in range(3)) for i in range(3)]
            return sum(a * b for a, b in zip(x, Mx, strict=True)) / sum(
                a * a for a in x
            )

        rx, ry = r(e.data["x"]), r(e.data["y"])
        assert _field(e, "lmax").answer == max(rx, ry), seed
        assert _field(e, "lmin").answer == min(rx, ry), seed
        assert "eigenvector of $\\lambda_{\\max}$" in e.steps[2]


def test_shifted_power_iteration_matches_the_library() -> None:
    limits = set()
    for seed in range(300):
        e = p7.shifted_power_iteration(seed)
        A = _arr(e.data["A"])
        x0 = np.array([float(v) for v in e.data["x0"]])
        mu = float(e.data["mu"])
        two = eg.power_iteration(A, x0=x0, shift=mu, tol=0.0, maxiter=2)
        np.testing.assert_allclose(
            two.values, [_num(e, "rho1"), _num(e, "rho2")], atol=1e-12
        )
        np.testing.assert_allclose(_vec(e, "w1"), (A - mu * np.eye(2)) @ x0)
        limit = _field(e, "limit").answer
        limits.add(limit)
        res = eg.power_iteration(A, x0=x0, shift=mu, maxiter=3000)
        w = np.linalg.eigvalsh(A)
        if limit == "none":
            assert not res.converged and _num(e, "q") == 1
            # at the midpoint every estimate is r(x0): constant, no eigenvalue
            r0 = x0 @ A @ x0 / (x0 @ x0)
            assert _num(e, "rho1") == pytest.approx(r0)
            assert _num(e, "rho2") == pytest.approx(r0)
            assert np.min(np.abs(w - r0)) > 1e-9
            text = " ".join(e.steps)
            assert "period 2" not in text and "every estimate equals" in text
        else:
            assert res.converged
            assert res.value == pytest.approx(w[-1] if limit == "largest" else w[0])
            d = np.sort(np.abs(w - mu))
            assert _num(e, "q") == pytest.approx(d[0] / d[1])
    assert limits == {"largest", "smallest", "none"}


def test_inverse_iteration_step_matches_the_library() -> None:
    variants = set()
    for seed in range(300):
        e = p7.inverse_iteration_step(seed)
        A = _arr(e.data["A"])
        x0 = np.array([float(v) for v in e.data["x0"]])
        mu = float(e.data["mu"])
        variants.add(e.data["variant"])
        w = np.linalg.solve(A - mu * np.eye(2), x0)
        np.testing.assert_allclose(_vec(e, "w"), w, atol=1e-12)
        if e.data["variant"] == "inverse":
            res = eg.inverse_iteration(A, mu, x0=x0, tol=0.0, maxiter=1)
            ev = np.linalg.eigvalsh(A)
            d = np.sort(np.abs(ev - mu))
            assert _num(e, "q") == pytest.approx(d[0] / d[1])
        else:
            res = eg.rayleigh_quotient_iteration(A, x0=x0, tol=0.0, maxiter=1)
            assert _num(e, "mu") == pytest.approx(x0 @ A @ x0 / (x0 @ x0))
            # never the midpoint, where r(w) = mu and RQI stays put; r(w)
            # is then closer to the nearest eigenvalue than mu was
            ev = np.linalg.eigvalsh(A)
            assert abs(ev[0] - mu) != pytest.approx(abs(ev[1] - mu))
            gap = np.min(np.abs(ev - _num(e, "rho")))
            assert gap < np.min(np.abs(ev - mu)), seed
        assert res.values[0] == pytest.approx(_num(e, "rho"), abs=1e-10)
    assert variants == {"inverse", "rqi"}


def test_gershgorin_condition_matches_numpy() -> None:
    sizes = set()
    for seed in range(300):
        e = p7.gershgorin_condition(seed)
        A, D = np.asarray(e.data["A"], dtype=float), np.diag(_arr([e.data["d"]])[0])
        sizes.add(len(A))
        np.testing.assert_array_equal(A, A.T)
        B = D @ A @ np.linalg.inv(D)
        assert not np.allclose(B, B.T)  # the scaling does something
        w = np.linalg.eigvalsh(A)
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(B).real), w, atol=1e-8)

        def interval(M):
            radii = np.abs(M).sum(axis=1) - np.abs(np.diag(M))
            return radii, (np.min(np.diag(M) - radii), np.max(np.diag(M) + radii))

        _, plain = interval(A)
        radii, scaled = interval(B)
        np.testing.assert_allclose(_vec(e, "plain"), plain, atol=1e-12)
        np.testing.assert_allclose(_vec(e, "radii"), radii, atol=1e-12)
        np.testing.assert_allclose(_vec(e, "scaled"), scaled, atol=1e-12)
        assert max(plain[0], scaled[0]) <= w[0] + 1e-12
        assert w[-1] <= min(plain[1], scaled[1]) + 1e-12
        # the plain discs alone never decide it
        assert plain[0] <= 0
        # the kappa box is always there, so the field list gives nothing away
        names = ["plain", "radii", "scaled", "spd", "kappa"]
        assert [f.name for f in e.fields] == names
        spd = _field(e, "spd")
        assert "prove" in spd.label  # 'no' for many positive definite A
        wrong = "no" if spd.answer == "yes" else "yes"
        assert spd.diagnose(wrong) == dict(spd.mistakes)[wrong]
        if spd.answer == "yes":
            assert scaled[0] > 0 and w[0] > 0
            bound = min(plain[1], scaled[1]) / max(plain[0], scaled[0])
            assert _num(e, "kappa") == pytest.approx(bound)
            assert np.linalg.cond(A) <= bound + 1e-9
        else:
            assert scaled[0] <= 1e-12
            assert _num(e, "kappa") == 0
    assert sizes == {3, 4}


def test_gershgorin_condition_never_draws_an_excluded_matrix() -> None:
    assert len(p7._PUBLISHED) == 1
    for seed in range(400):
        assert not p7._published_matrix(p7.gershgorin_condition(seed).data["A"])


def test_matrix_guard_sees_renumbered_rows(monkeypatch) -> None:
    A = np.array([[6, 1, 0], [1, 4, -2], [0, -2, 5]])
    key = p7._digest("gersh", A.ravel().tolist())
    monkeypatch.setattr(p7, "_PUBLISHED", frozenset({key}))
    assert p7._published_matrix(A)
    order = [2, 0, 1]
    assert p7._published_matrix(A[np.ix_(order, order)])
    assert not p7._published_matrix(A + np.eye(3, dtype=int))


def test_gershgorin_condition_draws_again_on_an_excluded_matrix(monkeypatch) -> None:
    first = p7.gershgorin_condition(5).data["A"]
    calls = []

    def excluded_once(A) -> bool:
        calls.append(np.array(A))
        return len(calls) == 1

    monkeypatch.setattr(p7, "_published_matrix", excluded_once)
    again = p7.gershgorin_condition(5).data["A"]
    assert len(calls) >= 2
    np.testing.assert_array_equal(calls[0], first)
    assert not np.array_equal(again, first)


def test_givens_qr_solve_matches_the_library() -> None:
    for seed in range(200):
        e = p7.givens_solve_2x2(seed)
        A = _arr(e.data["A"])
        b = np.array([float(v) for v in e.data["b"]])
        Q, R = eg.givens_qr(A)
        np.testing.assert_allclose(_vec(e, "R1"), R[0], atol=1e-12)
        assert _num(e, "r22") == pytest.approx(R[1, 1], abs=1e-12)
        np.testing.assert_allclose(_vec(e, "qtb"), Q.T @ b, atol=1e-12)
        np.testing.assert_allclose(_vec(e, "x"), dc.givens_solve(A, b), atol=1e-12)
        np.testing.assert_allclose(_vec(e, "x"), np.linalg.solve(A, b), atol=1e-12)
        assert [_num(e, "c"), _num(e, "s")] == pytest.approx(
            [Q[0, 0], Q[1, 0]], abs=1e-12
        )


def test_qr_step_matches_the_library() -> None:
    for seed in range(200):
        e = p7.qr_step(seed)
        A = _arr(e.data["A"])
        Q, R = eg.givens_qr(A)
        A1 = R @ Q
        assert _num(e, "r12") == pytest.approx(R[0, 1], abs=1e-12)
        assert _num(e, "r22") == pytest.approx(R[1, 1], abs=1e-12)
        got = [_num(e, k) for k in ("a11", "a12", "a22")]
        assert got == pytest.approx([A1[0, 0], A1[0, 1], A1[1, 1]], abs=1e-12)
        assert np.linalg.eigvalsh(A1) == pytest.approx(np.linalg.eigvalsh(A))
        # the off-diagonal entry decays: eigenvalues of different modulus
        # (trace 0 gave +-r, and the steps only flipped its sign)
        ev = np.sort(np.abs(np.linalg.eigvalsh(A)))
        assert abs(ev[0] - ev[1]) > 1e-9, seed
        Ak, off = A, []
        for _ in range(30):
            Qk, Rk = eg.givens_qr(Ak)
            Ak = Rk @ Qk
            off.append(abs(Ak[0, 1]))
        # per step the entry shrinks by |lambda_2/lambda_1| (asymptotically;
        # compared while it is well above the rounding errors)
        k = max(i for i in range(1, 30) if off[i] > 1e-7 * np.abs(A).max() or i == 1)
        assert off[k] / off[k - 1] == pytest.approx(ev[0] / ev[1], rel=0.05), seed
        assert "|\\lambda_2| < |\\lambda_1|" in e.steps[-1]


def test_householder_step_matches_the_library() -> None:
    for seed in range(200):
        e = p7.householder_step(seed)
        A = _arr(e.data["A"])
        T = dc.householder_steps(A)[-1]
        x = A[1:, 0]
        u = _vec(e, "u")
        np.testing.assert_allclose(
            u / np.linalg.norm(u), dc.householder_reflector(x), atol=1e-12
        )
        # u exactly as the question defines it, not just its direction
        sign = 1 if x[0] >= 0 else -1
        assert _vec(e, "u") == pytest.approx(
            [x[0] + sign * np.linalg.norm(x), x[1]], abs=1e-12
        )
        got = [_num(e, k) for k in ("t21", "t22", "t23", "t33")]
        assert got == pytest.approx([T[1, 0], T[1, 1], T[1, 2], T[2, 2]], abs=1e-12)
        assert abs(T[2, 0]) < 1e-12


def test_truncated_svd_matches_the_library() -> None:
    rng = np.random.default_rng(0)
    for seed in range(60):
        e = p7.truncated_svd(seed)
        m, n, s, k = (e.data[key] for key in ("m", "n", "s", "k"))
        r = len(s)
        U, _ = np.linalg.qr(rng.standard_normal((m, r)))
        V, _ = np.linalg.qr(rng.standard_normal((n, r)))
        A = U @ np.diag(np.array(s, dtype=float)) @ V.T
        Ak = dc.low_rank_approximation(A, k)
        assert np.linalg.norm(A - Ak, 2) == pytest.approx(_num(e, "err2"), rel=1e-8)
        assert np.linalg.norm(A - Ak, "fro") ** 2 == pytest.approx(
            _num(e, "errf"), rel=1e-8
        )
        assert _num(e, "storage") == k * (m + n + 1)
        j = int(_num(e, "kmin"))
        sv = sorted((float(v) for v in s), reverse=True)
        tau = float(e.data["tau"])
        assert 1 <= j <= r  # rank 0 has error ||A|| > tau ||A||, rank r has 0

        def error(rank: int, sv=sv) -> float:
            # Eckart-Young: the best rank-k error is s_{k+1} (checked above)
            return sv[rank] if rank < len(sv) else 0.0

        assert error(j) <= tau * sv[0] * (1 + 1e-9)
        if j >= 2:
            assert error(j - 1) > tau * sv[0]
        # each wrong rank gets its own hint, in math mode
        f = _field(e, "kmin")
        hints = dict(f.mistakes)
        assert hints[j + 1] == "The error of $A_j$ is $\\sigma_{j+1}$, not $\\sigma_j$."
        assert hints[j - 1].startswith(f"For $j = {j - 1}$ the error is")
