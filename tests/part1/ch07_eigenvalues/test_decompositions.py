"""Tests for numprog.part1.ch07_eigenvalues.decompositions."""

import numpy as np
import pytest
import scipy.linalg as sla

from numprog.part1.ch07_eigenvalues.decompositions import (
    gershgorin_condition_bound,
    givens_solve,
    householder_reflector,
    householder_steps,
    low_rank_approximation,
)
from numprog.part1.ch07_eigenvalues.eigen import householder_tridiagonal


def _random_symmetric(n: int, seed: int) -> np.ndarray:
    M = np.random.default_rng(seed).standard_normal((n, n))
    return M + M.T


# --------------------------------------------------------------------------
# Householder reflections
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_reflector_maps_onto_the_first_axis_with_the_stable_sign(seed) -> None:
    x = np.random.default_rng(seed).standard_normal(5)
    v = householder_reflector(x)
    Hx = x - 2 * v * (v @ x)
    target = -np.sign(x[0]) * np.linalg.norm(x)
    np.testing.assert_allclose(Hx, [target, 0, 0, 0, 0], atol=1e-14)
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_reflector_has_no_cancellation_near_the_axis() -> None:
    # x close to +||x|| e_1: the other mirror, x - ||x|| e_1, cancels
    x = np.array([1.0, 1e-9, -2e-9])
    v = householder_reflector(x)
    H = np.eye(3) - 2 * np.outer(v, v)
    np.testing.assert_allclose(H @ H, np.eye(3), atol=1e-15)
    assert abs((H @ x)[1]) < 1e-24 and abs((H @ x)[2]) < 1e-24
    with pytest.raises(ValueError, match="zero"):
        householder_reflector([0.0, 0.0])
    with pytest.raises(ValueError, match="x must"):
        householder_reflector(np.ones((2, 2)))


@pytest.mark.parametrize("n", [3, 5, 8])
def test_householder_steps_end_in_the_tridiagonal_form(n) -> None:
    A = _random_symmetric(n, seed=n)
    steps = householder_steps(A)
    assert len(steps) == n - 1
    T, _ = householder_tridiagonal(A)
    np.testing.assert_allclose(steps[-1], T, atol=1e-12)
    # the same matrix as SciPy's reduction up to the signs of the off-diagonal
    H = sla.hessenberg(A)
    np.testing.assert_allclose(np.diag(steps[-1]), np.diag(H), atol=1e-12)
    np.testing.assert_allclose(
        np.abs(np.diag(steps[-1], -1)), np.abs(np.diag(H, -1)), atol=1e-12
    )


def test_each_step_zeros_one_column_and_keeps_the_eigenvalues() -> None:
    A = _random_symmetric(6, seed=1)
    expected = np.linalg.eigvalsh(A)
    for k, M in enumerate(householder_steps(A)):
        np.testing.assert_allclose(np.linalg.eigvalsh(M), expected, atol=1e-12)
        np.testing.assert_array_equal(M, M.T)
        # columns 1..k are zero below the sub-diagonal, the rest not yet
        for j in range(k):
            assert np.max(np.abs(M[j + 2 :, j]), initial=0.0) < 1e-13
        if k < 4:
            assert np.max(np.abs(M[k + 2 :, k])) > 1e-3
    np.testing.assert_array_equal(A, _random_symmetric(6, seed=1))


# --------------------------------------------------------------------------
# QR as a direct solver
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 5, 12])
def test_givens_solve_matches_numpy(n) -> None:
    rng = np.random.default_rng(n)
    A = rng.standard_normal((n, n))
    b = rng.standard_normal(n)
    A0, b0 = A.copy(), b.copy()
    np.testing.assert_allclose(givens_solve(A, b), np.linalg.solve(A, b), atol=1e-11)
    np.testing.assert_array_equal(A, A0)
    np.testing.assert_array_equal(b, b0)
    B = rng.standard_normal((n, 3))
    np.testing.assert_allclose(givens_solve(A, B), np.linalg.solve(A, B), atol=1e-11)


def test_givens_solve_needs_no_pivoting() -> None:
    # a zero in the (1, 1) position stops LU without pivoting, not rotations
    A = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    b = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(givens_solve(A, b), sla.solve(A, b), atol=1e-14)


def test_givens_solve_on_an_ill_conditioned_matrix() -> None:
    # backward stable: the residual stays at eps level even for cond ~ 1e10
    n = 8
    A = sla.hilbert(n)
    x = np.ones(n)
    b = A @ x
    y = givens_solve(A, b)
    assert np.linalg.norm(A @ y - b) / np.linalg.norm(b) < 1e-14


def test_givens_solve_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="singular"):
        givens_solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="square"):
        givens_solve(np.ones((2, 3)), [1.0, 2.0])
    with pytest.raises(ValueError, match="right-hand side"):
        givens_solve(np.eye(2), [1.0, 2.0, 3.0])


# --------------------------------------------------------------------------
# truncated SVD
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("shape", "k"), [((30, 20), 1), ((30, 20), 5), ((15, 25), 7)])
def test_low_rank_approximation_errors_are_the_dropped_singular_values(
    shape, k
) -> None:
    rng = np.random.default_rng(k)
    m, n = shape
    U, _ = np.linalg.qr(rng.standard_normal((m, min(shape))))
    V, _ = np.linalg.qr(rng.standard_normal((n, min(shape))))
    s = 2.0 ** -np.arange(min(shape))  # well separated, all above sqrt(eps)
    s = s[s > 1e-6] if s.size else s
    r = s.size
    A = U[:, :r] @ np.diag(s) @ V[:, :r].T
    Ak = low_rank_approximation(A, k)
    assert np.linalg.matrix_rank(Ak, tol=1e-10) == k
    assert np.linalg.norm(A - Ak, 2) == pytest.approx(s[k], rel=1e-8)
    assert np.linalg.norm(A - Ak, "fro") == pytest.approx(
        np.sqrt(np.sum(s[k:] ** 2)), rel=1e-8
    )
    # Eckart-Young against the library SVD truncated the same way
    u, sv, vt = np.linalg.svd(A, full_matrices=False)
    np.testing.assert_allclose(Ak, (u[:, :k] * sv[:k]) @ vt[:k], atol=1e-10)


def test_low_rank_full_rank_is_the_matrix() -> None:
    A = np.random.default_rng(3).standard_normal((6, 4))
    np.testing.assert_allclose(low_rank_approximation(A, 4), A, atol=1e-12)
    for k in (0, 5, 1.5, float("inf"), float("nan"), True, "2"):
        with pytest.raises(ValueError, match="k must"):
            low_rank_approximation(A, k)
    with pytest.raises(ValueError, match="A must"):
        low_rank_approximation(np.ones(3), 1)


# --------------------------------------------------------------------------
# Gershgorin condition bound
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_condition_bound_holds_for_diagonally_dominant_matrices(seed) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 8))
    B = rng.uniform(-1, 1, (n, n))
    E = (B + B.T) / 2
    np.fill_diagonal(E, 0)
    signs = rng.choice([-1.0, 1.0], n)  # indefinite matrices are allowed
    D = signs * (np.sum(np.abs(E), axis=1) + rng.uniform(0.1, 3.0, n))
    A = E + np.diag(D)
    bound = gershgorin_condition_bound(A)
    assert np.linalg.cond(A, 2) <= bound * (1 + 1e-12)


def test_condition_bound_closed_form_and_failure() -> None:
    A = np.array([[7.0, 1.0, -2.0], [1.0, 5.0, 1.0], [-2.0, 1.0, 10.0]])
    # discs [4, 10], [3, 7], [7, 13]: kappa <= 13 / 3
    assert gershgorin_condition_bound(A) == pytest.approx(13 / 3)
    assert gershgorin_condition_bound(np.diag([2.0, -8.0])) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="contains 0"):
        gershgorin_condition_bound([[1.0, 2.0], [2.0, 5.0]])
    with pytest.raises(ValueError, match="symmetric"):
        gershgorin_condition_bound([[1.0, 0.5], [0.0, 1.0]])


# --- regressions from the public-release audit ---


@pytest.mark.parametrize("as_array", [False, True])
def test_complex_input_is_rejected_by_name(as_array: bool) -> None:
    # low_rank_approximation(diag(1j, 2), 1) used to be diag(0, 2)
    A = [[1j, 0.0], [0.0, 2.0]]
    with pytest.raises(ValueError, match="^A must be real"):
        low_rank_approximation(np.array(A) if as_array else A, 1)
    x = [1.0, 1j]
    with pytest.raises(ValueError, match="^x must be real"):
        householder_reflector(np.array(x) if as_array else x)
