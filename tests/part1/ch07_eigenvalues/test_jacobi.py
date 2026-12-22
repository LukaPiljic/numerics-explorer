"""Tests for numprog.part1.ch07_eigenvalues.jacobi: agreement with eigh, quadratic
decay of off(A) per sweep, one rotation for 2 x 2."""

import numpy as np
import pytest

from numprog.part1.ch07_eigenvalues.jacobi import jacobi_eigenvalue


def _sym_with_spectrum(spectrum, seed: int = 0):
    n = len(spectrum)
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return Q @ np.diag(spectrum) @ Q.T, Q


def test_jacobi_eigenvalue_matches_eigh_and_is_untouched() -> None:
    A, _ = _sym_with_spectrum([-3.0, -1.0, 0.5, 2.0, 2.5, 7.0], seed=4)
    A_copy = A.copy()
    res = jacobi_eigenvalue(A)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigvalsh(A), atol=1e-13)
    V = res.eigenvectors
    np.testing.assert_allclose(V.T @ V, np.eye(6), atol=1e-13)
    np.testing.assert_allclose(A @ V, V * res.eigenvalues, atol=1e-12)
    np.testing.assert_array_equal(A, A_copy)


def test_jacobi_off_norm_decreases_quadratically() -> None:
    spectrum = np.arange(1.0, 9.0)  # gap 1
    A, _ = _sym_with_spectrum(spectrum, seed=5)
    res = jacobi_eigenvalue(A)
    off = res.off
    assert res.converged and res.sweeps <= 8
    assert np.all(np.diff(off) < 0)
    # asymptotically off_{k+1} <= off_k^2 / gap; the linear factor collapses
    live = off[:-1] > 1e-10 * np.linalg.norm(A)
    assert np.all(off[1:][live] <= off[:-1][live] ** 2 / 1.0)
    factors = off[1:][live] / off[:-1][live]
    assert factors[-1] < 0.01 * factors[0]


def test_jacobi_one_rotation_diagonalises_a_2x2_matrix() -> None:
    a, b, c = 2.0, 1.5, -1.0
    res = jacobi_eigenvalue([[a, b], [b, c]], sweeps=1)
    mean, rad = (a + c) / 2, np.hypot((a - c) / 2, b)
    np.testing.assert_allclose(res.eigenvalues, [mean - rad, mean + rad], rtol=1e-15)
    assert res.sweeps == 1 and res.off[-1] == 0.0
    # with no sweeps the matrix is returned as it is
    assert jacobi_eigenvalue([[a, b], [b, c]], sweeps=0).converged is False


def test_jacobi_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        jacobi_eigenvalue([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="sweeps"):
        jacobi_eigenvalue(np.eye(2), sweeps=-1)


# --- regressions from the Part 1 audit ---


def _true_off(M: np.ndarray) -> float:
    return float(np.linalg.norm(M - np.diag(np.diag(M))))


def test_diagonal_matrix_is_converged_before_the_first_sweep() -> None:
    for seed in range(20):
        d = np.random.default_rng(seed).uniform(-100, 100, 29)
        res = jacobi_eigenvalue(np.diag(d))
        assert res.converged and res.sweeps == 0 and res.off[0] == 0.0, seed
        np.testing.assert_array_equal(res.eigenvalues, np.sort(d))


def test_converged_jacobi_is_diagonal_to_working_precision() -> None:
    for seed in range(10):
        M = np.random.default_rng(seed).standard_normal((12, 12))
        A = M + M.T
        res = jacobi_eigenvalue(A)
        assert res.converged
        V = res.eigenvectors
        rel = _true_off(V.T @ A @ V) / np.linalg.norm(A)
        assert rel < 1e-13, (seed, rel)
        # the reported history ends at a value a rounding-level computation
        # of off(A_k) can actually resolve: never far above it
        assert res.off[-1] <= 1e-13 * np.linalg.norm(A)


# --- regressions from the public-release audit ---


@pytest.mark.parametrize("power", [530, -1000])
def test_jacobi_at_extreme_scales(power: int) -> None:
    # 2^530: ||A||_F overflowed and Jacobi stopped after 0 sweeps;
    # 2^-1000: off(A)^2 underflowed to 0, same result
    spectrum = np.array([3.0, -2.0, 1.5, 0.75, -0.5, 0.25])
    B, _ = _sym_with_spectrum(spectrum, seed=11)
    A = np.ldexp(B, power)
    res = jacobi_eigenvalue(A)
    assert res.converged and res.sweeps > 0
    np.testing.assert_allclose(
        res.eigenvalues, np.sort(np.ldexp(spectrum, power)), rtol=1e-12
    )
    # off is reported in the units of A
    assert res.off[0] == pytest.approx(np.ldexp(_true_off(B), power), rel=1e-12, abs=0)


def test_jacobi_accuracy_bound_is_eps_times_norm() -> None:
    # the documented bound: |error| <= about eps ||A||_F for every
    # eigenvalue (absolute, so a tiny eigenvalue may have no correct digit)
    for seed in range(5):
        spectrum = np.array([1.0, -0.5, 1e-3, 1e-9, -1e-14, 0.0])
        A, _ = _sym_with_spectrum(spectrum, seed=seed)
        res = jacobi_eigenvalue(A)
        assert res.converged
        err = np.max(np.abs(res.eigenvalues - np.sort(spectrum)))
        assert err <= 10 * np.finfo(float).eps * np.linalg.norm(A), (seed, err)
