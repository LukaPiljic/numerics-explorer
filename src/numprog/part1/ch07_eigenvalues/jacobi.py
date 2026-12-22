"""Chapter 7c: the cyclic Jacobi method for symmetric eigenproblems.

The oldest eigenvalue algorithm still in use (Jacobi, 1846). Instead of
reducing to tridiagonal form first, it attacks the off-diagonal entries
directly: one plane rotation makes a chosen a_pq exactly zero, and a sweep
over all pairs (p, q) shrinks the off-diagonal mass off(A) = ||A - diag A||_F,
linearly at first and quadratically near the end. Later rotations refill
zeros made earlier, so the method needs several sweeps and is slower than
the shifted QR iteration (eigen.qr_iteration); in exchange it is simple,
and rotations on disjoint pairs commute (and so parallelise). The stopping
test off(A) <= tol ||A||_F is absolute, so the eigenvalues are accurate to
about eps ||A||_F, like those of the QR algorithm: an eigenvalue far below
||A|| can be wrong in its leading digits. (Jacobi variants with a relative
test, |a_pq| <= tol sqrt(|a_pp a_qq|), reach high relative accuracy for
positive definite matrices; this one does not.)

Contents:
    Jacobi method       JacobiResult, jacobi_eigenvalue (cyclic sweeps)

Conventions:
    - As in eigen: real symmetric input only (relative symmetry check),
      copied and never modified; eigenvalues ascending, eigenvectors as
      orthonormal columns with arbitrary sign.
    - Rotation angles use t = tan(phi), the root of t^2 + 2 theta t - 1 = 0
      of smaller modulus (|phi| <= pi / 4), computed without cancellation.
"""

from dataclasses import dataclass
from math import hypot

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch07_eigenvalues.eigen import (
    EPS,
    _check_symmetric,
    _scale_by_power_of_two,
)


@dataclass(frozen=True, eq=False)
class JacobiResult:
    """Result of jacobi_eigenvalue.

    Attributes:
        eigenvalues: ascending.
        eigenvectors: orthonormal columns, same order (A = V diag V^T).
        off: off(A_k) = ||A_k - diag(A_k)||_F before the first and after
            every sweep.
        converged: True if off <= tol ||A||_F within the sweeps.
    """

    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.float64]
    off: NDArray[np.float64]
    converged: bool

    @property
    def sweeps(self) -> int:
        return len(self.off) - 1


def _off(A: NDArray[np.float64]) -> float:
    # sum the off-diagonal squares directly: ||A||_F^2 - sum diag^2 cancels
    # and cannot resolve anything below about sqrt(eps) ||A||_F
    return float(np.sqrt(2.0 * np.sum(np.tril(A, -1) ** 2)))


def jacobi_eigenvalue(
    A: ArrayLike, sweeps: int = 30, tol: float | None = None
) -> JacobiResult:
    """All eigenpairs of a symmetric matrix by cyclic Jacobi rotations.

    One rotation J in the (p, q) plane, with t = tan(phi) the root of
    smaller modulus of t^2 + 2 theta t - 1 = 0, theta = (a_qq - a_pp) / (2 a_pq), makes
    a_pq of J^T A J exactly zero and lowers off(A)^2 by 2 a_pq^2. Later
    rotations refill it, but a sweep over all n (n - 1) / 2 pairs shrinks
    off(A) linearly at first and quadratically near the end,
    off_{k+1} <= c off_k^2 / gap (gap = smallest distance of distinct
    eigenvalues). The method is slower than the QR algorithm but simple
    and parallel (disjoint pairs commute). Its eigenvalues are accurate to
    about eps ||A||_F, like those of the QR algorithm (the stopping test is
    absolute), not to high relative accuracy for small eigenvalues.

    The iteration runs on A / 2^e with max|a_ij| / 2^e in [1/2, 1), an
    exact scaling, so ||A||_F cannot overflow or underflow; eigenvalues
    and off are scaled back.

    Args:
        A: real symmetric matrix (not modified).
        sweeps: maximal number of sweeps, >= 0.
        tol: stop when off(A) <= tol ||A||_F, default eps.

    Raises:
        ValueError: if A is not symmetric or sweeps < 0.

    Cost: n (n - 1) / 2 rotations of O(n) each, O(n^3) per sweep; about
    5-10 sweeps for double precision.
    """
    M, e = _scale_by_power_of_two(_check_symmetric(A))
    if sweeps < 0:
        raise ValueError(f"sweeps must be >= 0, got {sweeps}")
    n = M.shape[0]
    tol = EPS if tol is None else tol
    target = tol * float(np.linalg.norm(M))
    V = np.eye(n)
    off = [_off(M)]
    while off[-1] > target and len(off) <= sweeps:
        for p in range(n - 1):
            for q in range(p + 1, n):
                if M[p, q] == 0:
                    continue
                theta = (M[q, q] - M[p, p]) / (2 * M[p, q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + hypot(theta, 1.0))
                c = 1 / hypot(t, 1.0)
                s = t * c
                for X in (M, V.T):  # rows of M and of V^T, then columns of M
                    rp, rq = X[p].copy(), X[q].copy()
                    X[p], X[q] = c * rp - s * rq, s * rp + c * rq
                cp, cq = M[:, p].copy(), M[:, q].copy()
                M[:, p], M[:, q] = c * cp - s * cq, s * cp + c * cq
                M[p, q] = M[q, p] = 0.0
        off.append(_off(M))
    values = np.ldexp(np.diag(M), e)
    order = np.argsort(values)
    return JacobiResult(values[order], V[:, order], np.ldexp(off, e), off[-1] <= target)
