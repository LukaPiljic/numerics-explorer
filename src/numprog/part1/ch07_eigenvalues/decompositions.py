"""Chapter 7d: the decompositions of the chapter as tools of their own.

The eigenvalue solvers of `eigen` are built from three orthogonal
transformations: Givens rotations (QR iteration), Householder reflections
(reduction to tridiagonal form) and, on top of the eigensolver, the
singular value decomposition. Each is useful on its own. The rotations that
make A upper triangular also solve A x = b (R x = Q^T b, with Q never
formed and no pivoting, because every rotation is orthogonal). The
Householder reduction can be replayed step by step to see why it stops at
a tridiagonal matrix: H = diag(1, H') must leave the first row alone, or
the multiplication from the right would refill the zeros. Truncating the
SVD after k terms gives the best rank-k approximation (Eckart-Young), and
the Gershgorin discs bound the condition number of a symmetric matrix
without computing a single eigenvalue.

Contents:
    reflections   householder_reflector, householder_steps
    QR solve      givens_solve
    SVD           low_rank_approximation
    bounds        gershgorin_condition_bound

Conventions:
    - Inputs are copied and never modified; errors are ValueError naming
      the argument.
    - householder_reflector uses the sign that avoids cancellation,
      v ~ x + sign(x_1) ||x|| e_1, so H x = -sign(x_1) ||x|| e_1. The other
      choice, u = x - ||x|| e_1 with H x = +||x|| e_1, is just as valid in
      exact arithmetic but loses digits when x is close to a multiple of
      e_1 (chapter 2, 4.5b). Both give the same tridiagonal matrix up to the
      signs of its off-diagonal entries.
    - Givens rotations follow eigen: [[c, s], [-s, c]] @ [a, b] = [r, 0].
"""

import numbers

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import (
    back_substitution,
    check_square_system,
)
from numprog.part1.ch07_eigenvalues.eigen import (
    EPS,
    _check_symmetric,
    _reject_complex,
    _triangularize,
    gershgorin_discs,
    svd_via_eig,
)

# --------------------------------------------------------------------------
# Householder reflections
# --------------------------------------------------------------------------


def householder_reflector(x: ArrayLike) -> NDArray[np.float64]:
    """Unit vector v with (I - 2 v v^T) x = -sign(x_1) ||x||_2 e_1.

    The reflection H = I - 2 v v^T mirrors x onto the first axis. Of the two
    mirrors (onto +||x|| e_1 and -||x|| e_1) it takes the one farther from x,
    v ~ x + sign(x_1) ||x|| e_1, so no digits cancel in the first entry
    (sign(0) counts as +1).

    Raises:
        ValueError: if x is complex, not a non-empty 1-D array of finite
            numbers, or x = 0 (nothing to reflect).

    Cost: O(n).
    """
    _reject_complex(x, "x")
    x = np.array(x, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"x must be a non-empty finite 1-D array, got {x.shape}")
    scale = float(np.max(np.abs(x)))
    if scale == 0:
        raise ValueError("x must not be the zero vector")
    v = x / scale  # the norm cannot overflow or underflow
    norm = float(np.linalg.norm(v))
    v[0] += norm if v[0] >= 0 else -norm
    return v / np.linalg.norm(v)


def householder_steps(A: ArrayLike) -> list[NDArray[np.float64]]:
    """The Householder reduction to tridiagonal form, one matrix per step.

    Step k (k = 1, ..., n - 2) takes x = the part of column k below the
    diagonal (from the sub-diagonal entry down), builds H' from
    householder_reflector(x) and applies H = diag(I_k, H') from both sides,
    A_k = H A_{k-1} H. H leaves the first k rows and columns alone, so the
    zeros made earlier stay zero and the result is tridiagonal, not
    diagonal (a reflection that also touched row k would refill them).
    Each A_k is similar to A. A column that is already zero below the
    sub-diagonal is skipped (H = I).

    Meant for watching the reduction: H is formed explicitly.
    eigen.householder_tridiagonal does the same with rank-1 updates.

    Returns:
        [A_0 = A, A_1, ..., A_{n-2}], symmetric copies; A_{n-2} is
        tridiagonal up to rounding.

    Raises:
        ValueError: if A is not symmetric.

    Cost: O(n^4) with explicit H (O(n^3) per step), for teaching sizes only.
    """
    M = _check_symmetric(A)
    n = M.shape[0]
    steps = [M.copy()]
    for k in range(n - 2):
        x = M[k + 1 :, k]
        if np.any(x[1:]):
            v = householder_reflector(x)
            H = np.eye(n)
            H[k + 1 :, k + 1 :] -= 2.0 * np.outer(v, v)
            M = H @ M @ H
            M = (M + M.T) / 2  # exactly symmetric again
        steps.append(M.copy())
    return steps


# --------------------------------------------------------------------------
# QR as a direct solver
# --------------------------------------------------------------------------


def givens_solve(A: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Solve A x = b with Givens rotations: G A = R, then R x = G b.

    The rotations G = G_m ... G_1 that make A upper triangular (as in
    eigen.givens_qr) are applied to b as they are made, so b ends up as
    Q^T b and Q is never formed. Back substitution (chapter 4) finishes.
    No pivoting is needed: every rotation is orthogonal, so the entries of
    R stay bounded by the column norms of A and cond_2(R) = cond_2(A).

    Args:
        A: square matrix (not modified).
        b: right-hand side, shape (n,) or (n, k).

    Raises:
        ValueError: if A is not square, b does not match, or A is singular
            to working precision (|r_ii| <= n eps max|r_jj|).

    Cost: about 2 n^3 flops for a dense A (n (n - 1) / 2 rotations, each
    touching two rows), three times LU's (2/3) n^3; O(n^2) when A is
    tridiagonal or Hessenberg; plus O(n^2) per right-hand side.
    """
    R, y = check_square_system(A, b)
    if y is None:
        raise ValueError("b is required")
    for i, c, s in _triangularize(R):
        upper, lower = y[i - 1].copy(), y[i].copy()
        y[i - 1] = c * upper + s * lower
        y[i] = -s * upper + c * lower
    diag = np.abs(np.diag(R))
    if diag.min() <= R.shape[0] * EPS * diag.max():
        raise ValueError("A is singular to working precision (R has a zero pivot)")
    return back_substitution(R, y)


# --------------------------------------------------------------------------
# truncated SVD
# --------------------------------------------------------------------------


def low_rank_approximation(A: ArrayLike, k: int) -> NDArray[np.float64]:
    """Best rank-k approximation A_k = sum_{i <= k} s_i u_i v_i^T.

    Keeps the k largest singular triplets of A (from eigen.svd_via_eig). By
    the Eckart-Young theorem no matrix of rank k is closer to A, in the
    2-norm (error s_{k+1}) and in the Frobenius norm (error
    sqrt(s_{k+1}^2 + ... + s_r^2)). Storing u_1..u_k, v_1..v_k and the s_i
    takes k (m + n + 1) numbers instead of m n.

    Because svd_via_eig squares A, singular values below about
    sqrt(eps) s_1 are inaccurate; for the leading ones, which are what a
    low-rank approximation keeps, that does not matter.

    Raises:
        ValueError: unless A is a real, finite, non-empty 2-D array and
            1 <= k <= min(m, n).

    Cost: that of svd_via_eig, O(m n min(m, n)), plus O(m n k).
    """
    _reject_complex(A, "A")
    A = np.array(A, dtype=np.float64)
    if A.ndim != 2 or A.size == 0:
        raise ValueError(f"A must be a non-empty 2-D array, got shape {A.shape}")
    is_int = (
        isinstance(k, numbers.Real)
        and not isinstance(k, bool)
        and np.isfinite(k)
        and float(k).is_integer()
    )
    if not is_int or not 1 <= int(k) <= min(A.shape):
        raise ValueError(f"k must be an integer in [1, {min(A.shape)}], got {k!r}")
    k = int(k)
    svd = svd_via_eig(A)
    return (svd.U[:, :k] * svd.s[:k]) @ svd.Vt[:k]


# --------------------------------------------------------------------------
# a condition bound from the discs
# --------------------------------------------------------------------------


def gershgorin_condition_bound(A: ArrayLike) -> float:
    """Upper bound for cond_2(A) = |lambda|_max / |lambda|_min, A symmetric.

    Every eigenvalue lies in a disc |lambda - a_ii| <= r_i, so
    |lambda| <= max_i (|a_ii| + r_i) and, if every disc keeps away from 0,
    |lambda| >= min_i (|a_ii| - r_i) > 0. The quotient bounds the condition
    number, which for a symmetric matrix is the ratio of the extreme
    eigenvalue moduli. Use the outer ends of the discs, not the centres.

    Raises:
        ValueError: if A is not symmetric, or a disc contains 0 (then the
            discs give no lower bound for |lambda| and no bound at all).

    Cost: O(n^2).
    """
    A = _check_symmetric(A)
    centres, radii = gershgorin_discs(A)
    centres = np.abs(centres.real)
    lower = float(np.min(centres - radii))
    if lower <= 0:
        raise ValueError("a Gershgorin disc of A contains 0: no condition bound")
    return float(np.max(centres + radii)) / lower
