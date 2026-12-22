"""Chapter 4: norms, the condition number and perturbation bounds.

How sensitive is the solution of A x = b to small changes of A and b? A
norm measures the size of a vector, the induced matrix norm the largest
factor by which A stretches a vector. The condition number
kappa(A) = ||A|| ||A^-1|| is the ratio of the largest to the smallest
stretch of the unit sphere, and the perturbation theorem turns it into a
bound: relative perturbations of size eps in A and b change x by at most
2 eps kappa / (1 - eps kappa), relatively. Only when eps * kappa << 1 does
a computed solution carry information.

Contents:
    norms          vector_norm, induced_norm
    condition      condition_number, unit_sphere_image (SphereImage)
    perturbations  perturbation_bound, perturbed_solve_errors
    scaling        row_equilibration (the simplest preconditioner M A x = M b)

Conventions:
    - p is 1, 2 or np.inf (the maximum norm); the string "inf" is accepted.
    - The matrix norm is always the one induced by the vector norm of the
      same p: ||A||_p = max_{x != 0} ||A x||_p / ||x||_p. Then ||A x|| <=
      ||A|| ||x|| (consistency) and ||A B|| <= ||A|| ||B||
      (submultiplicativity), and ||I|| = 1, so kappa(I) = 1.
    - ||A||_2 is the largest singular value, sqrt(lambda_max(A^T A));
      it is taken from NumPy's SVD here (Chapter 7 computes singular
      values with its own eigenvalue solvers).
    - Inputs are copied to float64 and never modified.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch04_direct_solvers.linear_direct import (
    check_square_system,
    gauss_solve,
    lu_partial_pivot,
    lu_solve,
)


def _check_p(p: float | str) -> float:
    """1, 2 or inf as a float; "inf" is accepted."""
    if isinstance(p, str):
        if p.lower() in ("inf", "infinity"):
            return np.inf
        raise ValueError(f"p must be 1, 2 or inf, got {p!r}")
    if p in (1, 2) or p == np.inf:
        return float(p)
    raise ValueError(f"p must be 1, 2 or inf, got {p!r}")


def _real_array(x: ArrayLike, name: str, ndim: int) -> NDArray[np.float64]:
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real")
    a = np.array(x, dtype=np.float64)
    if a.ndim != ndim or a.size == 0:
        raise ValueError(f"{name} must be a non-empty {ndim}-D array, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


# --------------------------------------------------------------------------
# Norms
# --------------------------------------------------------------------------


def vector_norm(x: ArrayLike, p: float | str = 2) -> float:
    """The p-norm of a vector: sum |x_i| (p = 1), the Euclidean length
    sqrt(sum x_i^2) (p = 2) or max |x_i| (p = inf).

    Every norm is positive for x != 0, scales as ||a x|| = |a| ||x|| and
    satisfies the triangle inequality. The 2-norm divides by max |x_i|
    before squaring, so it neither overflows nor underflows.

    Raises:
        ValueError: if x is not a non-empty, finite, real 1-D array or p is
            not 1, 2 or inf.

    Cost: O(n).
    """
    p = _check_p(p)
    x = np.abs(_real_array(x, "x", 1))
    if p == 1:
        return float(np.sum(x))
    scale = float(np.max(x))
    if p == np.inf or scale == 0:
        return scale
    return scale * float(np.sqrt(np.sum((x / scale) ** 2)))


def induced_norm(A: ArrayLike, p: float | str = 2) -> float:
    """The matrix norm induced by the vector p-norm, max ||A x|| / ||x||.

    p = 1: the largest column sum of |a_ij|. p = inf: the largest row sum.
    p = 2: the largest singular value, sqrt(lambda_max(A^T A)); for a
    diagonal matrix that is max |d_ii|, for an orthogonal one 1.

    Args:
        A: real m x n matrix.
        p: 1, 2 or inf.

    Raises:
        ValueError: if A is not a non-empty, finite, real 2-D array or p is
            not 1, 2 or inf.

    Cost: O(m n) for p = 1 and inf, O(m n min(m, n)) for p = 2 (an SVD).
    """
    p = _check_p(p)
    A = _real_array(A, "A", 2)
    if p == 1:
        return float(np.max(np.sum(np.abs(A), axis=0)))
    if p == np.inf:
        return float(np.max(np.sum(np.abs(A), axis=1)))
    return float(np.linalg.svd(A, compute_uv=False)[0])


def condition_number(A: ArrayLike, p: float | str = 2) -> float:
    """kappa_p(A) = ||A||_p ||A^-1||_p, at least 1.

    For a singular A the result is inf, or about 1 / eps when rounding
    hides the exact singularity (as np.linalg.cond).

    For p = 2 it is sigma_max / sigma_min from the singular values. For
    p = 1 and inf A^-1 is formed column by column from one LU factorisation
    (fine for a diagnostic on small matrices; to solve systems, never form
    A^-1). kappa(I) = 1, kappa(a A) = kappa(A), and kappa_2(Q) = 1 for every
    orthogonal Q.

    Raises:
        ValueError: if A is not a non-empty, finite, real square matrix or p
            is not 1, 2 or inf.

    Cost: (2/3) n^3 + 2 n^3 flops for p = 1 and inf (LU, then n solves),
    O(n^3) for p = 2 (an SVD).
    """
    p = _check_p(p)
    A = _real_array(A, "A", 2)
    A, _ = check_square_system(A)
    if p == 2:
        s = np.linalg.svd(A, compute_uv=False)
        return float(s[0] / s[-1]) if s[-1] > 0 else np.inf
    try:
        inverse = lu_solve(*lu_partial_pivot(A, tol=0.0), np.eye(A.shape[0]))
    except ValueError:
        return np.inf  # an exact zero pivot: A is singular
    if not np.all(np.isfinite(inverse)):
        return np.inf  # the inverse overflows
    # kappa >= 1 holds for every induced norm; rounding can give 1 - eps
    return max(1.0, induced_norm(A, p) * induced_norm(inverse, p))


@dataclass(frozen=True, eq=False)
class SphereImage:
    """The unit sphere of a p-norm in R^2 and its image under a 2 x 2 matrix.

    Attributes:
        points: shape (2, m), points with ||x||_p = 1, counterclockwise from
            the direction (1, 0).
        image: shape (2, m), A @ points.
        x_max, x_min: unit vectors (||x||_p = 1) that A stretches most and
            least.
        max_stretch: ||A x_max||_p = ||A||_p.
        min_stretch: ||A x_min||_p = 1 / ||A^-1||_p. For a singular A it is 0
            up to rounding (then stretch_ratio is inf or about 1 / eps).
    """

    points: NDArray[np.float64]
    image: NDArray[np.float64]
    x_max: NDArray[np.float64]
    x_min: NDArray[np.float64]
    max_stretch: float
    min_stretch: float

    @property
    def stretch_ratio(self) -> float:
        """max_stretch / min_stretch: the condition number kappa_p(A)."""
        return self.max_stretch / self.min_stretch if self.min_stretch else np.inf


def _norm_columns(X: NDArray[np.float64], p: float) -> NDArray[np.float64]:
    if p == 1:
        return np.sum(np.abs(X), axis=0)
    if p == np.inf:
        return np.max(np.abs(X), axis=0)
    return np.hypot(X[0], X[1])


def _extreme_directions(A: NDArray[np.float64], p: float) -> NDArray[np.float64]:
    """Directions among which ||A x||_p / ||x||_p takes its max and min.

    p = 2: the right singular vectors (eigenvectors of A^T A, in closed
    form). p = 1 and inf: on each edge of the diamond or square the stretch
    is a convex piecewise-linear function, so its extremes sit at a corner
    or where a piece changes, i.e. where r_1 . x, r_2 . x, (r_1 + r_2) . x or
    (r_1 - r_2) . x vanishes (r_i the rows of A).
    """
    if p == 2:
        M = A.T @ A
        t = 0.5 * np.arctan2(2 * M[0, 1], M[0, 0] - M[1, 1])
        t = np.array([t, t + np.pi / 2])
        return np.vstack([np.cos(t), np.sin(t)])
    corners = (
        np.array([[1, 0, -1, 0], [0, 1, 0, -1]], dtype=float)
        if p == 1
        else np.array([[1, -1, -1, 1], [1, 1, -1, -1]], dtype=float)
    )
    r1, r2 = A
    normals = [r for r in (r1, r2, r1 + r2, r1 - r2) if np.any(r != 0)]
    perp = np.array([[-r[1], r[0]] for r in normals]).T.reshape(2, -1)
    return np.hstack([corners, perp, -perp])


def unit_sphere_image(A: ArrayLike, p: float | str = 2, m: int = 400) -> SphereImage:
    """The unit sphere of the p-norm in R^2 and its image under a 2 x 2 A.

    The p-unit sphere {x : ||x||_p = 1} is a diamond (p = 1), a circle
    (p = 2) or a square (p = inf); A maps it to a closed curve. The
    largest stretch ||A x||_p over the sphere is ||A||_p, the smallest is
    1 / ||A^-1||_p, and their ratio is kappa_p(A): the condition number says
    how much more A stretches its most stretched direction than its least
    stretched one. kappa = 1 means the image is the sphere scaled (A a
    multiple of an orthogonal matrix for p = 2). The extremes are found
    among a few candidate directions computed from A (no inverse needed),
    so they are exact up to rounding; the m sample points are for drawing.

    Args:
        A: real 2 x 2 matrix.
        p: 1, 2 or inf.
        m: number of sample points, m >= 8.

    Raises:
        ValueError: if A is not a finite real 2 x 2 matrix, p is not 1, 2 or
            inf, or m < 8.

    Cost: O(m).
    """
    p = _check_p(p)
    A = _real_array(A, "A", 2)
    if A.shape != (2, 2):
        raise ValueError(f"A must be 2 x 2, got shape {A.shape}")
    m = int(m)
    if m < 8:
        raise ValueError(f"m must be at least 8, got {m}")
    theta = 2 * np.pi * np.arange(m) / m
    d = np.vstack([np.cos(theta), np.sin(theta)])
    points = d / _norm_columns(d, p)
    image = A @ points
    cand = _extreme_directions(A, p)
    cand = np.hstack([cand / _norm_columns(cand, p), points])
    stretch = _norm_columns(A @ cand, p)
    i_max, i_min = int(np.argmax(stretch)), int(np.argmin(stretch))
    return SphereImage(
        points,
        image,
        cand[:, i_max].copy(),
        cand[:, i_min].copy(),
        float(stretch[i_max]),
        float(stretch[i_min]),
    )


# --------------------------------------------------------------------------
# Perturbations
# --------------------------------------------------------------------------


def perturbation_bound(kappa: float, eps_A: float, eps_b: float | None = None) -> float:
    """Worst-case relative change of x when A and b are perturbed.

    If (A + dA)(x + dx) = b + db with ||dA|| <= eps_A ||A|| and
    ||db|| <= eps_b ||b||, and kappa eps_A < 1 (then A + dA is still
    nonsingular, because ||dA|| < 1 / ||A^-1||), then
        ||dx|| / ||x|| <= kappa / (1 - kappa eps_A) * (eps_A + eps_b).
    With eps_A = eps_b = eps this is 2 eps kappa / (1 - eps kappa), about
    2 eps kappa while eps kappa << 1. The bound is sharp to first order in
    eps (the leading term kappa (eps_A + eps_b) is attained for suitable dA,
    db and b); random perturbations usually stay well below it.

    Args:
        kappa: condition number ||A|| ||A^-1|| (>= 1) in the norm used.
        eps_A: relative size of dA, >= 0.
        eps_b: relative size of db, >= 0; default eps_A.

    Raises:
        ValueError: if kappa < 1 or not finite, a relative size is negative
            or NaN, or kappa * eps_A >= 1 (then A + dA may be singular and
            no bound holds).
    """
    eps_b = eps_A if eps_b is None else eps_b
    if not (kappa >= 1 and np.isfinite(kappa)):
        raise ValueError(f"kappa must be finite and >= 1, got {kappa}")
    if not (eps_A >= 0 and eps_b >= 0):
        raise ValueError(f"eps_A and eps_b must be >= 0, got {eps_A}, {eps_b}")
    if kappa * eps_A >= 1:
        raise ValueError(
            f"kappa * eps_A = {kappa * eps_A:.3g} >= 1: A + dA may be singular"
        )
    return kappa / (1 - kappa * eps_A) * (eps_A + eps_b)


def perturbed_solve_errors(
    A: ArrayLike,
    b: ArrayLike,
    eps: float,
    trials: int = 100,
    p: float | str = np.inf,
    rng: np.random.Generator | int = 0,
) -> NDArray[np.float64]:
    """Relative changes ||x~ - x||_p / ||x||_p for random perturbations.

    Each trial draws Gaussian dA and db, scales them to ||dA||_p =
    eps ||A||_p and ||db||_p = eps ||b||_p, and solves (A + dA) x~ = b + db
    with gauss_solve. The results lie below perturbation_bound(kappa_p(A),
    eps) up to the rounding error of the solves themselves.

    Args:
        A: square nonsingular matrix (not modified).
        b: right-hand side, shape (n,), b != 0.
        eps: relative size of the perturbations, > 0.
        trials: number of random perturbations, >= 1.
        p: 1, 2 or inf, the norm for sizes and errors.
        rng: seed or generator.

    Raises:
        ValueError: on shape errors, b == 0, eps <= 0, trials < 1, a bad p,
            or a singular (perturbed) matrix.

    Cost: trials * ((2/3) n^3 + O(n^2)) flops.
    """
    p = _check_p(p)
    A, b = check_square_system(A, b)
    if b.ndim != 1:
        raise ValueError(f"b must have shape ({A.shape[0]},), got {b.shape}")
    if not eps > 0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    norm_b = vector_norm(b, p)
    if norm_b == 0:
        raise ValueError("b must not be zero")
    gen = np.random.default_rng(rng)
    x = gauss_solve(A, b)
    norm_x = vector_norm(x, p)
    norm_A = induced_norm(A, p)
    out = np.empty(trials)
    for t in range(trials):
        E = gen.standard_normal(A.shape)
        e = gen.standard_normal(b.shape)
        dA = E * (eps * norm_A / induced_norm(E, p))
        db = e * (eps * norm_b / vector_norm(e, p))
        out[t] = vector_norm(gauss_solve(A + dA, b + db) - x, p) / norm_x
    return out


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------


def row_equilibration(A: ArrayLike) -> NDArray[np.float64]:
    """Row scaling d with d_i = 1 / sum_j |a_ij|: every row of D A, D = diag(d),
    has absolute row sum 1.

    The simplest preconditioner: solve (D A) x = D b instead of A x = b,
    same solution. Rows that differ in scale only by their units (metres
    against millimetres) make kappa_inf(A) large for no good reason; after
    the scaling kappa_inf(D A) is the smallest over all row scalings (van
    der Sluis), and partial pivoting compares rows on an equal footing.

    Raises:
        ValueError: if A is not a non-empty, finite, real square matrix or
            has a zero row (then A is singular).

    Cost: O(n^2).
    """
    A = _real_array(A, "A", 2)
    A, _ = check_square_system(A)
    sums = np.sum(np.abs(A), axis=1)
    if np.any(sums == 0):
        raise ValueError("A has a zero row (singular)")
    return 1.0 / sums
