"""Chapter 7e: spectral clustering, splitting a graph with the Fiedler vector.

A similarity graph connects each point with its nearest neighbours. The
graph Laplacian L = D - W is symmetric positive semidefinite, with the
constant vector in its null space; the eigenvector of the second smallest
eigenvalue (the Fiedler vector) varies slowly along well-connected parts
of the graph and changes sign across a weak cut, so its signs split the
graph in two. The eigenvector comes from chapter 7's Lanczos iteration
on L + c 11^T / n, which moves the eigenvalue 0 of the constant vector to
the top of the spectrum. The same idea partitions sparse
meshes for parallel computing.

Contents:
    data        two_moons (two interleaved half circles)
    graphs      similarity_graph (symmetric k-nearest-neighbour graph),
                graph_laplacian
    splitting   fiedler_vector, spectral_bipartition

Conventions:
    - Inputs are copied and never modified; random data takes a seed.
    - Weight matrices are dense, symmetric and non-negative.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numprog.part1.ch07_eigenvalues.eigen import (
    _check_symmetric,
    _reject_complex,
    lanczos,
)


def two_moons(
    n_points: int, noise: float = 0.08, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Two interleaved half circles in the plane, a classic clustering test.

    Returns:
        (X, labels): points of shape (n_points, 2) and labels 0 / 1. Upper
        moon: (cos t, sin t), lower moon: (1 - cos t, 1/2 - sin t), t in
        [0, pi], plus Gaussian noise. Deterministic for a given seed.

    Raises:
        ValueError: if n_points < 2 or noise < 0.
    """
    if n_points < 2 or noise < 0:
        raise ValueError("need n_points >= 2 and noise >= 0")
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n_points)
    labels = rng.integers(0, 2, n_points)
    upper = np.column_stack([np.cos(t), np.sin(t)])
    lower = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    X = np.where(labels[:, None] == 0, upper, lower)
    return X + noise * rng.standard_normal((n_points, 2)), labels


def similarity_graph(
    X: ArrayLike, k: int = 10, sigma: float | None = None
) -> NDArray[np.float64]:
    """Symmetric k-nearest-neighbour graph with Gaussian weights.

    Points i and j are connected if one is among the k nearest neighbours
    of the other, with weight exp(-|x_i - x_j|^2 / (2 sigma^2)). The
    default sigma is the median distance to the k-th neighbour. Local
    neighbourhoods follow the shape of a cluster, which is why the graph
    can separate clusters that no straight line separates.

    Repeated points are allowed: a point is never its own neighbour, and
    if the median k-th-neighbour distance is 0 the default sigma is the
    median of the positive ones (1 if there are none: every edge then has
    length 0 and weight 1 for any sigma).

    Raises:
        ValueError: if X is complex or not 2-D, k is not in [1, n - 1], or
            sigma is given and not a finite positive number.

    Cost: O(n^2 d) for the distances, O(n^2) memory.
    """
    _reject_complex(X, "X")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (points as rows), got shape {X.shape}")
    n = X.shape[0]
    if not 1 <= k <= n - 1:
        raise ValueError(f"need 1 <= k <= n - 1 = {n - 1}, got {k}")
    if sigma is not None:
        sigma = float(sigma)
        if not (np.isfinite(sigma) and sigma > 0):
            raise ValueError(f"sigma must be finite and > 0, got {sigma}")
    d2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    # exclude the point itself explicitly: with repeated points a duplicate
    # ties with it at distance 0, and argsort may put either first
    masked = d2.copy()
    np.fill_diagonal(masked, np.inf)
    order = np.argsort(masked, axis=1)[:, :k]
    if sigma is None:
        kth = np.sqrt(d2[np.arange(n), order[:, -1]])
        sigma = float(np.median(kth))
        if sigma == 0:
            positive = kth[kth > 0]
            sigma = float(np.median(positive)) if positive.size else 1.0
    near = np.zeros((n, n), dtype=bool)
    near[np.arange(n)[:, None], order] = True
    near |= near.T
    return np.where(near, np.exp(-d2 / (2 * sigma**2)), 0.0)


def graph_laplacian(W: ArrayLike) -> NDArray[np.float64]:
    """Graph Laplacian L = D - W, D = diag of the row sums (degrees).

    x^T L x = 1/2 sum_ij w_ij (x_i - x_j)^2 >= 0, so L is symmetric positive
    semidefinite; L 1 = 0, and the multiplicity of the eigenvalue 0 is the
    number of connected components.

    Raises:
        ValueError: if W is not symmetric or has negative weights.
    """
    W = _check_symmetric(W)
    if np.any(W < 0):
        raise ValueError("weights must be non-negative")
    return np.diag(W.sum(axis=1)) - W


def fiedler_vector(
    W: ArrayLike, tol: float = 1e-8, seed: int = 0
) -> tuple[float, NDArray[np.float64]]:
    """Second smallest eigenpair of the graph Laplacian (algebraic connectivity).

    Minimising x^T L x over unit x orthogonal to the constant vector 1 gives
    the Fiedler vector: neighbours with large weights get similar values,
    so its sign splits the graph where few, weak edges cross (a relaxed
    minimum cut). Computed with lanczos (reorthogonalised) on the shifted
    matrix L + c 11^T / n with c = ||L||_F >= lambda_max: it has the same
    eigenvectors, but the constant vector now belongs to the eigenvalue c
    at the top of the spectrum, so the smallest Ritz value approximates
    lambda_2. Starting orthogonal to 1 is not enough on its own: rounding
    in the recurrence brings the constant vector back, and its Ritz value 0
    would then pass the residual test. The Ritz vector is projected onto
    the complement of 1 and normalised. The number of steps doubles until
    the residual ||L v - lambda v|| <= tol * ||L||_F.

    Returns:
        (lambda_2, v) with v of unit length.

    Raises:
        ValueError: as graph_laplacian, or if the graph has fewer than 3
            nodes.

    Cost: O(n k^2) for k Lanczos steps, usually k << n.
    """
    L = graph_laplacian(W)
    n = L.shape[0]
    if n < 3:
        raise ValueError("need at least 3 nodes")
    x0 = np.random.default_rng(seed).standard_normal(n)
    x0 -= x0.mean()
    norm = float(np.linalg.norm(L))
    shifted = L + norm / n  # L + c 11^T / n, c = ||L||_F >= lambda_max
    k = min(n, 25)
    while True:
        values, vectors = lanczos(shifted, k, x0).ritz(compute_vectors=True)
        lam, v = float(values[0]), vectors[:, 0]
        v = v - v.mean()  # project out the constant vector
        v /= np.linalg.norm(v)
        if np.linalg.norm(L @ v - lam * v) <= tol * norm or k == n:
            return lam, v
        k = min(n, 2 * k)


def spectral_bipartition(W: ArrayLike) -> NDArray[np.int64]:
    """Split a graph in two by the sign of its Fiedler vector.

    Returns:
        Labels 0 / 1 per node (which side is 0 is arbitrary).

    Raises:
        ValueError: as fiedler_vector.
    """
    _, v = fiedler_vector(W)
    return (v > 0).astype(np.int64)
