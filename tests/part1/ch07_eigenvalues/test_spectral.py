"""Tests for numprog.part1.ch07_eigenvalues.spectral (chapter 7e)."""

import numpy as np
import pytest

from numprog.part1.ch07_eigenvalues.eigen import pca
from numprog.part1.ch07_eigenvalues.spectral import (
    fiedler_vector,
    graph_laplacian,
    similarity_graph,
    spectral_bipartition,
    two_moons,
)


def test_graph_laplacian_properties() -> None:
    X, _ = two_moons(60, seed=1)
    W = similarity_graph(X, k=6)
    np.testing.assert_allclose(W, W.T)
    assert np.all(np.diag(W) == 0) or np.all(np.diag(W) == 1)
    L = graph_laplacian(W)
    np.testing.assert_allclose(L @ np.ones(60), 0, atol=1e-12)
    assert np.linalg.eigvalsh(L).min() > -1e-12  # positive semidefinite
    with pytest.raises(ValueError):
        graph_laplacian(-np.ones((3, 3)))


def test_fiedler_vector_matches_numpy() -> None:
    X, _ = two_moons(120, seed=2)
    W = similarity_graph(X, k=8)
    lam, v = fiedler_vector(W)
    w, V = np.linalg.eigh(graph_laplacian(W))
    assert lam == pytest.approx(w[1], rel=1e-6)
    assert abs(v @ V[:, 1]) == pytest.approx(1.0, abs=1e-6)  # sign arbitrary
    assert abs(v.sum()) < 1e-8  # orthogonal to the constant vector


def test_spectral_bipartition_separates_two_moons_a_line_does_not() -> None:
    X, labels = two_moons(300, noise=0.08, seed=0)
    pred = spectral_bipartition(similarity_graph(X, k=10))
    accuracy = max(np.mean(pred == labels), np.mean(pred != labels))
    assert accuracy == 1.0
    # best straight split along the first principal component
    line = (pca(X, 1).scores[:, 0] > 0).astype(int)
    assert max(np.mean(line == labels), np.mean(line != labels)) < 0.9


def test_disconnected_graph_has_fiedler_value_zero() -> None:
    # two separate triangles: lambda_2 = 0 and the Fiedler vector is
    # constant on each component
    T = np.ones((3, 3)) - np.eye(3)
    W = np.block([[T, np.zeros((3, 3))], [np.zeros((3, 3)), T]])
    lam, v = fiedler_vector(W)
    assert abs(lam) < 1e-10
    pred = spectral_bipartition(W)
    assert len(set(pred[:3])) == 1 and len(set(pred[3:])) == 1
    assert pred[0] != pred[3]


def test_similarity_graph_and_two_moons_reject_bad_input() -> None:
    with pytest.raises(ValueError):
        similarity_graph(np.ones(5), k=2)
    with pytest.raises(ValueError):
        similarity_graph(np.ones((5, 2)), k=5)
    with pytest.raises(ValueError):
        two_moons(1)


# --- regressions from the Part 1 audit ---


def _path(m: int) -> np.ndarray:
    P = np.zeros((m, m))
    i = np.arange(m - 1)
    P[i, i + 1] = P[i + 1, i] = 1.0
    return P


@pytest.mark.parametrize("m, p", [(3, 4), (5, 6), (10, 12)])
def test_fiedler_value_of_grid_graphs_is_the_closed_form(m: int, p: int) -> None:
    # Laplacian of a path P_p has eigenvalues 2 - 2 cos(pi j / p); for the
    # grid P_m x P_p, lambda_2 = 2 - 2 cos(pi / max(m, p))
    W = np.kron(_path(m), np.eye(p)) + np.kron(np.eye(m), _path(p))
    lam, v = fiedler_vector(W)
    assert lam == pytest.approx(2 - 2 * np.cos(np.pi / max(m, p)), rel=1e-8)
    assert abs(v.sum()) < 1e-8 and np.linalg.norm(v) == pytest.approx(1.0)
    L = graph_laplacian(W)
    assert np.linalg.norm(L @ v - lam * v) < 1e-6


def test_fiedler_value_on_two_moons_matches_eigvalsh() -> None:
    X, _ = two_moons(450, seed=5)
    W = similarity_graph(X, k=11)
    lam, v = fiedler_vector(W)
    assert lam == pytest.approx(np.linalg.eigvalsh(graph_laplacian(W))[1], rel=1e-6)
    assert abs(v.sum()) < 1e-8


def test_fiedler_value_matches_eigvalsh_over_many_seeds() -> None:
    for seed in range(12):
        X, _ = two_moons(150, seed=seed)
        W = similarity_graph(X, k=8)
        ev = np.linalg.eigvalsh(graph_laplacian(W))
        if ev[1] < 1e-8:
            continue  # disconnected graph, lambda_2 = 0
        lam, _ = fiedler_vector(W)
        assert lam == pytest.approx(ev[1], rel=1e-6), seed


# --- regressions from the public-release audit ---


def test_similarity_graph_with_repeated_points() -> None:
    # two triples of identical points, k = 2: every k-th-neighbour distance
    # is 0, so the default sigma was 0 and the weights exp(-0 / 0) = NaN
    X = [[0.0, 0.0]] * 3 + [[1.0, 1.0]] * 3
    W = similarity_graph(X, k=2)
    assert np.all(np.isfinite(W))
    np.testing.assert_array_equal(np.diag(W), 0.0)  # never its own neighbour
    block = np.ones((3, 3)) - np.eye(3)  # distance 0: weight 1 for any sigma
    np.testing.assert_array_equal(W, np.kron(np.eye(2), block))


def test_similarity_graph_default_sigma_skips_zero_distances() -> None:
    # k = 2: k-th-neighbour distances 0, 0, 0 (the duplicates), 1 and 2;
    # median 0, so the default is the median of the positive ones, 1.5
    X = np.array([[0.0, 0.0]] * 3 + [[1.0, 0.0], [2.0, 0.0]])
    W = similarity_graph(X, k=2)
    assert np.all(np.isfinite(W))
    assert W[3, 4] == pytest.approx(np.exp(-1.0 / (2 * 1.5**2)), rel=1e-15)
    # (1, 0) has four neighbours at distance 1 and picks two of them
    assert W[3, :3].max() == pytest.approx(np.exp(-1.0 / (2 * 1.5**2)), rel=1e-15)
    assert W[0, 1] == W[1, 2] == 1.0  # the duplicates: distance 0
    # (2, 0) has (1, 0) and one of the tied duplicates as its 2 neighbours
    far = W[4, :3]
    assert np.count_nonzero(far) == 1
    assert far.max() == pytest.approx(np.exp(-4.0 / (2 * 1.5**2)), rel=1e-15)


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan, np.inf])
def test_similarity_graph_rejects_a_bad_sigma(sigma: float) -> None:
    X, _ = two_moons(20, seed=2)
    with pytest.raises(ValueError, match="sigma"):
        similarity_graph(X, k=3, sigma=sigma)


def test_similarity_graph_rejects_complex_points() -> None:
    with pytest.raises(ValueError, match="^X must be real"):
        similarity_graph([[0.0, 1j], [1.0, 0.0], [2.0, 0.0]], k=1)
