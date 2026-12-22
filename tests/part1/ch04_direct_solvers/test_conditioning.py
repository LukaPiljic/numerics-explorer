"""Tests for numprog.part1.ch04_direct_solvers.conditioning."""

import numpy as np
import pytest
import scipy.linalg

from numprog.part1.ch04_direct_solvers.conditioning import (
    condition_number,
    induced_norm,
    perturbation_bound,
    perturbed_solve_errors,
    row_equilibration,
    unit_sphere_image,
    vector_norm,
)
from numprog.part1.ch04_direct_solvers.linear_direct import hilbert

PS = [1, 2, np.inf]


# --- norms -------------------------------------------------------------------


@pytest.mark.parametrize("p", PS)
def test_vector_norm_matches_numpy(p) -> None:
    rng = np.random.default_rng(0)
    for n in (1, 3, 10):
        x = rng.standard_normal(n)
        assert vector_norm(x, p) == pytest.approx(np.linalg.norm(x, p), rel=1e-14)
    assert vector_norm([3, -4], 1) == 7 and vector_norm([3, -4]) == 5
    assert vector_norm([3, -4], "inf") == 4
    assert vector_norm(np.zeros(3), 2) == 0.0


def test_vector_norm_axioms_and_scaling() -> None:
    rng = np.random.default_rng(1)
    for p in PS:
        for _ in range(50):
            x, y = rng.standard_normal((2, 5))
            a = rng.standard_normal()
            assert (
                vector_norm(x + y, p) <= vector_norm(x, p) + vector_norm(y, p) + 1e-12
            )
            assert vector_norm(a * x, p) == pytest.approx(abs(a) * vector_norm(x, p))
    # the 2-norm scales first: no overflow, no underflow
    assert vector_norm([3e200, 4e200]) == pytest.approx(5e200)
    assert vector_norm([3e-200, 4e-200]) == pytest.approx(5e-200)
    # ||x||_inf <= ||x||_2 <= ||x||_1 <= n ||x||_inf
    x = rng.standard_normal(7)
    assert vector_norm(x, np.inf) <= vector_norm(x, 2) <= vector_norm(x, 1)
    assert vector_norm(x, 1) <= 7 * vector_norm(x, np.inf)


@pytest.mark.parametrize("p", PS)
def test_induced_norm_matches_numpy_and_its_definition(p) -> None:
    rng = np.random.default_rng(2)
    for shape in ((1, 1), (3, 3), (5, 2), (2, 6)):
        A = rng.standard_normal(shape)
        assert induced_norm(A, p) == pytest.approx(np.linalg.norm(A, p), rel=1e-12)
        # no vector is stretched more than ||A||
        X = rng.standard_normal((shape[1], 200))
        ratios = [vector_norm(A @ x, p) / vector_norm(x, p) for x in X.T]
        assert max(ratios) <= induced_norm(A, p) * (1 + 1e-12)


def test_induced_norm_consistency_submultiplicativity_and_special_matrices() -> None:
    rng = np.random.default_rng(3)
    for p in PS:
        A, B = rng.standard_normal((2, 4, 4))
        assert induced_norm(A @ B, p) <= induced_norm(A, p) * induced_norm(B, p) + 1e-12
        assert induced_norm(np.eye(4), p) == 1.0
    d = np.array([2.0, -7.0, 0.5])
    assert induced_norm(np.diag(d), 2) == pytest.approx(7.0)  # max |d_ii|
    Q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    assert induced_norm(Q, 2) == pytest.approx(1.0)
    assert np.linalg.det(Q) == pytest.approx(np.sign(np.linalg.det(Q)))  # +-1


def test_norms_validate() -> None:
    with pytest.raises(ValueError, match="p must be"):
        vector_norm([1.0], 3)
    with pytest.raises(ValueError, match="p must be"):
        induced_norm(np.eye(2), "fro")
    with pytest.raises(ValueError, match="x must"):
        vector_norm(np.ones((2, 2)))
    with pytest.raises(ValueError, match="A must"):
        induced_norm([1.0, 2.0])
    with pytest.raises(ValueError, match="real"):
        vector_norm([1j])
    with pytest.raises(ValueError, match="finite"):
        induced_norm([[np.nan]])


# --- condition number ----------------------------------------------------------


@pytest.mark.parametrize("p", PS)
def test_condition_number_matches_numpy(p) -> None:
    rng = np.random.default_rng(4)
    for n in (1, 2, 6):
        A = rng.standard_normal((n, n))
        assert condition_number(A, p) == pytest.approx(np.linalg.cond(A, p), rel=1e-9)
    assert condition_number(np.eye(3), p) == 1.0
    H = hilbert(6)
    assert condition_number(H, p) == pytest.approx(np.linalg.cond(H, p), rel=1e-6)
    assert condition_number([[1.0, 2.0], [2.0, 4.0]], p) > 1e15  # singular


def test_condition_number_invariances() -> None:
    rng = np.random.default_rng(5)
    A = rng.standard_normal((4, 4))
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    for p in PS:
        assert condition_number(-3.5 * A, p) == pytest.approx(condition_number(A, p))
        assert condition_number(A, p) >= 1.0
    assert condition_number(Q, 2) == pytest.approx(1.0)
    assert condition_number(Q @ A, 2) == pytest.approx(condition_number(A, 2))


@pytest.mark.parametrize("p", PS)
def test_unit_sphere_image_stretches_give_the_condition_number(p) -> None:
    rng = np.random.default_rng(6)
    for _ in range(200):
        A = rng.integers(-5, 6, size=(2, 2)).astype(float)
        if abs(np.linalg.det(A)) < 0.5:
            continue
        s = unit_sphere_image(A, p, m=16)
        assert s.max_stretch == pytest.approx(np.linalg.norm(A, p), rel=1e-12)
        assert s.min_stretch == pytest.approx(
            1 / np.linalg.norm(np.linalg.inv(A), p), rel=1e-12
        )
        assert s.stretch_ratio == pytest.approx(np.linalg.cond(A, p), rel=1e-12)
        assert vector_norm(s.x_max, p) == pytest.approx(1.0)
        assert vector_norm(s.x_min, p) == pytest.approx(1.0)


def test_unit_sphere_image_shapes() -> None:
    A = np.array([[2.0, 1.0], [0.0, 1.0]])
    for p in PS:
        s = unit_sphere_image(A, p, m=64)
        assert s.points.shape == s.image.shape == (2, 64)
        norms = [vector_norm(x, p) for x in s.points.T]
        assert np.allclose(norms, 1.0)
        assert np.allclose(s.image, A @ s.points)
    # identity and a rotation: kappa = 1, the circle maps onto itself
    c, sn = 0.6, 0.8
    rot = unit_sphere_image([[c, -sn], [sn, c]], 2)
    assert rot.stretch_ratio == pytest.approx(1.0)
    assert np.allclose(np.hypot(*rot.image), 1.0)
    singular = unit_sphere_image([[1.0, 2.0], [2.0, 4.0]], 2)
    assert singular.min_stretch == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="2 x 2"):
        unit_sphere_image(np.eye(3))
    with pytest.raises(ValueError, match="m must"):
        unit_sphere_image(np.eye(2), m=4)


# --- perturbations -------------------------------------------------------------


def test_perturbation_bound_formula() -> None:
    eps, kappa = 1e-3, 250.0
    assert perturbation_bound(kappa, eps) == pytest.approx(
        2 * eps * kappa / (1 - eps * kappa)
    )
    assert perturbation_bound(kappa, eps) == pytest.approx(2 / 3)
    # only b perturbed: kappa eps_b, the bound of the residual
    assert perturbation_bound(kappa, 0.0, eps) == pytest.approx(kappa * eps)
    assert perturbation_bound(1.0, 0.0) == 0.0
    with pytest.raises(ValueError, match="singular"):
        perturbation_bound(1e3, 1e-3)
    with pytest.raises(ValueError, match="kappa"):
        perturbation_bound(0.5, 1e-3)
    with pytest.raises(ValueError, match=">= 0"):
        perturbation_bound(10.0, -1e-3)


@pytest.mark.parametrize("p", PS)
def test_observed_perturbations_stay_below_the_bound(p) -> None:
    rng = np.random.default_rng(8)
    for A in (hilbert(4), rng.standard_normal((5, 5)), np.diag([1.0, 1e-3, 1e3])):
        b = A @ np.ones(A.shape[0])
        kappa = condition_number(A, p)
        for eps in (1e-10, 1e-8):
            if eps * kappa >= 0.5:
                continue
            errors = perturbed_solve_errors(A, b, eps, trials=40, p=p, rng=1)
            assert errors.shape == (40,)
            assert np.all(errors <= perturbation_bound(kappa, eps) * (1 + 1e-6))
            assert np.all(errors > 0)
            # random perturbations of the full size come within a modest
            # factor of the worst case (perturbations too small do not)
            assert errors.max() >= 0.1 * perturbation_bound(kappa, eps)


def test_observed_perturbations_need_the_change_of_A() -> None:
    # db alone moves x by at most kappa eps (perturbation_bound with
    # eps_A = 0); the observed worst case exceeds that, so dA contributes
    H = hilbert(4)
    b = H @ np.ones(4)
    kappa = condition_number(H, 2)
    errors = perturbed_solve_errors(H, b, 1e-10, trials=40, p=2, rng=1)
    assert errors.max() > perturbation_bound(kappa, 0.0, 1e-10)


@pytest.mark.parametrize("p", PS)
def test_perturbed_solve_errors_one_by_one_closed_form(p) -> None:
    # n = 1: scaling a Gaussian to a prescribed norm keeps only its sign, so
    # dA = +-eps |a|, db = +-eps |b| and x~ / x = (1 +- eps) / (1 +- eps).
    # The relative error is 0, 2 eps / (1 + eps) or 2 eps / (1 - eps), and
    # the last one is perturbation_bound(1, eps): the bound is attained.
    eps = 1e-3
    errors = perturbed_solve_errors([[-3.0]], [2.0], eps, trials=40, p=p, rng=5)
    possible = np.array([0.0, 2 * eps / (1 + eps), 2 * eps / (1 - eps)])
    nearest = np.abs(errors[:, None] - possible).argmin(axis=1)
    np.testing.assert_allclose(errors, possible[nearest], rtol=1e-12, atol=1e-15)
    # sign patterns are equally likely: each value occurs in 40 trials
    # (a miss would have probability below 3 * 0.75**40 = 3e-5 for any seed)
    assert set(nearest) == {0, 1, 2}
    assert errors.max() == pytest.approx(perturbation_bound(1.0, eps), rel=1e-12)


def test_observed_perturbations_grow_with_kappa() -> None:
    # with eps fixed the observed error follows kappa (Hilbert n = 3 ... 7)
    medians, kappas = [], []
    for n in range(3, 8):
        H = hilbert(n)
        b = H @ np.ones(n)
        medians.append(np.median(perturbed_solve_errors(H, b, 1e-12, trials=30)))
        kappas.append(condition_number(H, np.inf))
    slope = np.polyfit(np.log(kappas), np.log(medians), 1)[0]
    assert 0.7 < slope < 1.3


def test_perturbed_solve_errors_validates_and_is_reproducible() -> None:
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    first = perturbed_solve_errors(A, b, 1e-6, trials=5, rng=3)
    assert np.array_equal(first, perturbed_solve_errors(A, b, 1e-6, trials=5, rng=3))
    with pytest.raises(ValueError, match="eps"):
        perturbed_solve_errors(A, b, 0.0)
    with pytest.raises(ValueError, match="trials"):
        perturbed_solve_errors(A, b, 1e-6, trials=0)
    with pytest.raises(ValueError, match="b must not be zero"):
        perturbed_solve_errors(A, np.zeros(2), 1e-6)
    with pytest.raises(ValueError, match="b must have shape"):
        perturbed_solve_errors(A, np.ones((2, 2)), 1e-6)


# --- scaling -------------------------------------------------------------------


def test_row_equilibration_is_the_best_row_scaling() -> None:
    rng = np.random.default_rng(9)
    for _ in range(20):
        A = rng.standard_normal((4, 4)) * 10.0 ** rng.integers(-4, 5, size=(4, 1))
        d = row_equilibration(A)
        DA = d[:, None] * A
        assert np.allclose(np.sum(np.abs(DA), axis=1), 1.0)
        best = np.linalg.cond(DA, np.inf)
        assert best <= np.linalg.cond(A, np.inf) * (1 + 1e-9)
        # van der Sluis: no other diagonal row scaling does better
        for _ in range(20):
            other = 10.0 ** rng.uniform(-3, 3, size=4)
            assert best <= np.linalg.cond(other[:, None] * A, np.inf) * (1 + 1e-9)
        # the solution does not change
        b = rng.standard_normal(4)
        assert np.allclose(
            scipy.linalg.solve(DA, d * b), scipy.linalg.solve(A, b), rtol=1e-6
        )
    with pytest.raises(ValueError, match="zero row"):
        row_equilibration([[1.0, 2.0], [0.0, 0.0]])


@pytest.mark.parametrize("p", [1, np.inf])
def test_condition_number_is_never_below_one(p: float) -> None:
    # c * fl(1 / c) rounds to 1 - eps for c = 49, 98, ...
    for c in range(1, 200):
        kappa = condition_number(c * np.eye(2), p)
        assert kappa == pytest.approx(1.0, rel=1e-15) and kappa >= 1.0
        perturbation_bound(kappa, 1e-3)  # must accept what we computed


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning")
@pytest.mark.parametrize("p", PS)
def test_condition_number_is_inf_when_the_inverse_overflows(p: float) -> None:
    assert condition_number([[1e-310, 0.0], [0.0, 1.0]], p) == np.inf
