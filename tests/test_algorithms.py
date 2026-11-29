"""Small correctness checks, not performance experiments."""
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

from common.load import topic_module

lasso = topic_module("proximal-gradient")
simplex = topic_module("linear-programming-simplex-methods")


@pytest.mark.parametrize("method", ["ista", "fista"])
def test_lasso_orthogonal_closed_form(method):
    A = np.sqrt(4.0) * np.eye(4)
    b = np.array([3.0, -2.0, 0.1, 0.0])
    lam = 0.2
    z = A.T @ b / 4
    expected = np.sign(z) * np.maximum(np.abs(z) - lam, 0)
    x, result = lasso.solve(A, b, lam, method=method, processes=2,
                            tolerance=1e-10, check_every=1, max_iterations=20)
    np.testing.assert_allclose(x, expected, atol=1e-10)
    assert result["status"] == "converged"
    assert len(set(result["worker_pids"])) == 2


@pytest.mark.parametrize("processes", [1, 2])
def test_lasso_correlated_certificate_and_methods(processes):
    A, b, lam = lasso.make_problem(180, 20, seed=13)
    solutions = []
    for method in ("ista", "fista"):
        x, result = lasso.solve(A, b, lam, method=method, processes=processes,
                                initial_L=0.01, tolerance=1e-7, max_iterations=1500)
        assert result["status"] == "converged"
        r = A @ x - b
        gradient = A.T @ r / len(b)
        ev = {"gradient": gradient, "squared_residual": float(r @ r),
              "b_dot_residual": float(b @ r)}
        cert = lasso.certificate(ev, x, lam, len(b))
        assert cert["relative_gap"] <= 1e-7
        solutions.append(cert["objective"])
        assert result["backtracks"] > 0
    assert abs(solutions[0] - solutions[1]) < 2e-7


@pytest.mark.parametrize("pricing", ["full", "partial"])
@pytest.mark.parametrize("seed", [3, 9])
def test_simplex_matches_independent_highs(pricing, seed):
    A, b, c, basis = simplex.make_problem(12, 70, seed=seed)
    reference = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs-ds")
    assert reference.success
    x, result = simplex.solve(A, b, c, basis, pricing=pricing, processes=2,
                              tolerance=1e-8, max_pivots=500, check_every=7)
    assert result["status"] == "converged"
    np.testing.assert_allclose(c @ x, reference.fun, rtol=1e-7, atol=1e-7)
    assert np.max(np.abs(A @ x - b)) < 1e-7
    assert np.min(x) >= -1e-8
    assert result["history"][-1]["quality"] <= 1e-8


def test_partial_searches_later_blocks_and_can_reenter_old_basis_column():
    # Initially only the second structural column is improving. After it enters,
    # the slack leaves and must remain part of subsequent pricing searches.
    A = sparse.csc_matrix([[1.0, 1.0, 1.0]])
    b, c = np.array([2.0]), np.array([1.0, -2.0, 0.0])
    x, result = simplex.solve(A, b, c, [2], pricing="partial", processes=1,
                              blocks=4, check_every=100, tolerance=1e-9)
    np.testing.assert_allclose(x, [0.0, 2.0, 0.0], atol=1e-10)
    assert result["status"] == "converged"
    assert result["pricing_rounds"] == 6  # two scans to enter, four to certify


def test_budget_limits_are_reported():
    A, b, lam = lasso.make_problem(50, 8)
    _, result = lasso.solve(A, b, lam, max_seconds=0)
    assert result["status"] == "time_limit"
    assert result["time_to_target_seconds"] is None
    A, b, c, basis = simplex.make_problem(5, 20)
    _, result = simplex.solve(A, b, c, basis, max_pivots=0)
    assert result["status"] == "pivot_limit"
    assert result["time_to_target_seconds"] is None


def test_partial_resets_coverage_after_pivot():
    # Column 0 is nonimproving before column 1 enters, but improving afterwards.
    A = sparse.csc_matrix([[-1.0, 1.0, 1.0, 0.0], [2.0, -1.0, 0.0, 1.0]])
    b, c = np.ones(2), np.array([0.5, -1.0, 0.0, 0.0])
    x, result = simplex.solve(A, b, c, [2, 3], pricing="partial", processes=1,
                              blocks=4, check_every=100, tolerance=1e-9)
    np.testing.assert_allclose(x, [2, 3, 0, 0], atol=1e-9)
    assert result["status"] == "converged"
    assert result["pivots"] == 2
