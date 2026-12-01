"""小规模算法正确性测试；这些耗时不属于正式性能实验。"""
import os

# 子进程也继承单线程设置，避免测试环境的多线程竞争干扰结果。
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

from common.load import topic_module

lasso = topic_module("1f-proximal-gradient")
simplex = topic_module("2d-linear-programming-simplex-methods")


@pytest.mark.parametrize("method", ["ista", "fista"])
def test_lasso_orthogonal_closed_form(method):
    """A.T*A/n=I 时有软阈值解析解，用它独立核对两个方法的更新与证书。"""
    A = np.sqrt(4.0) * np.eye(4)
    b = np.array([3.0, -2.0, 0.1, 0.0])
    lam = 0.2
    z = A.T @ b / 4
    expected = np.sign(z) * np.maximum(np.abs(z) - lam, 0)
    x, result = lasso.solve(A, b, lam, method=method, processes=2,
                            tolerance=1e-10, check_every=1, max_iterations=20)
    np.testing.assert_allclose(x, expected, atol=1e-10)
    assert result["status"] == "converged"
    # 不仅比较数值，还确认实际创建了两个不同的工作进程。
    assert len(set(result["worker_pids"])) == 2


@pytest.mark.parametrize("processes", [1, 2])
def test_lasso_correlated_certificate_and_methods(processes):
    """相关特征下检查两方法收敛，并直接由完整数据重算证书。"""
    A, b, lam = lasso.make_problem(180, 20, seed=13)
    solutions = []
    for method in ("ista", "fista"):
        x, result = lasso.solve(A, b, lam, method=method, processes=processes,
                                initial_L=0.01, tolerance=1e-7, max_iterations=1500)
        # 故意设置过小的 L，确保回溯路径被执行，而非只覆盖固定步长情形。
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
    """两种定价在两个随机小实例上应满足约束，并与独立求解器目标一致。"""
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
    """检查后续块中的改善列及空子块，不能在首块无候选时提前宣布最优。"""
    # 初始唯一改善列在第二块；换基后离基松弛列仍留在原列分片中。
    A = sparse.csc_matrix([[1.0, 1.0, 1.0]])
    b, c = np.array([2.0]), np.array([1.0, -2.0, 0.0])
    x, result = simplex.solve(A, b, c, [2], pricing="partial", processes=1,
                              blocks=4, check_every=100, tolerance=1e-9)
    np.testing.assert_allclose(x, [0.0, 2.0, 0.0], atol=1e-10)
    assert result["status"] == "converged"
    assert result["pricing_rounds"] == 6  # 两轮找到入基列，四轮完成当前基的最优性扫描。


def test_budget_limits_are_reported():
    """预算不足必须报告 time_limit/pivot_limit，不能把停止当作收敛。"""
    A, b, lam = lasso.make_problem(50, 8)
    _, result = lasso.solve(A, b, lam, max_seconds=0)
    assert result["status"] == "time_limit"
    assert result["time_to_target_seconds"] is None
    A, b, c, basis = simplex.make_problem(5, 20)
    _, result = simplex.solve(A, b, c, basis, max_pivots=0)
    assert result["status"] == "pivot_limit"
    assert result["time_to_target_seconds"] is None


def test_partial_resets_coverage_after_pivot():
    """先前检查过的列可能在换基后变成改善列，覆盖状态必须重新计算。"""
    # 第 0 列起初不改善；第 1 列入基后，它的约化成本变负，需要重新搜索到它。
    A = sparse.csc_matrix([[-1.0, 1.0, 1.0, 0.0], [2.0, -1.0, 0.0, 1.0]])
    b, c = np.ones(2), np.array([0.5, -1.0, 0.0, 0.0])
    x, result = simplex.solve(A, b, c, [2, 3], pricing="partial", processes=1,
                              blocks=4, check_every=100, tolerance=1e-9)
    np.testing.assert_allclose(x, [2, 3, 0, 0], atol=1e-9)
    assert result["status"] == "converged"
    assert result["pivots"] == 2
