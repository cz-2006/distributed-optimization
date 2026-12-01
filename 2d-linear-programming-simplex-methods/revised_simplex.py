"""采用并行完整/循环部分定价的原始修正单纯形法。

需要输入原始可行基；基相关计算集中执行，每轮重新 LU 分解。
当前不实现 Phase I、一般变量界或增量 LU 更新，也不复现 PIPS-S。
"""
import time

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits

from common.parallel import Workers


def make_problem(m=30, n=300, seed=7, entries_per_column=5):
    """生成有界资源分配 LP：min -profit*x，G*x+s=b，x,s>=0。"""
    rng = np.random.default_rng(seed)
    k = min(entries_per_column, m)
    # 每列无放回选择资源位置，正消耗保证每个原始变量都有有限上界。
    rows = np.concatenate([rng.choice(m, k, replace=False) for _ in range(n)])
    columns = np.repeat(np.arange(n), k)
    values = rng.uniform(0.2, 1.2, size=n * k)
    G = sparse.csc_matrix((values, (rows, columns)), shape=(m, n))
    # 正余量使 x=0.1*1 严格满足资源不等式；x=0,s=b 则给出初始可行基。
    b = np.asarray(G @ np.full(n, 0.1)).ravel() + rng.uniform(0.5, 1.5, m)
    A = sparse.hstack([G, sparse.eye(m)], format="csc")
    # 将收益取负转成最小化，松弛变量成本为零，列编号接在原始变量之后。
    c = np.concatenate([-rng.uniform(0.5, 1.5, n), np.zeros(m)])
    return A, b, c, np.arange(n, n + m, dtype=np.int64)


class PricingShard:
    """固定列分片的本地定价器；循环指针跨 pivot 保留，搜索覆盖计数不保留。"""

    def __init__(self, shard):
        """保存本地列、成本、全局编号及固定子块。"""
        self.A, self.c, self.ids, self.blocks = shard
        self.groups = np.array_split(np.arange(len(self.ids)), self.blocks)
        self.pointer = 0

    def __call__(self, request):
        """返回本次搜索范围中的最负约化成本及工作量；不在本地决定换基。"""
        mode, y, basis = request
        if mode == "partial":
            selected = self.groups[self.pointer]
            self.pointer = (self.pointer + 1) % self.blocks
        elif mode == "full":
            # 完整质量检查不改变部分定价指针，避免监测改变算法搜索路径。
            selected = np.arange(len(self.ids))
        else:
            raise ValueError(mode)
        # 离基列仍留在原分片，后续可重新入基；仅排除当前基中的列。
        selected = selected[~np.isin(self.ids[selected], basis)]
        if not len(selected):
            return {"index": -1, "reduced_cost": float("inf"), "columns": 0, "nonzeros": 0}
        matrix = self.A[:, selected]
        costs = self.c[selected] - np.asarray(matrix.T @ y).ravel()
        # 全局编号按序排列，精确平局时 argmin 会选最小编号，便于复现。
        best = int(np.argmin(costs))
        return {"index": int(self.ids[selected[best]]), "reduced_cost": float(costs[best]),
                "columns": len(selected), "nonzeros": matrix.nnz}


def solve(A, b, c, initial_basis, pricing="full", processes=1, blocks=4,
          max_pivots=2000, max_seconds=10.0, tolerance=1e-7, check_every=10):
    """从给定可行基求解标准形式 LP，返回解和定价/基求解/通信轨迹。

    定价由 processes 个工作进程并行完成，LU、比值检验与 pivot 在协调进程完成。
    """
    if pricing not in ("full", "partial") or blocks < 1 or check_every < 1:
        raise ValueError("Invalid pricing, block count, or check interval")
    setup_start = time.perf_counter()
    A = sparse.csc_matrix(A, dtype=float)
    m, n = A.shape
    if not 1 <= processes <= n:
        raise ValueError("Invalid process count")
    basis = np.asarray(initial_basis, dtype=np.int64).copy()
    if basis.shape != (m,) or len(np.unique(basis)) != m:
        raise ValueError("Supply m distinct indices for a feasible basis")
    # 与记录中的归一化对偶违反量使用同一尺度。
    pricing_tol = tolerance * max(1.0, float(np.max(np.abs(c))))
    shards = [(A[:, ids], c[ids].copy(), ids, blocks)
              for ids in np.array_split(np.arange(n, dtype=np.int64), processes)]
    with threadpool_limits(limits=1), Workers(PricingShard, shards) as workers:
        del shards
        started = time.perf_counter()
        setup_seconds = started - setup_start
        counts = {"priced_columns": 0, "priced_nonzeros": 0, "pricing_rounds": 0,
                  "monitor_columns": 0, "monitor_nonzeros": 0, "monitor_rounds": 0,
                  "lu_factorizations": 0, "basis_solves": 0, "degenerate_pivots": 0}
        timing = {"basis_seconds": 0.0, "pricing_seconds": 0.0, "monitor_seconds": 0.0}
        history = []

        def price(mode, y, monitor=False):
            """同步定价并汇总候选；将算法扫描和额外监测的开销分开统计。"""
            start = time.perf_counter()
            replies = workers.call((mode, y, basis))
            prefix = "monitor" if monitor else "priced"
            counts[prefix + "_columns"] += sum(r["columns"] for r in replies)
            counts[prefix + "_nonzeros"] += sum(r["nonzeros"] for r in replies)
            counts["monitor_rounds" if monitor else "pricing_rounds"] += 1
            timing["monitor_seconds" if monitor else "pricing_seconds"] += time.perf_counter() - start
            return min(replies, key=lambda r: (r["reduced_cost"], r["index"]))

        def factor():
            """分解当前基，解出基本变量和基乘子；避免显式求逆。"""
            start = time.perf_counter()
            factors = lu_factor(A[:, basis].toarray())
            xb = lu_solve(factors, b)
            y = lu_solve(factors, c[basis], trans=1)
            counts["lu_factorizations"] += 1
            counts["basis_solves"] += 2
            timing["basis_seconds"] += time.perf_counter() - start
            if not np.all(np.isfinite(xb)) or not np.all(np.isfinite(y)):
                raise ArithmeticError("Nonfinite basis solution")
            if np.min(xb) < -1e-9 * max(1.0, float(np.max(np.abs(b)))):
                # 原始单纯形依赖可行基；这里不把不可行输入悄悄当作 Phase I。
                raise ValueError("Basis is not primal feasible; Phase I is not implemented")
            return factors, xb, y

        def record(pivots, xb, y, reduced_min):
            """同时检查等式/非负可行性、对偶可行性和归一化目标间隙。"""
            x = np.zeros(n)
            x[basis] = xb
            objective, dual = float(c @ x), float(b @ y)
            eq = float(np.max(np.abs(A @ x - b))) / max(1.0, float(np.max(np.abs(b))))
            nonnegative = max(0.0, -float(np.min(x))) / max(1.0, float(np.max(np.abs(x))))
            primal = max(eq, nonnegative)
            dual_residual = max(0.0, -reduced_min) / max(1.0, float(np.max(np.abs(c))))
            gap = abs(objective - dual) / max(1.0, abs(objective), abs(dual))
            # 非最优基本解也可能满足 c.T*x=b.T*y，必须独立检查对偶可行性。
            quality = max(primal, dual_residual, gap)
            row = {"pivots": pivots, "objective": objective, "dual_objective": dual,
                   "primal_residual": primal, "dual_residual": dual_residual,
                   "relative_gap": gap, "quality": quality, **counts, **timing,
                   **workers.counters()}
            row["elapsed_seconds"] = time.perf_counter() - started
            history.append(row)
            return quality <= tolerance

        factors, xb, y = factor()
        candidate = price("full", y, monitor=True)
        converged = record(0, xb, y, min(0.0, candidate["reduced_cost"]))
        status, pivots = ("converged" if converged else "pivot_limit"), 0
        while not converged and pivots < max_pivots:
            if time.perf_counter() - started >= max_seconds:
                status = "time_limit"
                break
            # 只有同一基下的扫描能合并为完整覆盖；每次换基后重新开始计数。
            smallest_seen = float("inf")
            candidate = None
            exhausted = True
            for _ in range(blocks if pricing == "partial" else 1):
                found = price(pricing, y)
                smallest_seen = min(smallest_seen, found["reduced_cost"])
                if found["reduced_cost"] < -pricing_tol:
                    candidate = found
                    exhausted = False
                    break
            if exhausted:
                # 所有当前非基列均已检查，才可据约化成本判断对偶可行。
                converged = record(pivots, xb, y, min(0.0, smallest_seen))
                status = "converged" if converged else "numerical_failure"
                break
            entering = candidate["index"]
            start = time.perf_counter()
            direction = lu_solve(factors, A[:, entering].toarray().ravel())
            counts["basis_solves"] += 1
            positive = np.flatnonzero(direction > 1e-12)
            if not len(positive):
                # 入基变量可无限增大且基本变量不会变负，形成无界改善方向。
                status = "unbounded"
                break
            # 舍入级负基本变量按零参与比值检验；明显不可行已由 factor 拒绝。
            ratios = np.maximum(xb[positive], 0.0) / direction[positive]
            theta = float(np.min(ratios))
            ties = positive[np.abs(ratios - theta) <= 1e-12 * max(1.0, abs(theta))]
            leaving = int(ties[np.argmin(basis[ties])])
            # 最小编号用于比值近似平局，但此规则不构成一般防循环证明。
            counts["degenerate_pivots"] += int(theta <= 1e-12)
            basis[leaving] = entering
            timing["basis_seconds"] += time.perf_counter() - start
            pivots += 1
            factors, xb, y = factor()
            if pivots % check_every == 0:
                # 两种方法使用同一监测频率，监测成本计入实际求解时间。
                found = price("full", y, monitor=True)
                converged = record(pivots, xb, y, min(0.0, found["reduced_cost"]))
                if converged:
                    status = "converged"
        if history[-1]["pivots"] != pivots:
            # 预算耗尽时仍认证并记录最后返回的基本解，不只保留上次检查点。
            found = price("full", y, monitor=True)
            converged = record(pivots, xb, y, min(0.0, found["reduced_cost"]))
            if converged:
                status = "converged"
        x = np.zeros(n)
        x[basis] = xb
        result = {"pricing": pricing, "processes": processes, "blocks": blocks,
                  "m": m, "n_standard": n, "status": status, "pivots": pivots,
                  "tolerance": tolerance, "check_every": check_every,
                  "max_seconds": max_seconds, "max_pivots": max_pivots,
                  "setup_before_solve_seconds": setup_seconds,
                  "history": history, **counts, **timing, **workers.counters(),
                  "solve_seconds": time.perf_counter() - started}
        result["time_to_target_seconds"] = next(
            (r["elapsed_seconds"] for r in history if r["quality"] <= tolerance), None)
        return x, result
