"""Primal revised simplex with distributed full or cyclic partial pricing.

This first stage accepts a supplied feasible basis. It is not PIPS-S and does
not yet implement Phase I, general bounds, or incremental LU updates.
"""
import time

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits

from common.parallel import Workers


def make_problem(m=30, n=300, seed=7, entries_per_column=5):
    """Bounded resource allocation LP: min -profit*x, G*x+s=b, x,s>=0."""
    rng = np.random.default_rng(seed)
    k = min(entries_per_column, m)
    rows = np.concatenate([rng.choice(m, k, replace=False) for _ in range(n)])
    columns = np.repeat(np.arange(n), k)
    values = rng.uniform(0.2, 1.2, size=n * k)
    G = sparse.csc_matrix((values, (rows, columns)), shape=(m, n))
    b = np.asarray(G @ np.full(n, 0.1)).ravel() + rng.uniform(0.5, 1.5, m)
    A = sparse.hstack([G, sparse.eye(m)], format="csc")
    c = np.concatenate([-rng.uniform(0.5, 1.5, n), np.zeros(m)])
    return A, b, c, np.arange(n, n + m, dtype=np.int64)


class PricingShard:
    def __init__(self, shard):
        self.A, self.c, self.ids, self.blocks = shard
        self.groups = np.array_split(np.arange(len(self.ids)), self.blocks)
        self.pointer = 0

    def __call__(self, request):
        mode, y, basis = request
        if mode == "partial":
            selected = self.groups[self.pointer]
            self.pointer = (self.pointer + 1) % self.blocks
        elif mode == "full":
            selected = np.arange(len(self.ids))
        else:
            raise ValueError(mode)
        selected = selected[~np.isin(self.ids[selected], basis)]
        if not len(selected):
            return {"index": -1, "reduced_cost": float("inf"), "columns": 0, "nonzeros": 0}
        matrix = self.A[:, selected]
        costs = self.c[selected] - np.asarray(matrix.T @ y).ravel()
        # Global IDs are sorted, so argmin chooses the smallest ID on exact ties.
        best = int(np.argmin(costs))
        return {"index": int(self.ids[selected[best]]), "reduced_cost": float(costs[best]),
                "columns": len(selected), "nonzeros": matrix.nnz}


def solve(A, b, c, initial_basis, pricing="full", processes=1, blocks=4,
          max_pivots=2000, max_seconds=10.0, tolerance=1e-7, check_every=10):
    if pricing not in ("full", "partial") or blocks < 1 or check_every < 1:
        raise ValueError("Invalid pricing, block count, or check interval")
    A = sparse.csc_matrix(A, dtype=float)
    m, n = A.shape
    if not 1 <= processes <= n:
        raise ValueError("Invalid process count")
    basis = np.asarray(initial_basis, dtype=np.int64).copy()
    if basis.shape != (m,) or len(np.unique(basis)) != m:
        raise ValueError("Supply m distinct indices for a feasible basis")
    pricing_tol = tolerance * max(1.0, float(np.max(np.abs(c))))
    shards = [(A[:, ids], c[ids].copy(), ids, blocks)
              for ids in np.array_split(np.arange(n, dtype=np.int64), processes)]
    with threadpool_limits(limits=1), Workers(PricingShard, shards) as workers:
        del shards
        started = time.perf_counter()
        counts = {"priced_columns": 0, "priced_nonzeros": 0, "pricing_rounds": 0,
                  "monitor_columns": 0, "monitor_nonzeros": 0, "monitor_rounds": 0,
                  "lu_factorizations": 0, "basis_solves": 0, "degenerate_pivots": 0}
        timing = {"basis_seconds": 0.0, "pricing_seconds": 0.0, "monitor_seconds": 0.0}
        history = []

        def price(mode, y, monitor=False):
            start = time.perf_counter()
            replies = workers.call((mode, y, basis))
            prefix = "monitor" if monitor else "priced"
            counts[prefix + "_columns"] += sum(r["columns"] for r in replies)
            counts[prefix + "_nonzeros"] += sum(r["nonzeros"] for r in replies)
            counts["monitor_rounds" if monitor else "pricing_rounds"] += 1
            timing["monitor_seconds" if monitor else "pricing_seconds"] += time.perf_counter() - start
            return min(replies, key=lambda r: (r["reduced_cost"], r["index"]))

        def factor():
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
                raise ValueError("Basis is not primal feasible; Phase I is not implemented")
            return factors, xb, y

        def record(pivots, xb, y, reduced_min):
            x = np.zeros(n)
            x[basis] = xb
            objective, dual = float(c @ x), float(b @ y)
            eq = float(np.max(np.abs(A @ x - b))) / max(1.0, float(np.max(np.abs(b))))
            nonnegative = max(0.0, -float(np.min(x))) / max(1.0, float(np.max(np.abs(x))))
            primal = max(eq, nonnegative)
            dual_residual = max(0.0, -reduced_min) / max(1.0, float(np.max(np.abs(c))))
            gap = abs(objective - dual) / max(1.0, abs(objective), abs(dual))
            # Basic primal/dual objectives agree even at a nonoptimal BFS.
            # Dual feasibility must therefore be checked independently.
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
            # Coverage is local to this basis: never combine scans across pivots.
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
                converged = record(pivots, xb, y, min(0.0, smallest_seen))
                status = "converged" if converged else "numerical_failure"
                break
            entering = candidate["index"]
            start = time.perf_counter()
            direction = lu_solve(factors, A[:, entering].toarray().ravel())
            counts["basis_solves"] += 1
            positive = np.flatnonzero(direction > 1e-12)
            if not len(positive):
                status = "unbounded"
                break
            ratios = np.maximum(xb[positive], 0.0) / direction[positive]
            theta = float(np.min(ratios))
            ties = positive[np.abs(ratios - theta) <= 1e-12 * max(1.0, abs(theta))]
            leaving = int(ties[np.argmin(basis[ties])])
            counts["degenerate_pivots"] += int(theta <= 1e-12)
            basis[leaving] = entering
            timing["basis_seconds"] += time.perf_counter() - start
            pivots += 1
            factors, xb, y = factor()
            if pivots % check_every == 0:
                found = price("full", y, monitor=True)
                converged = record(pivots, xb, y, min(0.0, found["reduced_cost"]))
                if converged:
                    status = "converged"
        if history[-1]["pivots"] != pivots:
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
                  "history": history, **counts, **timing, **workers.counters(),
                  "solve_seconds": time.perf_counter() - started}
        result["time_to_target_seconds"] = next(
            (r["elapsed_seconds"] for r in history if r["quality"] <= tolerance), None)
        return x, result
