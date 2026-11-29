"""Row-sharded Lasso ISTA/FISTA with backtracking and a dual certificate."""
import time

import numpy as np
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from common.parallel import Workers


def make_problem(n=1000, d=100, seed=7, rho=0.8):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, d))
    A = lfilter([np.sqrt(1 - rho * rho)], [1, -rho], A, axis=1)
    A /= np.sqrt(np.mean(A * A, axis=0))
    truth = np.zeros(d)
    support = rng.choice(d, min(30, max(1, d // 10)), replace=False)
    truth[support] = rng.normal(size=len(support))
    b = A @ truth + 0.1 * rng.normal(size=n)
    lam = 0.05 * float(np.max(np.abs(A.T @ b))) / n
    return A, b, lam


class LassoShard:
    def __init__(self, shard):
        self.A, self.b, self.n = shard

    def __call__(self, request):
        _, x, gradient = request
        r = self.A @ x - self.b
        result = {"squared_residual": float(r @ r), "b_dot_residual": float(self.b @ r)}
        if gradient:
            result["gradient"] = self.A.T @ r / self.n
        return result


def certificate(evaluation, x, lam, n):
    """theta=r/(n*s), s=max(1, ||A.T r/n||inf / lambda)."""
    scale = max(1.0, float(np.max(np.abs(evaluation["gradient"]))) / lam)
    primal = evaluation["squared_residual"] / (2 * n) + lam * float(np.abs(x).sum())
    dual = (-evaluation["squared_residual"] / (2 * n * scale * scale)
            - evaluation["b_dot_residual"] / (n * scale))
    gap = primal - dual
    if gap < -1e-9 * max(1.0, abs(primal), abs(dual)):
        raise ArithmeticError("Negative Lasso primal-dual gap")
    return {"objective": primal, "dual_objective": dual,
            "relative_gap": max(0.0, gap) / max(1.0, abs(primal), abs(dual))}


def solve(A, b, lam, method="ista", processes=1, max_iterations=300,
          max_seconds=10.0, tolerance=1e-5, check_every=5, initial_L=1.0):
    if method not in ("ista", "fista") or lam <= 0 or initial_L <= 0:
        raise ValueError("Expected ista/fista, lambda>0 and initial_L>0")
    n, d = A.shape
    if not 1 <= processes <= n or check_every < 1:
        raise ValueError("Invalid processes or check interval")
    shards = [(np.ascontiguousarray(A[idx]), b[idx].copy(), n)
              for idx in np.array_split(np.arange(n), processes)]
    with threadpool_limits(limits=1), Workers(LassoShard, shards) as workers:
        # Drop coordinator-side shard copies after initial distribution.
        del shards
        start = time.perf_counter()
        counts = {"forward_products": 0, "transpose_products": 0,
                  "sample_gradients": 0, "backtracks": 0, "monitor_gradient_evaluations": 0}

        def evaluate(point, gradient=True):
            replies = workers.call(("evaluate", point, gradient))
            counts["forward_products"] += processes
            counts["transpose_products"] += processes if gradient else 0
            counts["sample_gradients"] += n if gradient else 0
            result = {key: sum(reply[key] for reply in replies) for key in replies[0]}
            return result

        x = np.zeros(d)
        y, momentum, L = x.copy(), 1.0, initial_L
        current = evaluate(x)
        history = []

        def record(iteration):
            row = {"iteration": iteration, **certificate(current, x, lam, n),
                   **counts, **workers.counters(), "L": L}
            row["elapsed_seconds"] = time.perf_counter() - start
            history.append(row)
            return row["relative_gap"] <= tolerance

        converged = record(0)
        status = "converged" if converged else "iteration_limit"
        iteration = 0
        for iteration in range(1, max_iterations + 1):
            if converged:
                break
            if time.perf_counter() - start >= max_seconds:
                status = "time_limit"
                break
            at_y = current if method == "ista" or iteration == 1 else evaluate(y)
            f_y = at_y["squared_residual"] / (2 * n)
            check = iteration % check_every == 0 or iteration == max_iterations
            trial_has_gradient = method == "ista" or check
            for _ in range(60):
                v = y - at_y["gradient"] / L
                trial_x = np.sign(v) * np.maximum(np.abs(v) - lam / L, 0)
                trial = evaluate(trial_x, trial_has_gradient)
                delta = trial_x - y
                bound = f_y + at_y["gradient"] @ delta + 0.5 * L * (delta @ delta)
                f_trial = trial["squared_residual"] / (2 * n)
                if f_trial <= bound + 1e-12 * max(1.0, abs(f_y)):
                    break
                L *= 2
                counts["backtracks"] += 1
            else:
                raise ArithmeticError("Backtracking failed")
            previous = x
            x, current = trial_x, trial
            next_momentum = (1 + np.sqrt(1 + 4 * momentum * momentum)) / 2
            y = (x + (momentum - 1) / next_momentum * (x - previous)
                 if method == "fista" else x.copy())
            momentum = next_momentum
            if check:
                if method == "fista":
                    counts["monitor_gradient_evaluations"] += 1
                converged = record(iteration)
                if converged:
                    status = "converged"
                    break
        completed = history[-1]["iteration"]
        # Record the actual final iterate, even if a time cap falls between checks.
        if not converged and iteration > 0:
            # A break at loop entry has not performed iteration's update.
            completed = iteration - 1 if status == "time_limit" else max_iterations
            if history[-1]["iteration"] != completed:
                if "gradient" not in current:
                    current = evaluate(x)
                    counts["monitor_gradient_evaluations"] += 1
                converged = record(completed)
                if converged:
                    status = "converged"
        result = {"method": method, "processes": processes, "status": status,
                  "n": n, "d": d, "lambda": lam, "tolerance": tolerance,
                  "check_every": check_every, "max_seconds": max_seconds,
                  "max_iterations": max_iterations, "initial_L": initial_L,
                  "history": history, **workers.counters(), **counts,
                  "solve_seconds": time.perf_counter() - start}
        result["time_to_target_seconds"] = next(
            (row["elapsed_seconds"] for row in history if row["relative_gap"] <= tolerance), None)
        return x, result
