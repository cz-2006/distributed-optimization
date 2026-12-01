"""按数据行分片求解 Lasso：ISTA/FISTA、回溯步长及原始—对偶证书。

工作进程仅计算局部损失和梯度；协调进程完成汇总、proximal 更新和停止判断。
"""
import time

import numpy as np
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from common.parallel import Workers


def make_problem(n=1000, d=100, seed=7, rho=0.8):
    """生成列相关、真实系数稀疏的回归实例，返回 A、b 和正则化系数。"""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, d))
    # 沿特征维递推引入相关性；lfilter 的默认初始状态为零。
    A = lfilter([np.sqrt(1 - rho * rho)], [1, -rho], A, axis=1)
    # 统一列的均方根尺度，不额外做均值中心化。
    A /= np.sqrt(np.mean(A * A, axis=0))
    truth = np.zeros(d)
    support = rng.choice(d, min(30, max(1, d // 10)), replace=False)
    truth[support] = rng.normal(size=len(support))
    b = A @ truth + 0.1 * rng.normal(size=n)
    # lambda_max 是零向量成为最优解的临界值；取其 5% 避免平凡解。
    lam = 0.05 * float(np.max(np.abs(A.T @ b))) / n
    return A, b, lam


class LassoShard:
    """单个工作进程持有的行分片，以及协调进程可调用的本地评估操作。"""

    def __init__(self, shard):
        """n 为全局样本数，使不等大小分片也能通过求和得到正确梯度。"""
        self.A, self.b, self.n = shard

    def __call__(self, request):
        """按需返回梯度；残差统计量用于损失、回溯和对偶证书。"""
        _, x, gradient = request
        r = self.A @ x - self.b
        result = {"squared_residual": float(r @ r), "b_dot_residual": float(self.b @ r)}
        if gradient:
            result["gradient"] = self.A.T @ r / self.n
        return result


def certificate(evaluation, x, lam, n):
    """缩放残差得到可行对偶点 theta=r/(n*s)，返回目标值和归一化间隙。"""
    # 该缩放保证 ||A.T theta||_inf <= lambda，对偶值因而是最优值下界。
    scale = max(1.0, float(np.max(np.abs(evaluation["gradient"]))) / lam)
    primal = evaluation["squared_residual"] / (2 * n) + lam * float(np.abs(x).sum())
    dual = (-evaluation["squared_residual"] / (2 * n * scale * scale)
            - evaluation["b_dot_residual"] / (n * scale))
    gap = primal - dual
    # 只容忍舍入级负间隙；较大的负值意味着证书或数据汇总存在问题。
    if gap < -1e-9 * max(1.0, abs(primal), abs(dual)):
        raise ArithmeticError("Negative Lasso primal-dual gap")
    return {"objective": primal, "dual_objective": dual,
            "relative_gap": max(0.0, gap) / max(1.0, abs(primal), abs(dual))}


def solve(A, b, lam, method="ista", processes=1, max_iterations=300,
          max_seconds=10.0, tolerance=1e-5, check_every=5, initial_L=1.0):
    """从零向量求解，返回最终解和完整计时/计数轨迹。

    processes 不含协调进程。时间预算在迭代边界检查；启动与求解分别计时。
    """
    if method not in ("ista", "fista") or lam <= 0 or initial_L <= 0:
        raise ValueError("Expected ista/fista, lambda>0 and initial_L>0")
    n, d = A.shape
    if not 1 <= processes <= n or check_every < 1:
        raise ValueError("Invalid processes or check interval")
    setup_start = time.perf_counter()
    # 每个工作进程只接收一份行分片；连续数组便于序列化和矩阵乘法。
    shards = [(np.ascontiguousarray(A[idx]), b[idx].copy(), n)
              for idx in np.array_split(np.arange(n), processes)]
    with threadpool_limits(limits=1), Workers(LassoShard, shards) as workers:
        # 分发完成后释放协调进程中的临时分片副本，保留原始输入用于外部核验。
        del shards
        start = time.perf_counter()
        setup_seconds = start - setup_start
        counts = {"forward_products": 0, "transpose_products": 0,
                  "sample_gradients": 0, "backtracks": 0, "monitor_gradient_evaluations": 0}

        def evaluate(point, gradient=True):
            """同步发送同一迭代点，求和得到全局残差统计与可选的全梯度。"""
            replies = workers.call(("evaluate", point, gradient))
            # 乘法计数为各分片之和；样本梯度数按实际覆盖的全局样本数累计。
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
            """证书计算完成后记录观测时间；达标时间不插值推算。"""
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
            # ISTA 的候选梯度可供下一轮复用；FISTA 仅在质量检查点额外求它。
            for _ in range(60):
                v = y - at_y["gradient"] / L
                # l1 正则项的 proximal 算子就是逐坐标软阈值。
                trial_x = np.sign(v) * np.maximum(np.abs(v) - lam / L, 0)
                trial = evaluate(trial_x, trial_has_gradient)
                delta = trial_x - y
                bound = f_y + at_y["gradient"] @ delta + 0.5 * L * (delta @ delta)
                f_trial = trial["squared_residual"] / (2 * n)
                # 检查光滑损失的二次上界；失败时增大 L，即减小步长。
                if f_trial <= bound + 1e-12 * max(1.0, abs(f_y)):
                    break
                L *= 2
                counts["backtracks"] += 1
            else:
                raise ArithmeticError("Backtracking failed")
            previous = x
            x, current = trial_x, trial
            # FISTA 在两个已接受点之间外推；ISTA 直接在当前解处计算下一步。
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
        # 时间上限可能落在两次定期检查之间，仍需记录真正返回的最终迭代点。
        if not converged and iteration > 0:
            # 若在循环入口退出，本轮尚未更新，所以完成次数减一。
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
                  "setup_before_solve_seconds": setup_seconds,
                  "history": history, **workers.counters(), **counts,
                  "solve_seconds": time.perf_counter() - start}
        result["time_to_target_seconds"] = next(
            (row["elapsed_seconds"] for row in history if row["relative_gap"] <= tolerance), None)
        return x, result
