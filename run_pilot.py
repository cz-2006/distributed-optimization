"""有限预算的合成数据试跑入口；每配置仅一次，不用于正式重复计时。"""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import time

# 在数值库导入前固定线程数，避免多进程与多线程嵌套竞争。
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy
from scipy.optimize import linprog
from threadpoolctl import threadpool_info, threadpool_limits

from common.load import ROOT, topic_module

lasso = topic_module("1f-proximal-gradient")
simplex = topic_module("2d-linear-programming-simplex-methods")


def write_results(output, records, metadata):
    """保存完整 JSON 历史及单次 CSV 摘要，未达标时间保持为空。"""
    output.mkdir(parents=True, exist_ok=True)
    (output / "runs.json").write_text(
        json.dumps({"metadata": metadata, "runs": records}, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    columns = ["topic", "method", "processes", "status", "iterations", "final_quality",
               "time_to_target_seconds", "solve_seconds", "startup_distribution_seconds",
               "sync_rounds", "numeric_payload_bytes", "sampled_peak_rss_bytes",
               "compute_work", "reference_relative_error"]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for result in records:
            last = result["history"][-1]
            row = {key: result.get(key) for key in columns}
            row["iterations"] = last.get("iteration", result.get("pivots"))
            row["final_quality"] = last.get("quality", last["relative_gap"])
            # 两题的工作量单位不同：样本梯度次数、非基列扫描次数。
            row["compute_work"] = (last["sample_gradients"] if result["topic"] == "1f"
                                   else last["priced_columns"] + last["monitor_columns"])
            writer.writerow(row)


def plot_results(output, records):
    """求解结束后才导入绘图模块，将数据交给公共分页绘图函数。"""
    from common.plotting import plot_results as readable_plot_results
    readable_plot_results(output, records)


def main():
    """运行小/中档短时试跑，或只在 P=2 下提高迭代上限作同规模校准。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["small", "medium"], default="small")
    parser.add_argument("--processes", type=int, nargs="+", choices=[1, 2, 4], default=[1, 2, 4])
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--calibrate", action="store_true",
                        help="One P=2 short calibration with higher iteration caps (not a large run)")
    args = parser.parse_args()
    if not 0 < args.seconds <= 15:
        # 试跑预算不能替代正式实验授权，禁止用此入口启动长时间运行。
        parser.error("Pilot iteration budget must be in (0, 15] seconds")
    if args.calibrate and args.processes != [2]:
        parser.error("Calibration is limited to --processes 2")
    suffix = "-calibration" if args.calibrate else ""
    output = ROOT / "results" / f"pilot-{args.stage}{suffix}"
    if (output / "runs.json").exists():
        # 已记录的试跑结果不覆盖，保留未达标运行的原始证据。
        parser.error(f"{output} already exists; keep the recorded pilot intact")
    start = time.perf_counter()
    metadata = {"phase": "pilot", "stage": args.stage, "repetitions": 1,
                "date_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                "platform": platform.platform(), "seed": 7,
                "processes": args.processes, "iteration_seconds_cap": args.seconds,
                "calibration": args.calibrate,
                "blas_threads": 1, "start_method": "spawn",
                "memory_measure": "sampled sum of coordinator and worker RSS; may double-count shared pages",
                "payload_measure": "iterative numeric fields only, excluding framing and initial shards",
                "notes": "Budgets checked at iteration boundaries; startup and final certificate may exceed cap."}
    records = []
    with threadpool_limits(limits=1):
        metadata["threadpools"] = threadpool_info()
        n, d = (1000, 100) if args.stage == "small" else (20000, 1000)
        preparation = time.perf_counter()
        A, b, lam = lasso.make_problem(n, d, seed=7)
        metadata["lasso"] = {"n": n, "d": d, "rho": 0.8, "lambda": lam,
                             "matrix_bytes": A.nbytes,
                             "preparation_seconds": time.perf_counter() - preparation}
        for processes in args.processes:
            for method in ("ista", "fista"):
                x, result = lasso.solve(A, b, lam, method=method, processes=processes,
                                       max_iterations=1500 if args.calibrate else 100,
                                       max_seconds=args.seconds)
                result["topic"] = "1f"
                records.append(result)
                # 每完成一个配置即保存，不必等到整批正常结束。
                write_results(output, records, metadata)
                print(f'1f {method} P={processes}: {result["status"]}, '
                      f'gap={result["history"][-1]["relative_gap"]:.3g}, '
                      f'solve={result["solve_seconds"]:.3f}s', flush=True)
        del A, b, x
        m, n = (30, 300) if args.stage == "small" else (100, 5000)
        preparation = time.perf_counter()
        A, b, c, basis = simplex.make_problem(m, n, seed=7)
        metadata["lp"] = {"m": m, "n_decisions": n, "n_standard": A.shape[1], "nnz": A.nnz,
                          "preparation_seconds": time.perf_counter() - preparation}
        reference_start = time.perf_counter()
        # 独立参考解只核验最终目标值，其计算耗时不计入被比较方法。
        reference = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs-ds",
                            options={"time_limit": 15})
        if not reference.success:
            raise RuntimeError(f"Reference failed: {reference.message}")
        metadata["lp"]["reference_objective"] = float(reference.fun)
        metadata["lp"]["reference_seconds"] = time.perf_counter() - reference_start
        for processes in args.processes:
            for pricing in ("full", "partial"):
                x, result = simplex.solve(A, b, c, basis, pricing=pricing, processes=processes,
                                          blocks=4, max_pivots=6000 if args.calibrate else 600,
                                          max_seconds=args.seconds)
                result.update(topic="2d", method=pricing)
                result["reference_relative_error"] = abs(float(c @ x) - reference.fun) / max(1.0, abs(reference.fun))
                records.append(result)
                write_results(output, records, metadata)
                print(f'2d {pricing} P={processes}: {result["status"]}, '
                      f'pivots={result["pivots"]}, error={result["reference_relative_error"]:.3g}, '
                      f'solve={result["solve_seconds"]:.3f}s', flush=True)
    metadata["total_pilot_seconds_before_plot"] = time.perf_counter() - start
    write_results(output, records, metadata)
    # 绘图不与求解并发，避免绘图库开销影响同批计时。
    plot_results(output, records)
    print(f"Saved bounded pilot to {output}", flush=True)


if __name__ == "__main__":
    # Windows spawn 要求入口受保护，避免子进程递归创建试跑任务。
    main()
