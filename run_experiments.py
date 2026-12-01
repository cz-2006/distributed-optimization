"""串行安排小/中档合成实例的重复实验，保存完整轨迹、解向量和环境信息。

运行器只允许已讨论的规模与预算；分析绘图另由 analyze_experiments.py 完成。
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

# 在导入数值库前设置线程数，防止多个工作进程各自再启动大量计算线程。
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from common.load import ROOT, topic_module
from common.statistics import summarize

lasso = topic_module("1f-proximal-gradient")
simplex = topic_module("2d-linear-programming-simplex-methods")


def save_json(path, value):
    """使用 UTF-8 保存结果，拒绝 NaN/Infinity，避免生成含糊的实验记录。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def source_hashes():
    """记录运行时源文件的字节哈希；即使仅改注释，字节哈希也会变化。"""
    files = ["run_experiments.py", "common/parallel.py", "common/statistics.py",
             "1f-proximal-gradient/lasso.py", "2d-linear-programming-simplex-methods/revised_simplex.py"]
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}


def schedule(config):
    """固定数据实例，每轮重复内随机交错方法和 P，减轻顺序造成的计时偏差。"""
    # 排序随机种子独立于数据种子；改变运行顺序不会改变问题本身。
    rng = np.random.default_rng(config["order_seed"])
    jobs = []
    for topic, section, methods in [("1f", "lasso", ["ista", "fista"]),
                                     ("2d", "simplex", ["full", "partial"])]:
        for case in config[section]["cases"]:
            for repetition in range(1, config["repetitions"] + 1):
                group = [(method, p) for p in config["processes"] for method in methods]
                for index in rng.permutation(len(group)):
                    method, processes = group[index]
                    jobs.append({"topic": topic, "case": case, "method": method,
                                 "processes": processes, "repetition": repetition})
    return jobs


def verify_lasso(A, b, lam, x, result):
    """在协调进程用完整输入重算证书，核对分布式汇总；不计入达标时间。"""
    residual = A @ x - b
    ev = {"gradient": A.T @ residual / len(b), "squared_residual": float(residual @ residual),
          "b_dot_residual": float(b @ residual)}
    cert = lasso.certificate(ev, x, lam, len(b))
    recorded = result["history"][-1]
    return {"passed": bool(np.all(np.isfinite(x)) and
                           abs(cert["relative_gap"] - recorded["relative_gap"]) <= 1e-9 and
                           abs(cert["objective"] - recorded["objective"]) <= 1e-9), **cert}


def verify_lp(A, b, c, x, result, reference):
    """核对原问题可行性和独立参考目标，不参与自写求解器的 pivot 决策。"""
    primal = max(float(np.max(np.abs(A @ x - b))) / max(1.0, float(np.max(np.abs(b)))),
                 max(0.0, -float(np.min(x))) / max(1.0, float(np.max(np.abs(x)))))
    error = abs(float(c @ x) - reference) / max(1.0, abs(reference))
    claimed = result["status"] == "converged"
    # 未达标的有限解仍可如实保存；自称收敛的解必须通过参考核验。
    return {"passed": bool(np.all(np.isfinite(x)) and
                           (not claimed or max(primal, error) <= 10 * result["tolerance"])),
            "reference_relative_error": error, "primal_residual": primal}


def write_summary(output, records, config):
    """每完成一项就刷新可读汇总，完整的单次轨迹仍保存在各自 JSON 中。"""
    rows = summarize(records, config["repetitions"])
    save_json(output / "summary.json", rows)
    columns = sorted({key for row in rows for key in row})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    """检查配置、按顺序求解并逐次落盘；中断恢复不会覆盖已保存的运行。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/synthetic.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    # 明确排除尚未获准的大档，不因修改配置而悄悄扩大本轮实验。
    if config["lasso"]["cases"] != {"small": [5000, 500], "medium": [20000, 1000]} or config["simplex"]["cases"] != {"small": [50, 1000], "medium": [100, 5000]}:
        parser.error("Only the discussed small/medium sizes are authorized in this runner")
    if config["repetitions"] != 3 or config["processes"] != [1, 2, 4]:
        parser.error("Expected three repeats and P=1,2,4")
    if config["lasso"]["max_seconds"] > 30 or config["simplex"]["max_seconds"] > 20 or config["wall_budget_seconds"] > 1200:
        parser.error("Experiment budgets exceed the current bounded plan")
    output = ROOT / "results/synthetic-formal"
    run_dir = output / "runs"
    if output.exists() and not args.resume:
        parser.error("Output exists; inspect it or use --resume (no overwriting of runs)")
    run_dir.mkdir(parents=True, exist_ok=True)
    jobs, sources = schedule(config), source_hashes()
    metadata_path = output / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        # 配置或源码变化后不混入旧批次；历史哈希保留运行当时的真实内容。
        if metadata["config"] != config or metadata["source_sha256"] != sources:
            parser.error("Resume requires unchanged config and solver/instrumentation sources")
    else:
        metadata = {"phase": "repeated_synthetic", "config": config, "schedule": jobs,
                    "source_sha256": sources, "python": platform.python_version(),
                    "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
                    "created_local": time.strftime("%Y-%m-%d %H:%M:%S %z"), "instances": {}, "sessions": [],
                    "notes": ["P compute workers plus coordinator; spawn; one BLAS thread per process",
                              "Sequential runs, without concurrent correctness tests",
                              "Numeric payload excludes initial shards and transport framing",
                              "RSS is sampled sum, not peak physical memory",
                              "Timing includes monitoring; final external verification is excluded",
                              "End-to-end target includes shard preparation/startup, excludes common data generation",
                              "Three repeats estimate timing variability on fixed instances, not data variability"]}
    # 恢复时先加载已有结果，通过唯一 run_id 跳过已完成任务。
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("*.json"))]
    existing = {r["run_id"] for r in records}
    started = time.perf_counter()
    session = {"started_local": time.strftime("%Y-%m-%d %H:%M:%S %z"), "new_runs": 0}
    metadata["sessions"].append(session)
    save_json(metadata_path, metadata)
    prepared, last_key = None, None
    with threadpool_limits(limits=1):
        metadata["threadpools"] = threadpool_info()
        for job in jobs:
            run_id = "{topic}-{case}-{method}-p{processes}-r{repetition}".format(**job)
            if run_id in existing:
                continue
            if time.perf_counter() - started >= config["wall_budget_seconds"]:
                # 全批预算在任务边界检查；单次求解另有自己的时间/迭代上限。
                print("Session wall budget reached; completed runs preserved.", flush=True)
                break
            topic, case = job["topic"], job["case"]
            key = topic + "-" + case
            if key != last_key:
                # 同实例的所有配置复用同一输入，生成与参考解计算放在求解计时外。
                prepared = None
                prep_start = time.perf_counter()
                if topic == "1f":
                    n, d = config["lasso"]["cases"][case]
                    prepared = lasso.make_problem(n, d, seed=config["data_seed"], rho=config["lasso"]["rho"])
                    instance = {"n": n, "d": d, "lambda": prepared[2], "matrix_bytes": prepared[0].nbytes}
                else:
                    from scipy.optimize import linprog
                    m, n = config["simplex"]["cases"][case]
                    prepared = simplex.make_problem(m, n, seed=config["data_seed"],
                                                     entries_per_column=config["simplex"]["entries_per_column"])
                    A, b, c, basis = prepared
                    # HiGHS 仅提供独立目标值参照，不提供初始基或中间迭代信息。
                    reference = linprog(c, A_eq=A, b_eq=b, method="highs-ds", options={"time_limit": 15})
                    if not reference.success:
                        raise RuntimeError(reference.message)
                    instance = {"m": m, "n_decisions": n, "n_standard": A.shape[1], "nnz": A.nnz,
                                "reference_objective": float(reference.fun)}
                instance["preparation_reference_seconds"] = time.perf_counter() - prep_start
                metadata["instances"][key] = instance
                last_key = key
                save_json(metadata_path, metadata)
            invocation = time.perf_counter()
            if topic == "1f":
                A, b, lam = prepared
                options = {k: v for k, v in config["lasso"].items() if k not in ("cases", "rho")}
                x, result = lasso.solve(A, b, lam, method=job["method"], processes=job["processes"], **options)
            else:
                A, b, c, basis = prepared
                options = {k: v for k, v in config["simplex"].items() if k not in ("cases", "entries_per_column")}
                x, result = simplex.solve(A, b, c, basis, pricing=job["method"], processes=job["processes"], **options)
            total = time.perf_counter() - invocation
            result.update(job)
            result["run_id"] = run_id
            result["invocation_seconds_including_teardown"] = total
            # 先结束求解调用计时，再做额外核验；两者耗时口径分开。
            result["verification"] = (verify_lasso(A, b, lam, x, result) if topic == "1f" else
                                       verify_lp(A, b, c, x, result, metadata["instances"][key]["reference_objective"]))
            np.savez_compressed(run_dir / (run_id + ".npz"), x=x)
            # 逐次保存解、轨迹及完成状态，长批次中断后仍可审查已完成部分。
            save_json(run_dir / (run_id + ".json"), result)
            records.append(result)
            session["new_runs"] += 1
            metadata["completed_runs"] = len(records)
            metadata["complete"] = len(records) == len(jobs)
            save_json(metadata_path, metadata)
            write_summary(output, records, config)
            print(f'{len(records):02d}/{len(jobs)} {run_id}: {result["status"]}, '
                  f'target={result["time_to_target_seconds"]}, verified={result["verification"]["passed"]}', flush=True)
            if not result["verification"]["passed"]:
                raise ArithmeticError("External result check failed; batch stopped")
    session["elapsed_seconds_before_analysis"] = time.perf_counter() - started
    save_json(metadata_path, metadata)
    write_summary(output, records, config)
    print(f"Saved {len(records)} / {len(jobs)} runs in {output}", flush=True)


if __name__ == "__main__":
    # spawn 子进程导入本文件时不再次启动完整实验批次。
    main()
