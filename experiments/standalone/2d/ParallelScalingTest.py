"""比较不同工作进程数下两种定价方法的耗时、通信量和加速比。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
# 每个进程只用一个数学库线程，避免线程间竞争影响计时
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flatten(data, prefix=""):
    """将嵌套字段展开为列，列表保留原顺序。"""
    result = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, name))
        elif isinstance(value, list):
            result[name] = json.dumps(value, ensure_ascii=False, allow_nan=False)
        else:
            result[name] = value
    return result


GUIDE = {
    "run_id": "单次运行编号，用于关联运行结果与检查点。",
    "topic": "选题编号。",
    "case": "问题规模。",
    "method": "定价方法为完整定价或部分定价。",
    "processes": "工作进程数，不包含协调进程。",
    "repetition": "同一固定实例上的计时重复编号。",
    "pivots": "累计换基次数。",
    "basis_seconds": "累计基相关耗时，单位秒，含基提取、方向求解、比值检验和分解求解。",
    "basis_solves": "累计求解基方程及其转置方程的次数，含方向求解。",
    "blocks": "部分定价时每个工作进程的子块数。",
    "check_every": "相邻两次定期精度检查之间的换基次数。",
    "degenerate_pivots": "步长不超过 1e-12 的累计换基次数。",
    "invocation_seconds_including_teardown": "求解器调用总耗时（秒），包括进程退出，不含独立验证。",
    "lu_factorizations": "基矩阵的累计 LU 分解次数。",
    "m": "约束数。",
    "max_pivots": "单次求解的换基次数上限。",
    "max_seconds": "单次求解的时间上限（秒）。",
    "monitor_columns": "精度检查累计扫描列数；与 priced_columns 相加得到总扫描量。",
    "monitor_nonzeros": "额外精度检查累计扫描的非零元素数。",
    "monitor_rounds": "额外精度检查的累计扫描轮数。",
    "monitor_seconds": "累计额外精度检查定价耗时，单位秒。",
    "n_standard": "引入松弛变量后标准形式的变量总数。",
    "numeric_payload_bytes": "累计双向数值载荷，单位字节，不含初始分片、序列化封装与协议头。",
    "priced_columns": "算法定价累计扫描列数，不含额外完整精度检查。",
    "priced_nonzeros": "算法定价累计扫描的非零元素数。",
    "pricing": "求解器采用的定价方法。",
    "pricing_rounds": "算法定价的累计扫描轮数。",
    "pricing_seconds": "累计算法定价耗时，单位秒，含本地计算、通信和汇总。",
    "round_wall_seconds": "累计同步阶段耗时，单位秒，包含本地计算。",
    "sampled_peak_rss_bytes": "协调及工作进程的采样 RSS 总和最大值，单位字节。",
    "setup_before_solve_seconds": "数据分片准备与进程启动耗时，单位秒，与求解分别计时。",
    "solve_seconds": "从开始求解到停止的耗时（秒）。",
    "source_file": "该次运行的原始记录路径。",
    "startup_distribution_seconds": "启动工作进程并分发数据的耗时（秒）。",
    "status": "求解停止时的状态。",
    "sync_rounds": "累计同步轮数，包含精度检查；一次请求并收齐全部回复计一轮。",
    "time_to_target_seconds": "首次记录达标时间，单位秒；检查点之间不插值。",
    "tolerance": "判定是否达标的精度阈值。",
    "verification.passed": "独立验证是否通过。",
    "verification.primal_residual": "独立验证计算的归一化原始可行性残差。",
    "verification.reference_relative_error": "相对于 HiGHS 参考目标值的相对误差。",
    "worker_compute_seconds_max_sum": "各轮最慢工作进程的计算耗时之和（秒）。",
    "worker_compute_seconds_sum": "所有工作进程的累计计算耗时之和（秒）。",
    "worker_pids": "工作进程的系统编号。",
    "dual_objective": "当前对偶目标值。",
    "dual_residual": "归一化对偶可行性残差，通过完整定价或完整扫描覆盖获得。",
    "elapsed_seconds": "检查点时的累计求解耗时，单位秒，包含监测和通信。",
    "objective": "当前原始目标值。",
    "primal_residual": "归一化原始可行性残差。",
    "quality": "原始可行性残差、对偶可行性残差与归一化间隙的最大值。",
    "relative_gap": "归一化对偶间隙，与原始及对偶可行性残差共同用于判定是否达标。",
    "end_to_end_target_time_median": "每次运行的达标时间加上准备及启动时间后所得的中位数（秒）。",
    "reached": "达到精度要求且通过独立验证的运行次数。",
    "runs": "该配置的实际运行次数。",
    "speedup": "同一规模、同一方法下，单个工作进程的达标时间中位数除以当前配置的达标时间中位数。",
    "target_numeric_payload_bytes_median": "首次达标时累计数值通信量的中位数（字节）。",
    "target_sync_rounds_median": "首次达标时累计同步轮数的中位数。",
    "target_time_max": "首次达标时间的最大值（秒）。",
    "target_time_median": "首次达标时间的中位数（秒）。",
    "target_time_min": "首次达标时间的最小值（秒）。",
}


def table(wb, name, rows):
    sh = wb.create_sheet(name)
    preferred = [
        "run_id",
        "topic",
        "case",
        "method",
        "processes",
        "repetition",
        "iteration",
        "pivots",
    ]
    keys = list(
        dict.fromkeys(
            [k for k in preferred if any(k in r for r in rows)]
            + sorted({k for r in rows for k in r})
        )
    )
    if not keys:
        keys = ["说明"]
        rows = [{"说明": "本次导出范围没有记录。"}]
    sh.append(keys)
    for row in rows:
        sh.append([row.get(k) for k in keys])
    sh.freeze_panes = "A2"
    sh.auto_filter.ref = sh.dimensions
    sh.sheet_view.showGridLines = False
    for cell in sh[1]:
        cell.fill = PatternFill("solid", fgColor="234C68")
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    sh.row_dimensions[1].height = 42
    for i, k in enumerate(keys, 1):
        sh.column_dimensions[get_column_letter(i)].width = (
            110
            if k == "source_file"
            else (
                76
                if k == "test_name"
                else (
                    70
                    if k in ("note", "value", "sha256", "inputs_and_expected")
                    else (
                        60
                        if k == "field"
                        else 42 if k == "run_id" else max(17, min(30, len(k) * 0.85))
                    )
                )
            )
        )
    for row in sh.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Microsoft YaHei", size=10)
            cell.alignment = Alignment(
                vertical="top",
                wrap_text=keys[cell.column - 1]
                in ("note", "inputs_and_expected", "failure_message"),
            )
            if isinstance(cell.value, float):
                cell.number_format = (
                    "0.00000000000000E+00"
                    if cell.value and abs(cell.value) < 0.0001
                    else "0.00000000000000"
                )
            elif isinstance(cell.value, int) and not isinstance(cell.value, bool):
                cell.number_format = "0"
        lines = max(
            [1]
            + [
                (len(str(c.value).encode("utf-8")) // 110) + 1
                for c in row
                if keys[c.column - 1] in ("note", "inputs_and_expected", "failure_message")
                and c.value
            ]
        )
        wrapped = any(
            keys[c.column - 1] in ("note", "inputs_and_expected", "failure_message") and c.value
            for c in row
        )
        sh.row_dimensions[row[0].row].height = min(120, max(36 if wrapped else 18, lines * 15))


def export_workbook(destination, notes, tables, sources):
    """回读工作簿，检查行列数和数值精度。"""
    wb = Workbook()
    wb.remove(wb.active)
    table(wb, "说明", [{"item": k, "note": v} for k, v in notes])
    for name, rows in tables.items():
        table(wb, name, rows)
    table(wb, "字段说明", [{"field": k, "note": v} for k, v in GUIDE.items()])
    table(wb, "来源文件", sources)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)
    saved = load_workbook(destination, read_only=True, data_only=False)
    for sh in wb:
        actual = saved[sh.title]
        assert (sh.max_row, sh.max_column) == (actual.max_row, actual.max_column)
        for a, b in zip(sh.iter_rows(values_only=True), actual.iter_rows(values_only=True)):
            for x, y in zip(a, b):
                if isinstance(x, float):
                    assert abs(x - y) <= 1e-14 * max(abs(x), 1e-30), (sh.title, x, y)
                else:
                    assert x == y, (sh.title, x, y)
    saved.close()
    print(
        str(destination) + ": " + ", ".join(f"{k}={len(v)}" for k, v in tables.items()), flush=True
    )


from common.load import topic_module
import numpy as np

simplex = topic_module("2d-linear-programming-simplex-methods")
from common.statistics import summarize
from threadpoolctl import threadpool_limits
from scipy.optimize import linprog


def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def schedule(config):
    """每轮随机排列各组实验的执行顺序。"""
    # 实验顺序和数据生成使用不同的随机种子
    rng = np.random.default_rng(config["order_seed"])
    jobs = []
    for topic, section, methods in [
        ("1f", "lasso", ["ista", "fista"]),
        ("2d", "simplex", ["full", "partial"]),
    ]:
        for case in config[section]["cases"]:
            for repetition in range(1, config["repetitions"] + 1):
                group = [(method, p) for p in config["processes"] for method in methods]
                for index in rng.permutation(len(group)):
                    method, processes = group[index]
                    jobs.append(
                        {
                            "topic": topic,
                            "case": case,
                            "method": method,
                            "processes": processes,
                            "repetition": repetition,
                        }
                    )
    # 两题共用随机数生成器，先生成 1f 的排列才能复现 2d 的顺序
    return [j for j in jobs if j["topic"] == "2d"]


def verify_lp(A, b, c, x, result, reference):
    """检查解是否有限，对已收敛的解再核对可行性和目标值。"""
    primal = max(
        float(np.max(np.abs(A @ x - b))) / max(1.0, float(np.max(np.abs(b)))),
        max(0.0, -float(np.min(x))) / max(1.0, float(np.max(np.abs(x)))),
    )
    error = abs(float(c @ x) - reference) / max(1.0, abs(reference))
    claimed = result["status"] == "converged"
    return {
        "passed": bool(
            np.all(np.isfinite(x))
            and (not claimed or max(primal, error) <= 10 * result["tolerance"])
        ),
        "reference_relative_error": error,
        "primal_residual": primal,
    }


def rerun(destination, config):
    """按原配置重新求解，结果另存到新目录。"""
    destination.mkdir(parents=True, exist_ok=False)
    run_dir = destination / "runs"
    run_dir.mkdir()
    jobs = schedule(config)
    metadata = {"config": config, "schedule": jobs, "instances": {}}
    started = time.perf_counter()
    last_key = None
    with threadpool_limits(limits=1):
        for job in jobs:
            run_id = "{topic}-{case}-{method}-p{processes}-r{repetition}".format(**job)
            if time.perf_counter() - started >= config["wall_budget_seconds"]:
                print("Session wall budget reached; completed runs preserved.", flush=True)
                break
            topic, case = job["topic"], job["case"]
            key = topic + "-" + case
            if key != last_key:
                # 同一规模共用一个实例，生成数据和计算参考解的时间不计入求解时间
                prepared = None
                prep_start = time.perf_counter()
                m, n = config["simplex"]["cases"][case]
                prepared = simplex.make_problem(
                    m,
                    n,
                    seed=config["data_seed"],
                    entries_per_column=config["simplex"]["entries_per_column"],
                )
                A, b, c, basis = prepared
                # HiGHS 只提供参考目标值
                reference = linprog(
                    c, A_eq=A, b_eq=b, method="highs-ds", options={"time_limit": 15}
                )
                if not reference.success:
                    raise RuntimeError(reference.message)
                instance = {
                    "m": m,
                    "n_decisions": n,
                    "n_standard": A.shape[1],
                    "nnz": A.nnz,
                    "reference_objective": float(reference.fun),
                }
                instance["preparation_reference_seconds"] = time.perf_counter() - prep_start
                metadata["instances"][key] = instance
                last_key = key
                save_json(destination / "metadata.json", metadata)
            invocation = time.perf_counter()
            A, b, c, basis = prepared
            options = {
                k: v
                for k, v in config["simplex"].items()
                if k not in ("cases", "entries_per_column")
            }
            x, result = simplex.solve(
                A, b, c, basis, pricing=job["method"], processes=job["processes"], **options
            )
            total = time.perf_counter() - invocation
            result.update(job)
            result["run_id"] = run_id
            result["invocation_seconds_including_teardown"] = total
            # 调用耗时包括进程退出，不含独立验证
            result["verification"] = verify_lp(A, b, c, x, result, reference.fun)
            np.savez_compressed(run_dir / (run_id + ".npz"), x=x)
            save_json(run_dir / (run_id + ".json"), result)

            if not result["verification"]["passed"]:
                raise RuntimeError("独立验证失败")
    return destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "results/synthetic-formal")
    p.add_argument("--output", type=Path)
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--rerun-dir", type=Path)
    a = p.parse_args()
    if a.rerun != bool(a.rerun_dir):
        p.error("复现时同时指定 --rerun 和 --rerun-dir")
    config = json.loads((ROOT / "experiments/synthetic.json").read_text(encoding="utf8"))
    source = rerun(a.rerun_dir, config) if a.rerun else a.source
    output = (
        a.output or (source if a.rerun else ROOT / "output/excel/2d") / "ParallelScalingTest.xlsx"
    )
    # 用 run_id 关联每次运行和对应的检查点
    records = []
    runs = []
    history = []
    sources = []
    for path in sorted((source / "runs").glob("2d-*.json")):
        raw = json.loads(path.read_text(encoding="utf8"))
        records.append(raw)
        row = flatten({k: v for k, v in raw.items() if k != "history"})
        row["source_file"] = (
            path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        )
        runs.append(row)
        ids = {k: raw[k] for k in ("run_id", "topic", "case", "method", "processes", "repetition")}
        history.extend({**ids, **flatten(h)} for h in raw["history"])
        sources.append({"source_file": row["source_file"], "sha256": digest(path)})

    if not records:
        raise ValueError("没有找到本题运行记录")
    meta = source / "metadata.json"
    metadata = json.loads(meta.read_text(encoding="utf8"))
    sources.append(
        dict(
            source_file=(
                meta.relative_to(ROOT).as_posix() if meta.is_relative_to(ROOT) else str(meta)
            ),
            sha256=digest(meta),
        )
    )
    # 以同一方法和规模下单个工作进程的达标时间中位数为基准
    # 原始残差、对偶残差和归一化间隙均不超过容差时达标
    # 全部重复均达标并通过验证后，才统计达标时间中位数
    # 总耗时先逐次加上分片准备和启动时间，再取中位数
    summary = summarize(records, metadata["config"]["repetitions"])
    fields = [
        "case",
        "method",
        "processes",
        "runs",
        "reached",
        "target_time_median",
        "speedup",
        "target_time_min",
        "target_time_max",
        "end_to_end_target_time_median",
        "target_sync_rounds_median",
        "target_numeric_payload_bytes_median",
    ]
    summary.sort(key=lambda row: tuple(row[k] for k in ["case", "method", "processes"]))
    comparison = [{k: row[k] for k in fields} for row in summary]
    export_workbook(
        output,
        [
            ("实验目的", "固定规模和方法，比较工作进程数为 1、2、4 时的达标时间、通信量和加速比。"),
            ("原始数据", "两类性能分析使用相同的运行记录。Runs 为逐次结果，History 为全部检查点。"),
            (
                "统计方法",
                "按首次达标时间统计各配置的中位数。加速比为单进程与当前配置达标时间中位数之比。",
            ),
        ],
        {"2d_Runs": runs, "2d_History": history, "Scaling": comparison},
        sources,
    )


if __name__ == "__main__":
    main()
