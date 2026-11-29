"""按首次观测到的达标证书汇总重复实验；未达标运行不冒充达标样本。"""
from collections import defaultdict

import numpy as np


def target_row(run):
    """在原始记录顺序中取首个达标点；即使后续非单调，也不改写首次时间。"""
    metric = "relative_gap" if run["topic"] == "1f" else "quality"
    return next((row for row in run["history"] if row[metric] <= run["tolerance"]), None)


def spread(values, prefix):
    """输出中位数与最小—最大范围；范围描述重复波动，不是置信区间。"""
    if not values:
        return {prefix + suffix: None for suffix in ("_median", "_min", "_max")}
    return {prefix + "_median": float(np.median(values)),
            prefix + "_min": float(min(values)), prefix + "_max": float(max(values))}


def summarize(records, repetitions):
    """按选题、规模、方法和进程数分组，生成达标时间/工作量/通信汇总。"""
    groups = defaultdict(list)
    for run in records:
        groups[(run["topic"], run["case"], run["method"], run["processes"])].append(run)
    output = []
    for (topic, case, method, processes), runs in sorted(groups.items()):
        targets = [target_row(run) for run in runs]
        successful = [(run, row) for run, row in zip(runs, targets)
                      if row is not None and run["verification"]["passed"]]
        complete = len(successful) == repetitions and len(runs) == repetitions
        row = {"topic": topic, "case": case, "method": method, "processes": processes,
               "runs": len(runs), "reached": len(successful), "expected_repetitions": repetitions,
               "all_reached": complete, "target_time_median": None,
               "target_time_min": None, "target_time_max": None, "speedup": None}
        # 只有全部计划重复均达标且通过验证，才报告该配置的达标中位数。
        if complete:
            row.update(spread([r["elapsed_seconds"] for _, r in successful], "target_time"))
            # 每次先加上自身的初始化时间再取中位数，不能直接相加两个中位数。
            row.update(spread([r["elapsed_seconds"] + run["setup_before_solve_seconds"]
                               for run, r in successful], "end_to_end_target_time"))
            for field in ("sync_rounds", "numeric_payload_bytes"):
                row["target_" + field + "_median"] = float(np.median([r[field] for _, r in successful]))
            if topic == "1f":
                row["target_work_median"] = float(np.median([r["sample_gradients"] for _, r in successful]))
                row["iterations_median"] = float(np.median([r["iteration"] for _, r in successful]))
                row["backtracks_median"] = float(np.median([r["backtracks"] for _, r in successful]))
            else:
                # LP 的额外完整质量检查也消耗扫描工作，不能从总量中隐藏。
                row["target_work_median"] = float(np.median(
                    [r["priced_columns"] + r["monitor_columns"] for _, r in successful]))
                for key in ("pivots", "priced_columns", "monitor_columns", "priced_nonzeros",
                            "degenerate_pivots", "basis_solves", "basis_seconds", "pricing_seconds",
                            "monitor_seconds"):
                    row[key + "_median"] = float(np.median([r[key] for _, r in successful]))
        # 所有运行都有停止时间，即使没有可靠的达标时间，也保留这项记录。
        row.update(spread([r["solve_seconds"] for r in runs], "stop_time"))
        row["sampled_peak_rss_bytes_max"] = max(r["sampled_peak_rss_bytes"] for r in runs)
        output.append(row)
    lookup = {(r["topic"], r["case"], r["method"], r["processes"]): r for r in output}
    for row in output:
        # 基线必须是同一方法、同一实例的 P=1；不混用另一种算法的串行时间。
        baseline = lookup.get((row["topic"], row["case"], row["method"], 1))
        if row["all_reached"] and baseline and baseline["all_reached"]:
            row["speedup"] = baseline["target_time_median"] / row["target_time_median"]
    return output
