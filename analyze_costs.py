"""从首次达标记录计算单步成本、时间组成及并行效率，不运行求解器。"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from common.statistics import target_row


ROOT = Path(__file__).resolve().parent


def main():
    groups, checks, observations = defaultdict(list), {}, []
    for path in sorted((ROOT / "results/synthetic-formal/runs").glob("*.json")):
        checks[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        run = json.loads(path.read_text(encoding="utf-8"))
        r = target_row(run)
        assert r is not None and run["verification"]["passed"]
        topic, case, method, p = (run[k] for k in ("topic", "case", "method", "processes"))
        steps = r["iteration" if topic == "1f" else "pivots"]
        t, c, wall = r["elapsed_seconds"], r["worker_compute_seconds_max_sum"], r["round_wall_seconds"]
        assert steps > 0 and 0 <= c <= wall <= t
        d = {"run_id": run["run_id"], "topic": topic, "case": case, "method": method, "processes": p,
             "steps": steps, "time": t, "total_time": t + run["setup_before_solve_seconds"],
             "setup": run["setup_before_solve_seconds"], "worker_compute": c, "round_wall": wall,
             "worker_fraction": c / t, "rounds": r["sync_rounds"],
             "rounds_per_step": r["sync_rounds"] / steps, "time_per_step_ms": 1000 * t / steps,
             "payload_mib": r["numeric_payload_bytes"] / 2**20}
        if topic == "1f":
            products = (r["forward_products"] + r["transpose_products"]) / p
            d.update(products=products, products_per_step=products / steps,
                     forward=r["forward_products"] / p, transpose=r["transpose_products"] / p,
                     backtracks=r["backtracks"])
        else:
            columns = r["priced_columns"] + r["monitor_columns"]
            d.update(pricing_columns=r["priced_columns"], check_columns=r["monitor_columns"], total_columns=columns,
                     columns_per_step=columns / steps, pricing_columns_per_step=r["priced_columns"] / steps,
                     check_columns_per_step=r["monitor_columns"] / steps,
                     check_scan_fraction=r["monitor_columns"] / columns,
                     pricing=r["pricing_seconds"], basis=r["basis_seconds"], checks=r["monitor_seconds"],
                     pricing_ms_per_step=1000 * r["pricing_seconds"] / steps,
                     basis_ms_per_step=1000 * r["basis_seconds"] / steps,
                     checks_ms_per_step=1000 * r["monitor_seconds"] / steps,
                     basis_fraction=r["basis_seconds"] / t,
                     lu_count=r["lu_factorizations"], basis_solves=r["basis_solves"],
                     pricing_rounds=r["pricing_rounds"], check_rounds=r["monitor_rounds"])
            assert r["lu_factorizations"] == steps + 1
            assert r["basis_solves"] == 3 * steps + 2
            assert r["pricing_rounds"] + r["monitor_rounds"] == r["sync_rounds"]
        groups[(topic, case, method, p)].append(d)
        observations.append(d)
    summaries = []
    for (topic, case, method, p), rows in sorted(groups.items()):
        assert len(rows) == 3 and len({r["steps"] for r in rows}) == 1
        result = {"topic": topic, "case": case, "method": method, "processes": p}
        for key, value in rows[0].items():
            if isinstance(value, (int, float)) and key != "processes":
                result[key] = float(np.median([row[key] for row in rows]))
        # 保存与现有收敛图相同的真实代表运行，用于核验时间分解。
        chosen = sorted(rows, key=lambda r: (r["time"], r["run_id"]))[1]
        result["representative_run"] = chosen
        summaries.append(result)
    lookup = {(r["topic"], r["case"], r["method"], r["processes"]): r for r in summaries}
    for row in summaries:
        base = lookup[(row["topic"], row["case"], row["method"], 1)]
        row["speedup"] = base["time"] / row["time"]
        row["efficiency"] = row["speedup"] / row["processes"]
        row["total_speedup"] = base["total_time"] / row["total_time"]
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum
               for name, checksum in checks.items())
    artifact = {"definition": "First verified target row; ratios calculated per run, then median of 3 repeats; initial work included",
                "timing_note": "Only recorded phase timings are used; worker computation is contained within round wall time; no pure communication or pure LU timing is inferred",
                "inputs_sha256": checks, "summaries": summaries, "per_run": observations}
    (ROOT / "experiments/derived_costs.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in summaries:
        selected = ("steps", "products_per_step", "rounds_per_step", "time_per_step_ms", "worker_compute",
                    "round_wall", "setup", "efficiency", "columns_per_step",
                    "pricing_columns_per_step", "pricing_ms_per_step", "basis_ms_per_step",
                    "checks_ms_per_step", "check_scan_fraction", "basis_fraction", "total_speedup")
        print(row["topic"], row["case"], row["method"], row["processes"],
              {k: round(row[k], 6) for k in selected if k in row})


if __name__ == "__main__":
    main()
