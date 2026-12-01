"""从既有结果绘制方法相对变化图及求解时间与总耗时哑铃图。"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_diagnostics import ROOT, PREVIEWS, collect, digest, export


WORKER_COLORS = {1: "#0072B2", 2: "#D55E00", 4: "#8E62B4"}
SOLVE, TOTAL = "#0072B2", "#8E62B4"


def change_chart(groups, summary, topic):
    """同一规模下并列展示三个工作进程数，与相同进程数的基准方法比较。"""
    lasso = topic == "1f"
    baseline, alternative = ("ista", "fista") if lasso else ("full", "partial")
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 7.2))
    figure.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.79, wspace=0.53)
    data = []
    for axis, case in zip(axes, ("small", "medium")):
        def metrics(method, workers):
            rows = groups[(topic, case, method, workers)]
            timing = next(r for r in summary if r["topic"] == topic and r["case"] == case
                          and r["method"] == method and r["processes"] == workers)
            if lasso:
                return [float(np.median([r["iteration"] for r in rows])),
                        float(np.median([(r["forward_products"] + r["transpose_products"]) / workers for r in rows])),
                        timing["target_time_median"]]
            return [float(np.median([r["priced_columns"] for r in rows])) / 1e6,
                    float(np.median([r["pivots"] for r in rows])),
                    float(np.median([r["sync_rounds"] for r in rows])), timing["target_time_median"]]

        labels = ["Iterations", "Matrix products", "Solve time (s)"] if lasso else [
            "Pricing columns (M)", "Pivots", "Communication rounds", "Solve time (s)"]
        y = np.arange(len(labels)) * 1.4
        for workers, offset in zip((1, 2, 4), (-0.29, 0, 0.29)):
            first, second = metrics(baseline, workers), metrics(alternative, workers)
            changes = [100 * (b / a - 1) for a, b in zip(first, second)]
            axis.barh(y + offset, changes, color=WORKER_COLORS[workers], height=0.24, label=f"P={workers}")
            for position, value in zip(y + offset, changes):
                # 长条内置标签，短条外置标签；颜色只编码工作进程数。
                inside = abs(value) > 30
                dx = (5 if value < 0 else -5) if inside else (-5 if value < 0 else 5)
                align = ("left" if value < 0 else "right") if inside else ("right" if value < 0 else "left")
                axis.annotate(f"{value:+.1f}%", (value, position), xytext=(dx, 0),
                              textcoords="offset points", ha=align, va="center", fontsize=10,
                              weight="bold", color="white" if inside else WORKER_COLORS[workers])
            data.append({"case": case, "processes": workers, "baseline_method": baseline,
                         "comparison_method": alternative, "metrics": labels, "baseline": first,
                         "comparison": second, "changes_percent": changes})
        axis.set_yticks(y, labels)
        axis.invert_yaxis()
        axis.set_xlim((-65, 55) if lasso else (-90, 40))
        axis.axvline(0, color="#77818B", linewidth=1)
        axis.set_xlabel("Change relative to baseline (%)")
        axis.set_title(case.capitalize() + " problem", pad=16)
        axis.grid(axis="x", color="#E2E6EA", linewidth=0.7)
        axis.set_axisbelow(True)
    figure.suptitle("FISTA relative to ISTA" if lasso else "Partial pricing relative to full pricing",
                     fontsize=16, y=0.98)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=3, frameon=False)
    figure.text(0.15, 0.075, "Baseline uses the same worker count. Negative: decrease. Positive: increase.", fontsize=10)
    figure.text(0.15, 0.035, "Based on medians of 3 repeats; differences do not establish a stable timing advantage.", fontsize=10)
    folder = "1f-proximal-gradient" if lasso else "2d-linear-programming-simplex-methods"
    return export(figure, folder, "method-relative-changes", data)


def dumbbell(summary, topic):
    """分别取各次求解时间和总耗时的中位数；连线长度不视为启动耗时中位数。"""
    lasso = topic == "1f"
    methods = ("ista", "fista") if lasso else ("full", "partial")
    names = {"ista": "ISTA", "fista": "FISTA", "full": "Full", "partial": "Partial"}
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.9))
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.20, top=0.78, wspace=0.38)
    data = []
    for axis, case in zip(axes, ("small", "medium")):
        for index, (method, workers) in enumerate((m, p) for m in methods for p in (1, 2, 4)):
            row = next(r for r in summary if r["topic"] == topic and r["case"] == case
                       and r["method"] == method and r["processes"] == workers)
            assert row["all_reached"]
            solve, total = row["target_time_median"], row["end_to_end_target_time_median"]
            axis.plot([solve, total], [index, index], color="#BDC6CE", linewidth=3, zorder=1)
            axis.scatter(solve, index, color=SOLVE, s=60, zorder=3)
            axis.scatter(total, index, color=TOTAL, marker="D", s=58, zorder=3)
            axis.annotate(f"{solve:.3f}", (solve, index), xytext=(0, 10), textcoords="offset points",
                          ha="center", fontsize=9, color=SOLVE)
            axis.annotate(f"{total:.3f}", (total, index), xytext=(0, -15), textcoords="offset points",
                          ha="center", fontsize=9, color=TOTAL)
            data.append({"case": case, "method": method, "processes": workers,
                         "solve_median_seconds": solve, "total_median_seconds": total})
        axis.set_yticks(range(6), [f"{names[m]}  P={p}" for m in methods for p in (1, 2, 4)])
        axis.set_ylim(5.8, -0.8)
        axis.set_xlim(left=0)
        axis.margins(x=0.15)
        axis.set_xlabel("Time (s)")
        axis.set_title(case.capitalize() + " problem", pad=14)
        axis.grid(axis="x", color="#E2E6EA", linewidth=0.7)
        axis.set_axisbelow(True)
    figure.suptitle(("Lasso" if lasso else "Revised simplex") + ": solve time and total time", fontsize=16, y=0.98)
    figure.legend(handles=[Line2D([], [], color=SOLVE, marker="o", linestyle="none", label="Solve time"),
                           Line2D([], [], color=TOTAL, marker="D", linestyle="none", label="Total incl. preparation/startup")],
                  loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=2, frameon=False)
    figure.text(0.12, 0.075, "Endpoints: medians of 3 repeats. Total includes shard preparation and worker startup.", fontsize=10)
    figure.text(0.12, 0.035, "Common data generation and independent verification are excluded. Connectors join the two medians.", fontsize=10)
    folder = "1f-proximal-gradient" if lasso else "2d-linear-programming-simplex-methods"
    return export(figure, folder, "solve-total-dumbbell", data)


def main():
    groups, inputs = collect()
    path = ROOT / "results/synthetic-formal/summary.json"
    inputs[path.relative_to(ROOT).as_posix()] = digest(path)
    summary = json.loads(path.read_text(encoding="utf-8"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False}):
        figures = [change_chart(groups, summary, "1f"), change_chart(groups, summary, "2d")]
        if "--relative-only" in sys.argv:
            previous = json.loads((ROOT / "experiments/comparison_figures.json").read_text(encoding="utf-8"))
            figures.extend(previous["figures"][2:])
        else:
            figures.extend([dumbbell(summary, "1f"), dumbbell(summary, "2d")])
    # 渲染最终 PDF，检查是否仍为纯矢量内容。
    sys.path.insert(0, str(ROOT / "results/tmp/pdf-tools"))
    import pymupdf
    for figure in figures:
        for name in figure["files_sha256"]:
            if name.endswith(".pdf"):
                path = ROOT / name
                with pymupdf.open(path) as doc:
                    assert len(doc) == 1 and not doc[0].get_images()
                    doc[0].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False).save(
                        PREVIEWS / f"{path.parents[1].name[:2]}-{path.stem}-pdf.png")
            else:
                assert "<image" not in (ROOT / name).read_text(encoding="utf-8")
    assert all(digest(ROOT / path) == checksum for path, checksum in inputs.items())
    (ROOT / "experiments/comparison_figures.json").write_text(json.dumps(
        {"inputs_sha256": inputs, "source_records_unchanged": True, "figures": figures},
        ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Created and rendered four comparison figures; no experiments rerun.")


if __name__ == "__main__":
    main()
