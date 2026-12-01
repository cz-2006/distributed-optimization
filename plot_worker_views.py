"""按问题规模和算法汇集全部工作进程数的收敛曲线与矩阵乘法计数。"""
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter
import numpy as np

from analyze_experiments import representative
from common.plotting import LABELS
from plot_diagnostics import ROOT, PREVIEWS, collect, digest, export


COLORS = {1: "#0072B2", 2: "#D55E00", 4: "#8E62B4"}
LINES = {1: "-", 2: "--", 4: ":"}
MARKERS = {1: "o", 2: "s", 4: "^"}


def convergence(records, metadata, topic, case):
    """每行固定一种算法，两列分别按实际求解时间和累计计算量比较。"""
    lasso = topic == "1f"
    methods = ("ista", "fista") if lasso else ("full", "partial")
    figure, axes = plt.subplots(2, 2, figsize=(12.4, 9.3))
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.84, hspace=0.52, wspace=0.28)
    data = []
    for row, method in enumerate(methods):
        plotted = []
        for index, workers in enumerate((1, 2, 4)):
            runs = [r for r in records if r["topic"] == topic and r["case"] == case
                    and r["method"] == method and r["processes"] == workers]
            assert len(runs) == 3 and all(r["verification"]["passed"] for r in runs)
            run = representative(runs)
            history = run["history"]
            tolerance, floor = run["tolerance"], run["tolerance"] / 10
            if lasso:
                raw = [r["relative_gap"] for r in history]
                work = [r["sample_gradients"] for r in history]
            else:
                reference = metadata["instances"][topic + "-" + case]["reference_objective"]
                raw = [abs(r["objective"] - reference) / max(1.0, abs(reference)) for r in history]
                work = [r["priced_columns"] + r["monitor_columns"] for r in history]
            quality = np.maximum(raw, floor)
            plotted.extend(quality)
            for axis, x in zip(axes[row], ([r["elapsed_seconds"] for r in history], np.asarray(work) / 1e6)):
                # 重合曲线不作坐标扰动，借助线型和交错标记呈现。
                axis.semilogy(x, quality, color=COLORS[workers], linestyle=LINES[workers],
                              marker=MARKERS[workers], linewidth=1.7, markersize=4,
                              markerfacecolor="white", markevery=(index, max(4, len(history) // 9)),
                              label=f"P={workers}")
            data.append({"topic": topic, "case": case, "method": method, "processes": workers,
                         "representative_run_id": run["run_id"], "display_floor": floor,
                         "recorded_points": len(history)})
        for col, axis in enumerate(axes[row]):
            axis.set_title(LABELS[method] + (" - time" if col == 0 else " - work"), pad=10)
            axis.set_ylim(max(floor / 1.5, min(plotted) / 1.5), max(plotted) * 1.5)
            axis.set_xlim(left=0)
            axis.xaxis.set_major_locator(MaxNLocator(5))
            axis.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
            axis.yaxis.set_minor_formatter(NullFormatter())
            axis.set_ylabel("Relative primal-dual gap" if lasso else "Relative objective error (HiGHS)")
            axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)
            if lasso:
                axis.axhline(tolerance, color="#777777", linestyle=":", linewidth=0.9)
        axes[row, 0].set_xlabel("Solve wall time (s)")
        axes[row, 1].set_xlabel("Sample gradients (millions)" if lasso else "Columns scanned (millions, incl. checks)")
    figure.suptitle(("Lasso" if lasso else "Revised simplex") + f": {case} problem - worker comparison", fontsize=16, y=0.985)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.94))
    figure.text(0.09, 0.065, "Each curve: actual run at median target time among 3 repeats. Coincident curves are not shifted.", fontsize=10)
    figure.text(0.09, 0.035, "Display floor: target / 10. " + ("Dotted line: target 1e-5." if lasso else
                "Stopping separately requires feasibility and gap <= 1e-7."), fontsize=10)
    folder = "1f-proximal-gradient" if lasso else "2d-linear-programming-simplex-methods"
    return export(figure, folder, f"{case}-worker-convergence", data)


def products(groups):
    """同一算法的三个进程数并列，颜色编码进程数，纹理编码乘法类型。"""
    figure, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.74, wspace=0.26)
    data = []
    for axis, case in zip(axes, ("small", "medium")):
        for method_index, method in enumerate(("ista", "fista")):
            for workers, offset in zip((1, 2, 4), (-0.26, 0, 0.26)):
                rows = groups[("1f", case, method, workers)]
                forward = float(np.median([r["forward_products"] / workers for r in rows]))
                transpose = float(np.median([r["transpose_products"] / workers for r in rows]))
                x, total = method_index + offset, forward + transpose
                axis.bar(x, forward, width=0.23, color=COLORS[workers], alpha=0.38,
                         edgecolor=COLORS[workers], linewidth=1)
                axis.bar(x, transpose, bottom=forward, width=0.23, color=COLORS[workers],
                         edgecolor="white", linewidth=0.8, hatch="///")
                axis.text(x, forward / 2, f"{forward:.0f}", ha="center", va="center", fontsize=9)
                axis.text(x, forward + transpose / 2, f"{transpose:.0f}", ha="center", va="center",
                          color="white", fontsize=9, weight="bold")
                axis.text(x, total + 18, f"{total:.0f}", ha="center", fontsize=10)
                data.append({"case": case, "method": method, "processes": workers,
                             "forward_median": forward, "transpose_median": transpose, "total": total})
        axis.set_xticks([0, 1], ["ISTA", "FISTA"])
        axis.set_xlim(-0.58, 1.58)
        axis.set_ylim(0, 1080)
        axis.set_title(case.capitalize() + " problem", pad=12)
        axis.set_ylabel("Equivalent matrix products")
        axis.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)
    figure.suptitle("Lasso: matrix products by algorithm and worker count", fontsize=16, y=0.99)
    handles = [Patch(facecolor=color, label=f"P={p}") for p, color in COLORS.items()]
    handles.extend([Patch(facecolor="#BDC6CE", label="Forward (light)"),
                    Patch(facecolor="#525F6D", edgecolor="white", hatch="///", label="Transpose (hatched)")])
    figure.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.91),
                  frameon=False, columnspacing=1.3, handletextpad=0.5)
    figure.text(0.08, 0.075, "Each algorithm group: P=1,2,4 from left to right. Segment values: median of 3 repeats.", fontsize=10)
    figure.text(0.08, 0.035, "Counts normalized by worker count and include quality checks. Numbers above bars: totals.", fontsize=10)
    return export(figure, "1f-proximal-gradient", "matrix-product-work", data)


def main():
    groups, inputs = collect()
    metadata_path = ROOT / "results/synthetic-formal/metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    inputs[metadata_path.relative_to(ROOT).as_posix()] = digest(metadata_path)
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted((ROOT / "results/synthetic-formal/runs").glob("*.json"))]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False}):
        if "--products-only" in sys.argv:
            previous = json.loads((ROOT / "experiments/worker_views.json").read_text(encoding="utf-8"))
            figures = previous["figures"][:4]
        else:
            figures = [convergence(records, metadata, topic, case)
                       for topic in ("1f", "2d") for case in ("small", "medium")]
        figures.append(products(groups))
    sys.path.insert(0, str(ROOT / "results/tmp/pdf-tools"))
    import pymupdf
    for fig in figures:
        for filename in fig["files_sha256"]:
            path = ROOT / filename
            if path.suffix == ".pdf":
                with pymupdf.open(path) as pdf:
                    assert len(pdf) == 1 and not pdf[0].get_images()
                    pdf[0].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False).save(
                        PREVIEWS / f"{path.parents[1].name[:2]}-{path.stem}-pdf.png")
            else:
                assert "<image" not in path.read_text(encoding="utf-8")
    assert all(digest(ROOT / path) == checksum for path, checksum in inputs.items())
    (ROOT / "experiments/worker_views.json").write_text(json.dumps(
        {"inputs_sha256": inputs, "source_records_unchanged": True, "figures": figures},
        indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # 柱状图沿用原文件名，更新其当前来源记录；旧版内容可由 Git 历史追溯。
    audit_path = ROOT / "experiments/diagnostic_figures.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["figures"][0] = dict(figures[-1], script="plot_worker_views.py")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Updated all convergence and matrix-product figures to include P=1,2,4; no experiments rerun.")


if __name__ == "__main__":
    main()
