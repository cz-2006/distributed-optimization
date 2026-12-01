"""从既有正式实验记录绘制诊断图，不调用求解器或修改原始结果。"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from common.statistics import target_row


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "synthetic-formal"
PREVIEWS = ROOT / "results" / "tmp" / "diagnostic-preview"
COLORS = {"ista": "#0072B2", "fista": "#D55E00",
          "full": "#0072B2", "partial": "#D55E00"}
WORKER_COLORS = {1: "#0072B2", 2: "#D55E00", 4: "#8E62B4"}


def digest(path):
    """记录输入和图文件的字节哈希，便于核对图中数据来源。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    """仅取各次运行首次达标的记录，按配置计算三次重复的中位数。"""
    groups, inputs = defaultdict(list), {}
    for path in sorted((RESULTS / "runs").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        row = target_row(run)
        if row is None or not run["verification"]["passed"]:
            raise ValueError(f"Unverified or unreached run: {path.name}")
        groups[(run["topic"], run["case"], run["method"], run["processes"])].append(row)
        inputs[path.relative_to(ROOT).as_posix()] = digest(path)
    assert len(groups) == 24 and all(len(rows) == 3 for rows in groups.values())
    return groups, inputs


def export(figure, folder, stem, data):
    """输出同源的矢量 PDF、SVG 及仅供排版检查的 PNG。"""
    output = ROOT / folder / "figures"
    output.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    files = {}
    for suffix in ("pdf", "svg"):
        path = output / f"{stem}.{suffix}"
        figure.savefig(path, bbox_inches="tight", facecolor="white")
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    figure.savefig(PREVIEWS / f"{stem}.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    return {"files_sha256": files, "data": data}


def lasso_work(groups):
    """沿用最新的全工作进程数布局，避免重新绘图时恢复旧版 P=2 图形。"""
    from plot_worker_views import products
    return products(groups)


def simplex_tradeoff(groups):
    """按规模展示算法定价扫描列数和换基次数；重合点合并标注而不人为抖动。"""
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 5.3))
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.77, wspace=0.28)
    data = []
    for axis, case, title in zip(axes, ("small", "medium"),
                                 ("Small: m=50, n=1,000", "Medium: m=100, n=5,000")):
        points = defaultdict(list)
        for method in ("full", "partial"):
            for processes in (1, 2, 4):
                rows = groups[("2d", case, method, processes)]
                scans = float(np.median([r["priced_columns"] for r in rows]))
                pivots = float(np.median([r["pivots"] for r in rows]))
                points[(method, scans, pivots)].append(processes)
                data.append({"case": case, "method": method, "processes": processes,
                             "pricing_columns_median": scans, "pivots_median": pivots})
        for (method, scans, pivots), workers in points.items():
            if method == "full":
                # 坐标重合时以不同大小的空心菱形显示全部颜色，不扰动数据位置。
                for workers_count in sorted(workers, reverse=True):
                    axis.scatter(scans / 1e6, pivots, s={1: 65, 2: 175, 4: 340}[workers_count],
                                 facecolors="none", edgecolors=WORKER_COLORS[workers_count],
                                 marker="D", linewidths=1.6, zorder=3)
            else:
                axis.scatter(scans / 1e6, pivots, s=110, c=WORKER_COLORS[workers[0]], marker="o",
                             edgecolors="white", linewidths=1, zorder=3)
            label = "P=" + ",".join(map(str, workers))
            axis.annotate(label, (scans / 1e6, pivots), xytext=(8, 10),
                          textcoords="offset points", fontsize=11,
                          color="#46515C" if method == "full" else WORKER_COLORS[workers[0]])
        axis.set_xlim(0, 0.44 if case == "small" else 11)
        axis.set_ylim((300, 510) if case == "small" else (1400, 2200))
        axis.set_title(title, pad=12)
        axis.set_xlabel("Pricing columns scanned (millions)")
        axis.set_ylabel("Pivots to target")
        axis.xaxis.set_major_locator(MaxNLocator(5))
        axis.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        axis.grid(color="#E2E6EA", linewidth=0.8)
        axis.set_axisbelow(True)
    figure.suptitle("Revised simplex: pricing work and pivot count", fontsize=16, y=0.99)
    handles = [Line2D([], [], color=color, marker="o", linestyle="none", label=f"P={workers}")
               for workers, color in WORKER_COLORS.items()]
    handles.extend([Line2D([], [], color="#46515C", marker="D", markerfacecolor="none",
                           linestyle="none", label="Full pricing"),
                    Line2D([], [], color="#46515C", marker="o", linestyle="none", label="Partial pricing")])
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=5, frameon=False,
                  columnspacing=1.4, handletextpad=0.4)
    figure.text(0.08, 0.08, "Points: medians of 3 repeats. Extra quality-check scans are excluded from the horizontal axis.",
                fontsize=10, color="#46515C")
    figure.text(0.08, 0.035, "Full-pricing points coincide: nested open diamonds show all worker counts without moving the data.",
                fontsize=10, color="#46515C")
    return export(figure, "2d-linear-programming-simplex-methods", "pricing-pivot-tradeoff", data)


def main():
    groups, inputs = collect()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12, "pdf.fonttype": 42,
                         "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False}):
        if "--simplex-only" in sys.argv:
            previous = json.loads((ROOT / "experiments/diagnostic_figures.json").read_text(encoding="utf-8"))
            figures = [previous["figures"][0], simplex_tradeoff(groups)]
        else:
            figures = [lasso_work(groups), simplex_tradeoff(groups)]
    # 核对图形生成过程没有修改既有原始记录。
    assert all(digest(ROOT / path) == checksum for path, checksum in inputs.items())
    audit = {"script": "plot_diagnostics.py", "inputs_sha256": inputs,
             "source_records_unchanged": True, "figures": figures}
    (ROOT / "experiments" / "diagnostic_figures.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if "--render-pdf" in sys.argv:
        sys.path.insert(0, str(ROOT / "results/tmp/pdf-tools"))
        import pymupdf
        path = ROOT / "2d-linear-programming-simplex-methods/figures/pricing-pivot-tradeoff.pdf"
        with pymupdf.open(path) as pdf:
            assert len(pdf) == 1 and not pdf[0].get_images()
            pdf[0].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False).save(
                PREVIEWS / "pricing-pivot-tradeoff-pdf.png")
    print("Created two diagnostic figures in vector PDF and SVG formats.")


if __name__ == "__main__":
    main()
