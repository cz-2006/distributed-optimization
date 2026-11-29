"""试跑矢量图：按进程数分页比较两方法，保留原始波动，不做平滑。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter, MaxNLocator
import numpy as np


STYLES = [
    {"color": "#0072B2", "linestyle": "-", "marker": "o"},
    {"color": "#D55E00", "linestyle": "--", "marker": "D"},
]
LABELS = {"ista": "ISTA", "fista": "FISTA", "full": "Full pricing", "partial": "Partial pricing"}


def plot_results(output, records, previews=False):
    """读取试跑记录输出多页 PDF；PNG 仅用于本地排版检查。"""
    output = Path(output)
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight"}):
        for topic, name, methods in [("1f", "Lasso", ["ista", "fista"]),
                                     ("2d", "Revised simplex", ["full", "partial"])]:
            runs = [r for r in records if r["topic"] == topic]
            if not runs:
                continue
            process_counts = sorted({r["processes"] for r in runs})
            tolerance = runs[0]["tolerance"]
            metric = "relative_gap" if topic == "1f" else "quality"
            ylabel = "Relative primal-dual gap" if topic == "1f" else "Max normalized KKT residual"
            with PdfPages(output / f"{topic}_pilot.pdf") as pdf:
                for processes in process_counts:
                    selected = [r for r in runs if r["processes"] == processes]
                    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), sharey=True)
                    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.78, wspace=0.20)
                    # 对数轴不能表示零；只在绘图副本中设下限，原始结果不变。
                    floor = tolerance / 10
                    values = np.concatenate([[row[metric] for row in run["history"]] for run in selected])
                    displayed = np.maximum(values, floor)
                    lower, upper = float(displayed.min()) / 1.5, float(displayed.max()) * 1.5
                    upper = max(upper, lower * 3)
                    handles = []
                    # 每页固定一个 P，仅保留两条方法曲线，以颜色、线型和标记共同区分。
                    for method, style in zip(methods, STYLES):
                        for run in [r for r in selected if r["method"] == method]:
                            history = run["history"]
                            quality = np.maximum([row[metric] for row in history], floor)
                            work = ([row["sample_gradients"] for row in history] if topic == "1f" else
                                    [row["priced_columns"] + row["monitor_columns"] for row in history])
                            for axis, x in zip(axes, [[row["elapsed_seconds"] for row in history],
                                                     np.asarray(work) / 1e6]):
                                line, = axis.semilogy(x, quality, label=LABELS[method], **style,
                                                      linewidth=1.3 if topic == "2d" else 1.8,
                                                      markersize=4, markerfacecolor="white",
                                                      markevery=max(1, len(history) // 10))
                                if axis is axes[0]:
                                    handles.append(line)
                    for axis in axes:
                        axis.set_ylim(lower, upper)
                        axis.set_xlim(left=0)
                        axis.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
                        axis.yaxis.set_minor_formatter(NullFormatter())
                        axis.xaxis.set_major_locator(MaxNLocator(5))
                        axis.grid(axis="y", which="major", color="#D8D8D8", linewidth=0.7)
                        axis.tick_params(which="minor", length=2)
                        if lower <= tolerance <= upper:
                            axis.axhline(tolerance, color="#666666", linestyle=":", linewidth=1)
                    axes[0].set_ylabel(ylabel)
                    axes[0].set_xlabel("Solve wall time (s)")
                    axes[1].set_xlabel("Sample gradients (millions)" if topic == "1f" else
                                       "Columns priced (millions, incl. checks)")
                    figure.suptitle(f"{name} — P={processes}", y=0.98, fontsize=16)
                    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.92),
                                  ncol=2, frameon=False, columnspacing=3)
                    target_note = f"Target: {tolerance:.0e}"
                    # 尚未接近目标时，不用遥远的目标线压缩实际变化范围。
                    if tolerance < lower:
                        target_note += " (below displayed range)"
                    elif tolerance <= upper:
                        target_note += " (dotted line)"
                    below = int(np.sum(values < floor))
                    if below:
                        target_note += f"; {below} values below {floor:.0e} shown at that floor"
                    figure.text(0.09, 0.085, target_note + ".", fontsize=10)
                    figure.text(0.09, 0.04,
                                "Single-run pilot. All recorded points connected; no smoothing. P excludes coordinator.",
                                fontsize=10, color="#444444")
                    pdf.savefig(figure)
                    if previews:
                        figure.savefig(output / f"{topic}_pilot_P{processes}.preview.png", dpi=120)
                    plt.close(figure)
                # 时间汇总单独成页，避免与收敛曲线挤在同一小面板。
                figure, axis = plt.subplots(figsize=(8.5, 5.6))
                figure.subplots_adjust(left=0.13, right=0.97, bottom=0.24, top=0.80)
                all_missed = all(r["time_to_target_seconds"] is None for r in runs)
                positions = np.arange(len(process_counts), dtype=float)
                for index, (method, style) in enumerate(zip(methods, STYLES)):
                    for run in [r for r in runs if r["method"] == method]:
                        position = positions[process_counts.index(run["processes"])] + (index - 0.5) * 0.34
                        missed = run["time_to_target_seconds"] is None
                        # 未达标只能画停止时间，用斜线填充明确区分，不能替代达标时间。
                        seconds = run["solve_seconds"] if missed else run["time_to_target_seconds"]
                        axis.bar(position, seconds, width=0.31, color=style["color"],
                                 edgecolor="white", hatch="///" if missed else None)
                        axis.annotate(f"{seconds:.2f}", (position, seconds), xytext=(0, 5),
                                      textcoords="offset points", ha="center", fontsize=10)
                axis.set_xticks(positions, [str(p) for p in process_counts])
                axis.set_xlabel("Worker processes (plus one coordinator)")
                axis.set_ylabel("Stop time (s)" if all_missed else "Time to target / stop time (s)")
                axis.set_ylim(bottom=0, top=axis.get_ylim()[1] * 1.15)
                axis.grid(axis="y", color="#D8D8D8", linewidth=0.7)
                axis.set_axisbelow(True)
                figure.suptitle(f"{name} — " + ("no runs reached target" if all_missed else "recorded times"),
                               fontsize=15, y=0.97)
                handles = [Patch(facecolor=style["color"], label=LABELS[method])
                           for method, style in zip(methods, STYLES)]
                figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.92),
                              ncol=2, frameon=False)
                figure.text(0.13, 0.09, "Hatched bars: target not reached; height is stopping time, not time to target.",
                            fontsize=9)
                figure.text(0.13, 0.045, "Single observation per configuration; initialization excluded.",
                            fontsize=10, color="#444444")
                pdf.savefig(figure)
                if previews:
                    figure.savefig(output / f"{topic}_pilot_times.preview.png", dpi=120)
                plt.close(figure)
