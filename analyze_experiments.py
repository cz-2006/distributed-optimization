"""从完成的实验记录生成表格、结果解读和矢量图，不重新运行任何求解器。"""
import argparse
import json
from pathlib import Path

import matplotlib
# 使用无窗口后端，PDF 为正式输出，PNG 仅供本地排版预览。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
import numpy as np

from common.plotting import LABELS, STYLES
from common.statistics import summarize, target_row


def representative(runs):
    """按达标/停止时间排序取居中那次真实轨迹，不逐点拼出不存在的平均曲线。"""
    ordered = sorted(runs, key=lambda r: (r["time_to_target_seconds"]
                                         if r["time_to_target_seconds"] is not None else r["solve_seconds"],
                                         r["run_id"]))
    return ordered[len(ordered) // 2]


def save_page(pdf, figure, output, stem, previews):
    """将同一图形写入矢量 PDF，可选输出位图预览后释放内存。"""
    pdf.savefig(figure)
    if previews:
        figure.savefig(output / (stem + ".preview.png"), dpi=120, bbox_inches="tight")
    plt.close(figure)


def plot(output, records, summary, metadata, previews):
    """每题每档按 P 分页显示两方法，再单列重复计时范围和加速比。"""
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight"}):
        for topic, name, methods in [("1f", "Lasso", ["ista", "fista"]),
                                     ("2d", "Revised simplex", ["full", "partial"])]:
            with PdfPages(output / f"{topic}_results.pdf") as pdf:
                for case in ("small", "medium"):
                    selected = [r for r in records if r["topic"] == topic and r["case"] == case]
                    if not selected:
                        continue
                    for processes in (1, 2, 4):
                        figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), sharey=True)
                        figure.subplots_adjust(left=0.09, right=0.98, bottom=0.25, top=0.80, wspace=0.20)
                        handles, plotted = [], []
                        tolerance = selected[0]["tolerance"]
                        floor = tolerance / 10
                        for method, style in zip(methods, STYLES):
                            runs = [r for r in selected if r["method"] == method and r["processes"] == processes]
                            if not runs:
                                continue
                            chosen = representative(runs)
                            history = chosen["history"]
                            if topic == "1f":
                                raw = [r["relative_gap"] for r in history]
                                work = [r["sample_gradients"] for r in history]
                            else:
                                # LP 的图展示相对独立参考目标的误差，停止仍检查可行性。
                                reference = metadata["instances"][topic + "-" + case]["reference_objective"]
                                raw = [abs(r["objective"] - reference) / max(1.0, abs(reference)) for r in history]
                                work = [r["priced_columns"] + r["monitor_columns"] for r in history]
                            # 对数图在显示副本上设下限；完整数值保留在原始 JSON 中。
                            quality = np.maximum(raw, floor)
                            plotted.extend(quality)
                            for axis, x in zip(axes, [[r["elapsed_seconds"] for r in history], np.asarray(work) / 1e6]):
                                line, = axis.semilogy(x, quality, **style, linewidth=1.6,
                                                      markersize=4, markerfacecolor="white",
                                                      markevery=max(1, len(history) // 10), label=LABELS[method])
                                if axis is axes[0]:
                                    handles.append(line)
                        for axis in axes:
                            axis.set_ylim(max(floor / 1.5, min(plotted) / 1.5), max(plotted) * 1.5)
                            axis.set_xlim(left=0)
                            axis.xaxis.set_major_locator(MaxNLocator(5))
                            axis.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
                            axis.yaxis.set_minor_formatter(NullFormatter())
                            axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)
                            if topic == "1f":
                                axis.axhline(tolerance, color="#666666", linestyle=":", linewidth=1)
                        axes[0].set_ylabel("Relative primal-dual gap" if topic == "1f" else "Relative objective error (HiGHS)")
                        axes[0].set_xlabel("Solve wall time (s)")
                        axes[1].set_xlabel("Sample gradients (millions)" if topic == "1f" else "Columns priced (millions, incl. checks)")
                        figure.suptitle(f"{name} — {case}, P={processes}", y=0.98, fontsize=16)
                        figure.legend(handles=handles, ncol=2, frameon=False, loc="upper center",
                                      bbox_to_anchor=(0.5, 0.93), columnspacing=3)
                        figure.text(0.09, 0.115, "Actual run at median target time; all its recorded points connected, no smoothing.", fontsize=10)
                        figure.text(0.09, 0.075, f"Display floor: {floor:.0e}; smaller values are shown at the floor.", fontsize=10)
                        note = (f"Dotted line: target {tolerance:.0e}." if topic == "1f" else
                                "Stopping separately requires primal feasibility, dual feasibility and gap <= 1e-7.")
                        figure.text(0.09, 0.035, note, fontsize=10, color="#444444")
                        save_page(pdf, figure, output, f"{topic}_{case}_p{processes}", previews)
                    # 时间波动与加速比另成一页，避免曲线和图例密集堆叠。
                    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.7))
                    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.80, wspace=0.25)
                    for method, style in zip(methods, STYLES):
                        rows = sorted([r for r in summary if r["topic"] == topic and r["case"] == case
                                       and r["method"] == method and r["all_reached"]], key=lambda r: r["processes"])
                        if not rows:
                            continue
                        x = [r["processes"] for r in rows]
                        times = np.asarray([r["target_time_median"] for r in rows])
                        error = [times - [r["target_time_min"] for r in rows],
                                 np.asarray([r["target_time_max"] for r in rows]) - times]
                        # 误差条表示三次观测的范围，不是估计出的置信区间。
                        axes[0].errorbar(x, times, yerr=error, **style, markersize=6, capsize=4,
                                         linewidth=1.8, label=LABELS[method])
                        valid = [r for r in rows if r["speedup"] is not None]
                        axes[1].plot([r["processes"] for r in valid], [r["speedup"] for r in valid],
                                     **style, markersize=6, linewidth=1.8, label=LABELS[method])
                    for axis in axes:
                        axis.set_xticks([1, 2, 4])
                        axis.set_xlabel("Worker processes (plus coordinator)")
                        axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)
                    axes[0].set_ylabel("Time to target (s)")
                    axes[0].set_ylim(bottom=0)
                    axes[1].set_ylabel("Speedup: median T1 / median TP")
                    axes[1].axhline(1.0, color="#777777", linewidth=1, linestyle=":")
                    figure.suptitle(f"{name} — {case}: repeated timings", fontsize=16, y=0.98)
                    handles, labels = axes[0].get_legend_handles_labels()
                    figure.legend(handles, labels, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93))
                    figure.text(0.08, 0.085, "Points: median of 3 repeats. Error bars: minimum to maximum, not confidence intervals.", fontsize=10)
                    figure.text(0.08, 0.04, "Only configurations with all 3 runs verified and at target enter these curves.", fontsize=10)
                    save_page(pdf, figure, output, f"{topic}_{case}_scaling", previews)


def number(value, digits=3):
    """缺失统计量显示为破折号，避免读者将其误认成零。"""
    return "—" if value is None else f"{value:.{digits}f}"


def report(output, summary, records, metadata):
    """生成紧凑 Markdown 报告，统一说明计量口径、实际结果及结论边界。"""
    lines = ["# 合成数据正式实验", "",
             "本报告使用两档固定合成实例，每配置重复计时 3 次；仅小档与中档，没有运行大档。",
             "同实例使用相同初始点/基和统一容差，P=1、2、4，另有一个协调进程。每个进程 BLAS 单线程，spawn 多进程；实验任务串行执行，不与正确性测试并发。",
             "", "## 配置与计量", "",
             "Lasso：(n,d)=(5,000,500)、(20,000,1,000)，列相关参数 0.8，30 个真实非零系数，噪声标准差 0.1，λ=0.05λ_max。LP：(m,n)=(50,1,000)、(100,5,000)，每原始变量消耗 5 种资源，以松弛变量为初始基。数据种子 7；每轮重复内随机交错两方法及进程数，顺序种子 19。",
             "Lasso 以可行对偶证书的归一化间隙 <=1e-5 达标；LP 同时要求原始可行性、对偶可行性和归一化间隙 <=1e-7。LP 另与独立 HiGHS 解的目标值核对。",
             "Lasso 每配置最多 30 秒或 3,000 轮，LP 最多 20 秒或 6,000 个 pivot，按迭代边界检查预算。每批墙钟预算 20 分钟，保存已完成运行。",
             "表中时间为首次记录到达标的求解墙钟时间，中位数 [最小,最大]；包括通信、质量监测和内存采样，排除数据生成、分片准备/启动、最终外部验证及退出收尾。端到端时间列另加入分片准备与进程启动，不包含公共数据生成和 HiGHS 参考解计算，其耗时保存在 metadata.json。",
             "通信为双向数值载荷，不含 pickle/协议头和初始分片，不是实测网络字节。RSS 为协调与工作进程的离散采样总和，可能重复计入共享页，不能当作物理内存峰值。", ""]
    for topic, title in [("1f", "1f：ISTA 与 FISTA"), ("2d", "2d：完整与部分定价")]:
        lines.extend(["## " + title, "",
                      "| 规模 | 方法 | P | 达标次数 | 达标时间（秒） | 加速比 | 含启动的达标时间（秒） |",
                      "| --- | --- | ---: | ---: | --- | ---: | ---: |"])
        for row in [r for r in summary if r["topic"] == topic]:
            # 仅全部重复均通过时显示达标区间，失败不能被成功样本平均掉。
            interval = (f'{row["target_time_median"]:.3f} [{row["target_time_min"]:.3f}, {row["target_time_max"]:.3f}]'
                        if row["all_reached"] else "未全部达标")
            lines.append(f'| {row["case"]} | {LABELS[row["method"]]} | {row["processes"]} | {row["reached"]}/{row["expected_repetitions"]} | {interval} | {number(row["speedup"],2)} | {number(row.get("end_to_end_target_time_median"))} |')
        lines.extend(["", "达标计算量和通信量（展示 P=2 的 3 次中位数，其余 P 见汇总 CSV）：", "",
                      "| 规模 | 方法 | P | 计算量 | 同步轮数 | 数值载荷 MiB | 诊断指标 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | --- |"])
        for row in [r for r in summary if r["topic"] == topic and r["processes"] == 2]:
            if not row["all_reached"]:
                continue
            diag = (f'{row["iterations_median"]:.0f} 轮；回溯 {row["backtracks_median"]:.0f} 次' if topic == "1f" else
                    f'{row["pivots_median"]:.0f} pivot；基计算 {row["basis_seconds_median"]:.3f}s，定价 {row["pricing_seconds_median"]:.3f}s')
            lines.append(f'| {row["case"]} | {LABELS[row["method"]]} | {row["processes"]} | {row["target_work_median"]:.0f} | {row["target_sync_rounds_median"]:.0f} | {row["target_numeric_payload_bytes_median"]/2**20:.2f} | {diag} |')
        lines.append("\n计算量：Lasso 为样本梯度次数（含回溯/监测）；该计数不包含只计算候选损失的前向乘法，前向/转置乘法次数另保存在原始记录中。LP 为实际扫描非基列数（算法定价与监测均计入，原始记录另行拆分）。\n")
    lines.extend(["## 结果解读", ""])
    lookup = {(r["topic"], r["case"], r["method"], r["processes"]): r for r in summary}
    for case in ("small", "medium"):
        ista, fista = (lookup.get(("1f", case, method, 2)) for method in ("ista", "fista"))
        if ista and fista and ista["all_reached"] and fista["all_reached"]:
            passes = {}
            for method in ("ista", "fista"):
                points = [target_row(r) for r in records if r["topic"] == "1f" and r["case"] == case
                          and r["processes"] == 2 and r["method"] == method]
                # 此处专看 P=2，局部乘法总次数除以 2 得到全数据等效次数。
                passes[method] = float(np.median([(p["forward_products"] + p["transpose_products"]) / 2 for p in points]))
            lines.append(f'- Lasso {case}、P=2：FISTA/ISTA 的达标时间比为 {fista["target_time_median"]/ista["target_time_median"]:.3f}，样本梯度计算量比为 {fista["target_work_median"]/ista["target_work_median"]:.3f}；计入只求损失的前向运算后，全数据等效矩阵乘法次数（前向+转置）分别为 {passes["fista"]:.0f}/{passes["ista"]:.0f}。梯度计数不是全部计算量，迭代更少也不保证实际时间更短。')
        full, partial = (lookup.get(("2d", case, method, 2)) for method in ("full", "partial"))
        if full and partial and full["all_reached"] and partial["all_reached"]:
            lines.append(f'- LP {case}、P=2：部分/完整定价的算法扫描列数比为 {partial["priced_columns_median"]/full["priced_columns_median"]:.3f}，pivot 数比为 {partial["pivots_median"]/full["pivots_median"]:.3f}，达标时间比为 {partial["target_time_median"]/full["target_time_median"]:.3f}。应同时考虑扫描、换基与同步，不能仅以定价列数判断效率。')
    lines.extend(["", "加速比基于同方法、同实例的求解时间中位数；额外进程的启动成本在含启动时间列中展示。重复范围明显重叠时，不把很小的中位数差异解释为稳定排序。", ""])
    missed = [r["run_id"] for r in records if target_row(r) is None or not r["verification"]["passed"]]
    lines.extend(["## 完成情况与局限", "",
                  f'已记录 {len(records)}/{len(metadata["schedule"])} 次运行；未达标或验证失败 {len(missed)} 次。',
                  "未达标/验证失败：" + ("、".join(missed) if missed else "无。"),
                  "",
                  "三次重复用于描述同一实例的计时波动；每档只有一个数据种子，不代表跨数据分布的统计结论。三次的最小—最大范围不是置信区间。未控制操作系统所有后台活动，结果仅适用于本次单机环境。",
                  "部分定价的全局搜索范围随本地分片和进程数改变，pivot 路径可能变化，时间变化不能完全归于硬件并行。每轮基求解集中执行，结果也不代表 PIPS-S 的块结构分布式基求解性能。",
                  "",
                  "图表每个规模按 P 分页，每页只展示两条实际运行曲线，选择达标时间居中的那次，不做逐点平均或平滑。Lasso 图展示对偶间隙；LP 图展示相对独立参考解的目标误差，原始/对偶可行性仍独立用于达标判定，避免把目标接近误认为已满足约束。绘图下限为相应容差的十分之一，更小值仅在显示时截到该下限，原始记录不变。",
                  "",
                  "[1f 矢量 PDF](1f_results.pdf) · [2d 矢量 PDF](2d_results.pdf) · [汇总 CSV](summary.csv)。每次运行的完整轨迹和解向量分别保存在 runs/*.json 和 runs/*.npz；配置、环境、顺序和源代码哈希见 metadata.json。"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """检查批次完整性，再使用已保存数据分析；不会恢复或补跑缺失实验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/synthetic-formal"))
    parser.add_argument("--previews", action="store_true")
    args = parser.parse_args()
    metadata = json.loads((args.directory / "metadata.json").read_text(encoding="utf-8"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.directory / "runs").glob("*.json"))]
    if not metadata.get("complete") or len(records) != len(metadata["schedule"]):
        # 未完成批次仍有运行器生成的部分汇总，不生成容易误读的正式报告。
        parser.error("Batch incomplete; saved partial summaries remain available")
    summary = summarize(records, metadata["config"]["repetitions"])
    plot(args.directory, records, summary, metadata, args.previews)
    report(args.directory, summary, records, metadata)
    print(f"Built reports from {len(records)} saved runs; no experiments rerun.")


if __name__ == "__main__":
    main()
