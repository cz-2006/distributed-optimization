# 分布式优化算法课程项目

本仓库包含两个课程项目：分布式 ISTA 与 FISTA，以及采用并行定价的修正单纯形法。两份项目报告均包含**算法描述和性能评估**，涵盖更新公式、分布式伪代码、实验设置与结果分析。

| 项目 | 报告 |
| --- | --- |
| 1f：分布式 ISTA 与 FISTA | [项目报告（PDF）](output/pdf/1f_report.pdf) |
| 2d：采用并行定价的修正单纯形法 | [项目报告（PDF）](output/pdf/2d_report.pdf) |

## 文件说明

| 文件夹或文件 | 用途 |
| --- | --- |
| `1f-proximal-gradient/` | 1f 项目的报告、算法实现 `lasso.py` 和报告插图 `figures/`。 |
| `2d-linear-programming-simplex-methods/` | 2d 项目的报告、算法实现 `revised_simplex.py` 和报告插图 `figures/`。 |
| `common/` | 两个项目共用的进程通信、统计及绘图工具。 |
| `experiments/` | 实验配置与图表、派生指标的统计记录；`synthetic.json` 为正式实验配置。 |
| `results/` | 实验结果；`synthetic-formal/` 保存正式实验的原始记录、汇总表与图表 PDF，其余目录保存预实验结果。 |
| `tests/` | 算法正确性与统计功能测试。 |
| `output/pdf/` | 两份项目报告的 PDF 版本。 |
| `run_experiments.py` | 运行正式实验并保存结果。 |
| `analyze_experiments.py`、`analyze_costs.py` | 汇总已有实验结果，分析计算量、通信量与耗时。 |
| `plot_comparisons.py`、`plot_diagnostics.py`、`plot_worker_views.py` | 根据已有结果绘制方法对比、诊断及不同进程数下的性能图。 |
| `merge_report_figures.py` | 整理、合并报告图表。 |
| `run_pilot.py`、`replot_pilots.py` | 运行预实验，以及根据已有预实验记录重新绘图。 |
| `requirements.txt` | Python 依赖列表。 |
| [PILOT_REPORT.md](PILOT_REPORT.md) | 预实验结果与分析。 |
| [PROJECT_LOG.md](PROJECT_LOG.md) | 项目要求、实施决策及进度记录。 |
