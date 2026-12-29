# 分布式优化算法课程项目

本仓库包含两个课程项目：分布式 ISTA 与 FISTA，以及采用并行定价的修正单纯形法。每个项目均提供**算法描述和性能评估**，包含更新公式、编号伪代码、关键步骤解释及实验分析。按新版提交要求，两部分各有独立的 LaTeX 文档，同时保留完整报告。

| 项目 | 算法描述 | 性能评估 | 完整报告 |
| --- | --- | --- | --- |
| 1f：分布式 ISTA 与 FISTA | [PDF](output/pdf/1f_algorithm.pdf) | [PDF](output/pdf/1f_performance.pdf) | [PDF](output/pdf/1f_report.pdf) |
| 2d：采用并行定价的修正单纯形法 | [PDF](output/pdf/2d_algorithm.pdf) | [PDF](output/pdf/2d_performance.pdf) | [PDF](output/pdf/2d_report.pdf) |

[Overleaf 源码包](output/overleaf_sources.zip)可直接上传，编译器选择 XeLaTeX。[新版要求核对表](SUBMISSION_CHECKLIST.md)说明各项材料的位置。

两份报告以 `1f手改版.tex` 和 `2d手改版.tex` 为准，Markdown 保留为早期版本。

## 文件说明

| 文件夹或文件 | 用途 |
| --- | --- |
| `1f-proximal-gradient/` | 1f 项目的报告、算法实现 `lasso.py` 和报告插图 `figures/`。 |
| `2d-linear-programming-simplex-methods/` | 2d 项目的报告、算法实现 `revised_simplex.py` 和报告插图 `figures/`。 |
| `common/` | 两个项目共用的进程通信、统计及绘图工具。 |
| `experiments/` | [standalone](experiments/standalone/) 按选题和实验类型整理了六个脚本。`by_type/` 保留原有的三个入口和共用模块。 |
| `results/` | 实验结果；`synthetic-formal/` 保存正式实验的原始记录、汇总表与图表 PDF，其余目录保存预实验结果。 |
| `tests/` | 算法正确性与统计功能测试。 |
| `docs/latex/` | 可独立编译的 LaTeX 主文件、共用排版设置及矢量图。 |
| `output/pdf/` | 算法、性能及完整报告的 PDF。 |
| `output/excel/` | `1f/` 和 `2d/` 各有三份与实验脚本同名的工作簿。原有三份综合表保留在上一级目录。 |
| `submission/` | 保存个人信息配置；最终定稿后再生成正式提交目录和压缩包。 |
| `tools/build_documents.py`、`tools/package_submission.py` | 生成 LaTeX 文档及离线提交包。 |
| `run_experiments.py` | 运行正式实验并保存结果。 |
| `analyze_experiments.py`、`analyze_costs.py` | 汇总已有实验结果，分析计算量、通信量与耗时。 |
| `plot_comparisons.py`、`plot_diagnostics.py`、`plot_worker_views.py` | 根据已有结果绘制方法对比、诊断及不同进程数下的性能图。 |
| `merge_report_figures.py` | 整理、合并报告图表。 |
| `run_pilot.py`、`replot_pilots.py` | 运行预实验，以及根据已有预实验记录重新绘图。 |
| `requirements.txt` | Python 依赖列表。 |
| [PILOT_REPORT.md](PILOT_REPORT.md) | 预实验结果与分析。 |
| [PROJECT_LOG.md](PROJECT_LOG.md) | 项目要求、实施决策及进度记录。 |
