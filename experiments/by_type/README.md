# 按类型组织的实验

各入口默认处理既有结果，只有功能测试会运行小规模正确性测试。正式性能记录保存在 `results/synthetic-formal/`，本次整理未重新运行性能实验。

| 入口 | 目的与输出 |
| --- | --- |
| `FunctionalTest.py` | 运行已有功能与统计测试，保存 JUnit、日志和 `output/excel/FunctionalTest.xlsx`。 |
| `ConvergenceComparisonTest.py` | 导出两类算法的完整收敛轨迹与逐次运行记录，生成 `output/excel/ConvergenceComparisonTest.xlsx`。 |
| `ParallelScalingTest.py` | 导出不同工作进程数的逐次时间、计算量、通信量和阶段耗时，生成 `output/excel/ParallelScalingTest.xlsx`。 |
| `support.py` | 读取、校验、Excel 导出与可选的独立复现实验共用代码。 |

从仓库根目录执行：

```powershell
python experiments/by_type/FunctionalTest.py
python experiments/by_type/ConvergenceComparisonTest.py
python experiments/by_type/ParallelScalingTest.py
```

收敛比较与并行扩展性分析共用原有 72 次运行，两份 Excel 不是两个独立实验批次。`1f_Runs`、`2d_Runs` 保存逐次结果，`1f_History`、`2d_History` 保存所有检查点；原始字段及数值不变。每份表另附字段解释、源文件路径和 SHA-256，以便复核。

需要另行复现实验时，显式指定新目录：

```powershell
python experiments/by_type/ConvergenceComparisonTest.py --rerun --rerun-dir results/reproduced/convergence-new
```

复现沿用 `experiments/synthetic.json` 的数据、方法、预算与重复次数，调用原求解器，并拒绝覆盖已有目录。`--topic 1f` 或 `--topic 2d` 可选择单个选题。正式结果只包含小、中两种规模；本项目没有新增多机或消融实验。
