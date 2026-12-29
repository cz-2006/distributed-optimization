# 分题实验脚本

在项目根目录运行下列命令即可从已有记录导出工作簿。将路径中的 `1f` 换为 `2d` 即可处理另一题。结果保存在 `output/excel/对应选题/`，也可以用 `--output` 指定新文件。

```powershell
python experiments/standalone/1f/FunctionalTest.py
python experiments/standalone/1f/ConvergenceComparisonTest.py
python experiments/standalone/1f/ParallelScalingTest.py
```

功能测试从原始 JUnit 日志筛选本题用例。两题的预算限制原本在同一个用例中测试，因此两份表均保留这条记录和整项耗时。加上 `--rerun` 可单独运行本题测试。

两种性能分析共用本题的 36 次运行。Runs 保存逐次结果，History 保存全部检查点。Comparison 在相同规模和进程数下比较两种方法，Scaling 以相同规模和方法下的单进程时间计算加速比。

性能脚本沿用项目的求解器、统计函数和实验配置。只有添加 `--rerun --rerun-dir 新目录` 才重新求解。复现一次后，另一份性能脚本可用 `--source 新目录 --output 新文件.xlsx` 读取同一批结果。

原始代码见 `run_experiments.py`、`tests/test_algorithms.py`、`analyze_experiments.py` 和 `analyze_costs.py`。原有分类入口及 `support.py` 保存在 `experiments/by_type/`。
