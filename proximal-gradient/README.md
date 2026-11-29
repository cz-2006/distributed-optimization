# Proximal Gradient

实现按样本分片的 ISTA 与 FISTA，求解合成 Lasso。算法与分布式步骤见 [算法说明](ALGORITHM.md)，实现为 [lasso.py](lasso.py)。后续正式实验继续使用合成数据；RCV1 与正则逻辑回归接入已取消。

从仓库根目录运行 `python -m pytest tests -q` 验证正确性。试跑入口和授权边界见根目录 README；不要将试跑结果视为重复计时后的正式结论。

正式配置：`(n,d)=(5,000,500)` 和 `(20,000,1,000)`，P=1/2/4、每配置重复 3 次。结果见 [实验报告](../results/synthetic-formal/report.md) 和 [1f 矢量图](../results/synthetic-formal/1f_results.pdf)。
