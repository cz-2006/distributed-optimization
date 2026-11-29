# Proximal Gradient

本阶段实现按样本分片的 ISTA 与 FISTA，求解合成 Lasso。算法与分布式步骤见 [算法说明](ALGORITHM.md)，实现为 [lasso.py](lasso.py)。公开 RCV1 数据及正则逻辑回归留待后续阶段。

从仓库根目录运行 `python -m pytest tests -q` 验证正确性。试跑入口和授权边界见根目录 README；不要将试跑结果视为重复计时后的正式结论。
