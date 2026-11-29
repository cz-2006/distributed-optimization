# Linear Programming Simplex Methods

本阶段实现**采用并行定价的原始修正单纯形法**，比较完整定价与 K=4 循环部分定价。算法和分布式步骤见 [算法说明](ALGORITHM.md)，实现为 [revised_simplex.py](revised_simplex.py)。

定价在真实工作进程中并行，基方程求解和 pivot 由协调进程执行。当前需要给定原始可行基；没有实现 Phase I、通用 MPS 导入或 PIPS-S 的分布式块结构基求解。每轮重新 LU 分解，适合当前中小基规模；不作为工业求解器性能实现。
