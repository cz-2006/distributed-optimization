# Linear Programming Simplex Methods

本阶段实现**采用并行定价的原始修正单纯形法**，比较完整定价与 K=4 循环部分定价。算法描述和性能评估统一见 [project_report.md](project_report.md)，实现为 [revised_simplex.py](revised_simplex.py)。

定价在真实工作进程中并行，基方程求解和 pivot 由协调进程执行。当前需要给定原始可行基；没有实现 Phase I、通用 MPS 导入或 PIPS-S 的分布式块结构基求解。每轮重新 LU 分解，适合当前中小基规模；不作为工业求解器性能实现。

正式配置：合成资源分配 LP，`(m,n)=(50,1,000)` 和 `(100,5,000)`（n 不含松弛变量），P=1/2/4、每配置重复 3 次。结果分析及内嵌矢量图位于 [项目报告的性能评估部分](project_report.md#性能评估)，完整图页见 [2d PDF](../results/synthetic-formal/2d_results.pdf)。图中目标误差以独立 HiGHS 参考解为依据，达标仍同时检查原始、对偶可行性及间隙。
