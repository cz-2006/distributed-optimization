"""并行扩展性：固定问题规模，比较 P=1、2、4 的时间和阶段开销。

默认导出现有记录，保留准备启动、求解和同步阶段的分别计时。
只有 --rerun --rerun-dir NEW_DIR 才会执行新的求解任务。
"""
from support import performance_main
if __name__=='__main__':
    performance_main('ParallelScalingTest','固定规模的并行扩展性')
