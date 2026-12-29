"""收敛与方法比较：使用同一实例和质量标准，比较两种方法的计算与通信成本。

默认只导出已有实测记录。显式传入 --rerun --rerun-dir NEW_DIR 时，
在新目录按原配置复现，保留原始实验、算法、数据种子和预算。
"""
from support import performance_main
if __name__=='__main__':
    performance_main('ConvergenceComparisonTest','收敛与方法比较')
