"""在保留含连字符的选题目录名时，导入其中可被 spawn 子进程识别的模块。"""
import importlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def topic_module(topic):
    """将选题目录加入模块搜索路径，以实际文件模块名导入求解器。"""
    names = {"1f-proximal-gradient": "lasso", "2d-linear-programming-simplex-methods": "revised_simplex"}
    path = str(ROOT / topic)
    if path not in sys.path:
        sys.path.insert(0, path)
    # 使用真实模块名，工作进程反序列化分片处理类时才能再次导入它。
    return importlib.import_module(names[topic])
