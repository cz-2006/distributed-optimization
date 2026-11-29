"""Import topic modules from the requested hyphenated directory layout."""
import importlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def topic_module(topic):
    names = {"proximal-gradient": "lasso", "linear-programming-simplex-methods": "revised_simplex"}
    path = str(ROOT / topic)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(names[topic])
