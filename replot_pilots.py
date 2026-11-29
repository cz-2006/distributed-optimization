"""仅重绘已保存的试跑记录，不导入或运行求解器。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from common.plotting import plot_results


def main():
    """保留旧 PDF，按新布局重绘，并核对原始 JSON 的哈希没有变化。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/pilot-medium"))
    args = parser.parse_args()
    data = args.directory / "runs.json"
    before = hashlib.sha256(data.read_bytes()).hexdigest()
    records = json.loads(data.read_text(encoding="utf-8"))["runs"]
    for topic in ("1f", "2d"):
        original = args.directory / f"{topic}_pilot.pdf"
        backup = args.directory / f"{topic}_pilot_original.pdf"
        if original.exists() and not backup.exists():
            # 只在首次重绘时备份，后续重绘不覆盖最初的历史版本。
            shutil.copy2(original, backup)
    plot_results(args.directory, records, previews=True)
    # 图表可变，实验数据不能因重绘而被改写。
    assert hashlib.sha256(data.read_bytes()).hexdigest() == before
    print(f"Redrawn PDFs in {args.directory}; raw histories unchanged (SHA256 {before}).")


if __name__ == "__main__":
    main()
