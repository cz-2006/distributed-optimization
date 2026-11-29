"""Redraw saved pilot histories only. Does not import or run either solver."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from common.plotting import plot_results


def main():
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
            shutil.copy2(original, backup)
    plot_results(args.directory, records, previews=True)
    assert hashlib.sha256(data.read_bytes()).hexdigest() == before
    print(f"Redrawn PDFs in {args.directory}; raw histories unchanged (SHA256 {before}).")


if __name__ == "__main__":
    main()
