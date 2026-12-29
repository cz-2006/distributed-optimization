"""检验 ISTA 和 FISTA 的解、回溯和停止条件。"""

import argparse
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
# 每个进程只用一个数学库线程，避免线程间竞争影响计时
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


GUIDE = {
    "class_name": "测试所属的模块或类。",
    "data_role": "测试记录的用途。",
    "duration_seconds": "单项测试耗时（秒），不属于性能计时。",
    "failure_message": "失败、异常或跳过测试时的说明。",
    "inputs_and_expected": "输入与预期结果。",
    "status": "测试状态。",
    "test_name": "测试函数名，方括号内为参数取值。",
}


def table(wb, name, rows):
    sh = wb.create_sheet(name)
    preferred = [
        "run_id",
        "topic",
        "case",
        "method",
        "processes",
        "repetition",
        "iteration",
        "pivots",
    ]
    keys = list(
        dict.fromkeys(
            [k for k in preferred if any(k in r for r in rows)]
            + sorted({k for r in rows for k in r})
        )
    )
    if not keys:
        keys = ["说明"]
        rows = [{"说明": "本次导出范围没有记录。"}]
    sh.append(keys)
    for row in rows:
        sh.append([row.get(k) for k in keys])
    sh.freeze_panes = "A2"
    sh.auto_filter.ref = sh.dimensions
    sh.sheet_view.showGridLines = False
    for cell in sh[1]:
        cell.fill = PatternFill("solid", fgColor="234C68")
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    sh.row_dimensions[1].height = 42
    for i, k in enumerate(keys, 1):
        sh.column_dimensions[get_column_letter(i)].width = (
            110
            if k == "source_file"
            else (
                76
                if k == "test_name"
                else (
                    70
                    if k in ("note", "value", "sha256", "inputs_and_expected")
                    else (
                        60
                        if k == "field"
                        else 42 if k == "run_id" else max(17, min(30, len(k) * 0.85))
                    )
                )
            )
        )
    for row in sh.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Microsoft YaHei", size=10)
            cell.alignment = Alignment(
                vertical="top",
                wrap_text=keys[cell.column - 1]
                in ("note", "inputs_and_expected", "failure_message"),
            )
            if isinstance(cell.value, float):
                cell.number_format = (
                    "0.00000000000000E+00"
                    if cell.value and abs(cell.value) < 0.0001
                    else "0.00000000000000"
                )
            elif isinstance(cell.value, int) and not isinstance(cell.value, bool):
                cell.number_format = "0"
        lines = max(
            [1]
            + [
                (len(str(c.value).encode("utf-8")) // 110) + 1
                for c in row
                if keys[c.column - 1] in ("note", "inputs_and_expected", "failure_message")
                and c.value
            ]
        )
        wrapped = any(
            keys[c.column - 1] in ("note", "inputs_and_expected", "failure_message") and c.value
            for c in row
        )
        sh.row_dimensions[row[0].row].height = min(120, max(36 if wrapped else 18, lines * 15))


def export_workbook(destination, notes, tables, sources):
    """回读工作簿，检查行列数和数值精度。"""
    wb = Workbook()
    wb.remove(wb.active)
    table(wb, "说明", [{"item": k, "note": v} for k, v in notes])
    for name, rows in tables.items():
        table(wb, name, rows)
    table(wb, "字段说明", [{"field": k, "note": v} for k, v in GUIDE.items()])
    table(wb, "来源文件", sources)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)
    saved = load_workbook(destination, read_only=True, data_only=False)
    for sh in wb:
        actual = saved[sh.title]
        assert (sh.max_row, sh.max_column) == (actual.max_row, actual.max_column)
        for a, b in zip(sh.iter_rows(values_only=True), actual.iter_rows(values_only=True)):
            for x, y in zip(a, b):
                if isinstance(x, float):
                    assert abs(x - y) <= 1e-14 * max(abs(x), 1e-30), (sh.title, x, y)
                else:
                    assert x == y, (sh.title, x, y)
    saved.close()
    print(
        str(destination) + ": " + ", ".join(f"{k}={len(v)}" for k, v in tables.items()), flush=True
    )


from common.load import topic_module
import numpy as np

lasso = topic_module("1f-proximal-gradient")
import pytest, datetime, subprocess
import xml.etree.ElementTree as ET


@pytest.mark.parametrize("method", ["ista", "fista"])
def test_lasso_orthogonal_closed_form(method):
    """当 A.T @ A / n 为单位矩阵时，软阈值给出解析解。"""
    A = np.sqrt(4.0) * np.eye(4)
    b = np.array([3.0, -2.0, 0.1, 0.0])
    lam = 0.2
    z = A.T @ b / 4
    expected = np.sign(z) * np.maximum(np.abs(z) - lam, 0)
    x, result = lasso.solve(
        A, b, lam, method=method, processes=2, tolerance=1e-10, check_every=1, max_iterations=20
    )
    np.testing.assert_allclose(x, expected, atol=1e-10)
    assert result["status"] == "converged"
    assert len(set(result["worker_pids"])) == 2


@pytest.mark.parametrize("processes", [1, 2])
def test_lasso_correlated_certificate_and_methods(processes):
    """在特征相关的实例上比较两种方法的目标值。"""
    A, b, lam = lasso.make_problem(180, 20, seed=13)
    solutions = []
    for method in ("ista", "fista"):
        x, result = lasso.solve(
            A,
            b,
            lam,
            method=method,
            processes=processes,
            initial_L=0.01,
            tolerance=1e-7,
            max_iterations=1500,
        )
        # 用较小的初始 L 触发回溯
        assert result["status"] == "converged"
        # 用完整数据核对归一化对偶间隙
        r = A @ x - b
        gradient = A.T @ r / len(b)
        ev = {
            "gradient": gradient,
            "squared_residual": float(r @ r),
            "b_dot_residual": float(b @ r),
        }
        cert = lasso.certificate(ev, x, lam, len(b))
        assert cert["relative_gap"] <= 1e-7
        solutions.append(cert["objective"])
        assert result["backtracks"] > 0
    assert abs(solutions[0] - solutions[1]) < 2e-7


def test_budget_limits_are_reported():
    """时间上限为零时应返回 time_limit。"""
    A, b, lam = lasso.make_problem(50, 8)
    _, result = lasso.solve(A, b, lam, max_seconds=0)
    assert result["status"] == "time_limit"
    assert result["time_to_target_seconds"] is None


INPUTS = {
    "test_lasso_orthogonal_closed_form": "A=sqrt(4)I4，b=[3,-2,0.1,0]，lambda=0.2；ISTA/FISTA，P=2；软阈值解析解。",
    "test_lasso_correlated_certificate_and_methods": "Lasso (n,d)=(180,20)，seed=13，P=1/2，initial_L=0.01；证书、回溯与方法一致性。",
    "test_budget_limits_are_reported": "Lasso (50,8) 时间预算零；LP (5,20) 换基预算零；检查状态。",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--reuse-junit", type=Path, help="只导出已有 JUnit，不运行测试")
    p.add_argument("--rerun", action="store_true", help="重新执行本题小实例，结果另存至新目录")
    a = p.parse_args()
    if a.rerun and a.reuse_junit:
        p.error("请选择重新测试或读取已有日志")
    if not a.rerun and not a.reuse_junit:
        a.reuse_junit = ROOT / "results/functional/20261229-184239/pytest.xml"
    if not a.rerun and a.output is None:
        a.output = ROOT / "output/excel/1f/FunctionalTest.xlsx"
    code = 0
    if a.rerun:
        INPUTS["test_budget_limits_are_reported"] = "Lasso 时间预算为零，检查停止状态。"
    if a.reuse_junit:
        junit = a.reuse_junit
    else:
        log = ROOT / "results/functional" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        log.mkdir(parents=True, exist_ok=False)
        junit = log / "pytest.xml"
        env = os.environ.copy()
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__).resolve()),
            "-q",
            "-p",
            "no:cacheprovider",
            "--junitxml",
            str(junit),
        ]
        r = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        code = r.returncode
        (log / "pytest.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        print(r.stdout, flush=True)
    if a.output is None:
        a.output = log / "FunctionalTest.xlsx"
    # 原日志中的预算测试合并计时，耗时包含两题
    rows = []
    for case in ET.parse(junit).iter("testcase"):
        name = case.attrib["name"]
        status = "passed"
        message = None
        if name.split("[")[0] not in INPUTS:
            continue
        for label in ["failure", "error", "skipped"]:
            item = case.find(label)
            if item is not None:
                status = label
                message = (item.attrib.get("message", "") + " " + (item.text or "")).strip()
        rows.append(
            {
                "test_name": name,
                "class_name": case.attrib.get("classname", ""),
                "duration_seconds": float(case.attrib.get("time", "0")),
                "status": status,
                "inputs_and_expected": INPUTS.get(name.split("[")[0], ""),
                "failure_message": message,
                "data_role": "算法功能测试",
            }
        )
    if not rows:
        raise ValueError("日志中没有本题测试")
    sources = [
        {
            "source_file": (
                junit.relative_to(ROOT).as_posix() if junit.is_relative_to(ROOT) else str(junit)
            ),
            "sha256": digest(junit),
        }
    ]
    script = Path(__file__).resolve() if a.rerun else ROOT / "tests/test_algorithms.py"
    sources.append({"source_file": script.relative_to(ROOT).as_posix(), "sha256": digest(script)})
    export_workbook(
        a.output,
        [
            ("实验类型", "1f 功能测试"),
            ("采集方式", "JUnit 的实际测试状态与耗时，不属于正式性能计时。"),
            (
                "测试输入",
                "各用例的输入和预期结果见 inputs_and_expected，参数化组合保留在 test_name。",
            ),
            (
                "预算测试",
                (
                    "原始日志中的预算用例同时检查两题，耗时为整项用例的耗时。"
                    if not a.rerun
                    else "本次仅运行本题的预算测试。"
                ),
            ),
        ],
        {"Tests": rows},
        sources,
    )
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
