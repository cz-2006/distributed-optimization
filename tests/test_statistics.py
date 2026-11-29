"""验证会直接影响性能结论的统计边界：未达标、首次观测及未完成重复。"""
import copy

from common.statistics import summarize, target_row


def run(repetition, reached=True, processes=1):
    """构造最小人工记录测试统计逻辑；这些数值不是真实实验结果。"""
    row = {"relative_gap": 1e-6 if reached else 0.1, "elapsed_seconds": float(repetition),
           "sync_rounds": 10, "numeric_payload_bytes": 800, "sample_gradients": 1000,
           "iteration": 5, "backtracks": 2}
    return {"topic": "1f", "case": "small", "method": "ista", "processes": processes,
            "repetition": repetition, "tolerance": 1e-5, "history": [row],
            "verification": {"passed": True}, "setup_before_solve_seconds": 0.5,
            "solve_seconds": float(repetition), "sampled_peak_rss_bytes": 10000}


def test_mixed_success_has_no_success_only_median_or_speedup():
    """三次中有一次未达标时，不允许只取另外两次计算达标中位数或加速比。"""
    records = [run(1), run(2), run(3, reached=False)]
    row = summarize(records, repetitions=3)[0]
    assert row["reached"] == 2 and not row["all_reached"]
    assert row["target_time_median"] is None and row["speedup"] is None


def test_target_uses_first_certificate_and_ratio_of_medians():
    """核对中位数、含启动时间及加速比，并测试非单调轨迹的首次达标选择。"""
    records = [run(i) for i in (1, 2, 3)] + [run(i, processes=2) for i in (1, 2, 3)]
    for record in records[3:]:
        record["history"][0]["elapsed_seconds"] /= 2
    rows = summarize(records, repetitions=3)
    assert rows[0]["target_time_median"] == 2
    assert rows[0]["end_to_end_target_time_median"] == 2.5
    assert rows[1]["speedup"] == 2
    record = copy.deepcopy(records[0])
    # 后续误差重新变大，也不能改写已观测到的首次达标时间。
    record["history"].append({"relative_gap": 0.1, "elapsed_seconds": 9})
    assert target_row(record)["elapsed_seconds"] == 1


def test_incomplete_repetitions_are_not_a_complete_configuration():
    """只完成两次且都达标，仍不足以代表计划的三次重复配置。"""
    row = summarize([run(1), run(2)], repetitions=3)[0]
    assert not row["all_reached"]
    assert row["target_time_median"] is None
