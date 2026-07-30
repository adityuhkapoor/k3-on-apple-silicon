import numpy as np

from k3_probe.experiments.benchmark import benchmark_pair, parse_sweeps, summarize


CASE = {
    "hidden_state": np.array([1], dtype=np.float32), "expert_records": [],
    "expert_ids": [1], "routing_scores": np.array([1], dtype=np.float32),
}


class Candidate:
    def __init__(self, log, name):
        self.log, self.name = log, name
    def __call__(self, *args, **kwargs):
        self.log.append(self.name)
        return np.array([1], dtype=np.float32)


def test_abba_order_and_sample_counts(tmp_path):
    log = []
    ticks = iter(range(100))
    ref, cand = benchmark_pair(
        Candidate(log, "r"), Candidate(log, "c"), CASE,
        warmups=0, repeats=3, sync=lambda _: None,
        clock=lambda: float(next(ticks)), lock_path=tmp_path / "gpu.lock",
    )
    # One untimed reference/candidate pair measures peak allocation, followed
    # by the requested ABBA timing order.
    assert log == ["r", "c", "r", "c", "c", "r", "r", "c"]
    assert len(ref.samples_ms) == len(cand.samples_ms) == 3


def test_sweeps_cartesian_and_summary():
    assert parse_sweeps(["rows=32,64", "flag=true,false"]) == [
        {"rows": 32, "flag": True}, {"rows": 32, "flag": False},
        {"rows": 64, "flag": True}, {"rows": 64, "flag": False},
    ]
    result = summarize([1, 2, 3])
    assert result.median_ms == 2 and result.min_ms == 1
    assert result.to_dict()["memory_available"] is False
