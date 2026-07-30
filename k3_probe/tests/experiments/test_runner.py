import numpy as np

import k3_probe.experiments.runner as runner


CASE = {
    "hidden_state": np.array([1], dtype=np.float32), "expert_records": [],
    "expert_ids": [1], "routing_scores": np.array([1], dtype=np.float32),
    "reference_output": np.array([2], dtype=np.float32),
    "checkpoint_fingerprint": "checkpoint-test",
    "source_fingerprint": "source-test",
    "capture_hash": "capture-test",
}


class Candidate:
    def __init__(self, value=2, supported=True):
        self.value, self.supported, self.calls = value, supported, 0
    def supports(self, case, **config):
        return self.supported
    def __call__(self, *args, **kwargs):
        self.calls += 1
        return np.array([self.value], dtype=np.float32)


def test_failed_correctness_is_never_benchmarked(monkeypatch):
    reference, bad = Candidate(), Candidate(9)
    benchmark_calls = []
    monkeypatch.setattr(runner, "benchmark_pair", lambda *a, **k: benchmark_calls.append(1))
    report = runner.run_experiment(
        [CASE], {"production_mlx": reference, "bad": bad},
        ["bad"], warmups=0, repeats=1,
    )
    assert report["results"][0]["status"] == "failed"
    assert benchmark_calls == []


def test_unsupported_is_skip_without_invocation_or_fallback(monkeypatch):
    reference, unsupported = Candidate(), Candidate(supported=False)
    monkeypatch.setattr(
        runner, "benchmark_pair",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not benchmark")),
    )
    report = runner.run_experiment(
        [CASE], {"production_mlx": reference, "unsupported": unsupported},
        ["unsupported"], warmups=0, repeats=1,
    )
    result = report["results"][0]
    assert result["status"] == "skipped" and result["decision"] == "Skip"
    assert unsupported.calls == 0
