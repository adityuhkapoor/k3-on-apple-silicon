"""Stable, serialized microbenchmarking primitives."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import itertools
import os
from pathlib import Path
import statistics
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .correctness import invoke


def default_sync(value: Any = None) -> None:
    try:
        import mlx.core as mx
        if value is not None:
            raw = value.get("output") if isinstance(value, Mapping) else value
            mx.eval(raw)
        else:
            mx.synchronize()
    except ImportError:
        return


@contextmanager
def gpu_lock(path: str | Path | None = None):
    import fcntl
    lock_path = Path(path or (Path(tempfile.gettempdir()) / "k3_experiment_gpu.lock"))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@dataclass
class TimingResult:
    samples_ms: list[float]
    median_ms: float
    p10_ms: float
    p90_ms: float
    min_ms: float
    stdev_ms: float
    memory_bytes: int | None = None
    dispatch_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["memory_available"] = self.memory_bytes is not None
        data["dispatch_count_available"] = self.dispatch_count is not None
        return data


def summarize(samples_ms: Iterable[float], **metadata: Any) -> TimingResult:
    samples = list(samples_ms)
    if not samples:
        raise ValueError("at least one timing sample is required")
    return TimingResult(
        samples, statistics.median(samples),
        float(np.percentile(samples, 10)), float(np.percentile(samples, 90)),
        min(samples), statistics.stdev(samples) if len(samples) > 1 else 0.0,
        metadata.get("memory_bytes"), metadata.get("dispatch_count"),
    )


def _prepare(candidate: Any, case: Mapping[str, Any], config: Mapping[str, Any]) -> Any:
    prepare = getattr(candidate, "prepare", None)
    return prepare(case, **config) if prepare else candidate


def benchmark_pair(
    reference: Any, candidate: Any, case: Mapping[str, Any], *,
    reference_config: Mapping[str, Any] | None = None,
    candidate_config: Mapping[str, Any] | None = None,
    warmups: int = 25, repeats: int = 100,
    sync: Callable[[Any], None] = default_sync,
    clock: Callable[[], float] = time.perf_counter,
    lock_path: str | Path | None = None,
) -> tuple[TimingResult, TimingResult]:
    rc, cc = dict(reference_config or {}), dict(candidate_config or {})
    ref = _prepare(reference, case, rc)
    cand = _prepare(candidate, case, cc)
    with gpu_lock(lock_path):
        for impl, cfg in itertools.islice(itertools.cycle(((ref, rc), (cand, cc))), warmups * 2):
            sync(invoke(impl, case, cfg))
        def measured_memory(impl: Any, cfg: Mapping[str, Any]) -> int | None:
            try:
                import mlx.core as mx

                mx.reset_peak_memory()
                before = int(mx.get_active_memory())
                sync(invoke(impl, case, cfg))
                return max(
                    0,
                    int(mx.get_active_memory()) - before,
                    int(mx.get_peak_memory()) - before,
                )
            except (ImportError, AttributeError):
                return None

        ref_measured_memory = measured_memory(ref, rc)
        cand_measured_memory = measured_memory(cand, cc)
        ref_samples, cand_samples = [], []
        # ABBA; repeats denotes samples per implementation and may be odd.
        order = ((ref, rc, ref_samples), (cand, cc, cand_samples),
                 (cand, cc, cand_samples), (ref, rc, ref_samples))
        while len(ref_samples) < repeats or len(cand_samples) < repeats:
            for impl, cfg, samples in order:
                if len(samples) >= repeats:
                    continue
                sync(None)
                start = clock()
                value = invoke(impl, case, cfg)
                sync(value)
                samples.append((clock() - start) * 1000.0)
    def meta(obj: Any, key: str) -> Any:
        value = getattr(obj, key, None)
        return value() if callable(value) else value
    return (
        summarize(ref_samples, memory_bytes=(
            meta(ref, "memory_bytes")
            if meta(ref, "memory_bytes") is not None
            else ref_measured_memory
        ),
                  dispatch_count=meta(ref, "dispatch_count")),
        summarize(cand_samples, memory_bytes=(
            meta(cand, "memory_bytes")
            if meta(cand, "memory_bytes") is not None
            else cand_measured_memory
        ),
                  dispatch_count=meta(cand, "dispatch_count")),
    )


def parse_sweeps(values: Iterable[str]) -> list[dict[str, Any]]:
    axes: list[tuple[str, list[Any]]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid sweep {value!r}; expected key=v1,v2")
        key, raw_values = value.split("=", 1)
        def scalar(raw: str) -> Any:
            for caster in (int, float):
                try:
                    return caster(raw)
                except ValueError:
                    pass
            return {"true": True, "false": False}.get(raw.lower(), raw)
        axes.append((key, [scalar(v) for v in raw_values.split(",")]))
    if not axes:
        return [{}]
    return [dict(zip((k for k, _ in axes), values))
            for values in itertools.product(*(v for _, v in axes))]
