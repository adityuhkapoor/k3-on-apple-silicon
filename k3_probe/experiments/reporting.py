"""Human and machine-readable experiment reports."""
from __future__ import annotations

import hashlib
import json
import math
import platform
from pathlib import Path
import subprocess
from typing import Any, Iterable, Mapping


def environment_metadata(checkpoint_fingerprint: str | None = None) -> dict[str, Any]:
    def command(*args: str) -> str | None:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        import mlx
        mlx_version = getattr(mlx, "__version__", "unknown")
    except ImportError:
        mlx_version = None
    return {
        "source_commit": command("git", "rev-parse", "HEAD"),
        "checkpoint_fingerprint": checkpoint_fingerprint,
        "hardware": command("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine(),
        "macos_version": platform.mac_ver()[0],
        "mlx_version": mlx_version,
    }


def case_hash(case: Mapping[str, Any]) -> str:
    captured = case.get("capture_hash")
    if isinstance(captured, str) and captured:
        return captured
    def encode(value: Any) -> Any:
        if hasattr(value, "tolist"):
            return value.tolist()
        return repr(value)
    stable = json.dumps(case, sort_keys=True, default=encode, separators=(",", ":"))
    return hashlib.sha256(stable.encode()).hexdigest()


def promotion_decision(
    result: Mapping[str, Any], *, min_speedup: float = 1.10,
    p90_regression_limit: float = 0.02, memory_limit_bytes: int | None = None,
) -> str:
    if result.get("reference"):
        return "Reference"
    if result.get("status") == "skipped":
        return "Skip"
    correctness = result.get("correctness", [])
    if not correctness or not all(c.get("passed") and c.get("exact") for c in correctness):
        return "Reject"
    if result.get("fallback_used"):
        return "Reject"
    timing, reference = result.get("timing", {}), result.get("reference_timing", {})
    if not timing or not reference:
        return "Reject"
    required_timing = ("median_ms", "p90_ms")
    try:
        values = [float(timing[field]) for field in required_timing]
        ref_values = [float(reference[field]) for field in required_timing]
    except (KeyError, TypeError, ValueError):
        return "Reject"
    if any(not math.isfinite(value) or value <= 0 for value in values + ref_values):
        return "Reject"
    if not math.isfinite(float(min_speedup)) or min_speedup <= 0:
        return "Reject"
    if not math.isfinite(float(p90_regression_limit)) or p90_regression_limit < 0:
        return "Reject"
    speedup = ref_values[0] / values[0]
    if not math.isfinite(speedup) or speedup < float(min_speedup):
        return "Reject"
    if values[1] > ref_values[1] * (1 + p90_regression_limit):
        return "Reject"
    memory = timing.get("memory_bytes")
    if memory_limit_bytes is not None and (memory is None or memory > memory_limit_bytes):
        return "Reject"
    # A caller-supplied boolean is not evidence that an independent rerun
    # occurred.  Promotion requires coordinator-owned session attestations.
    clean_sessions = result.get("clean_sessions")
    if not isinstance(clean_sessions, Mapping):
        return "Validate"
    try:
        session_count = int(clean_sessions["count"])
    except (KeyError, TypeError, ValueError):
        return "Validate"
    if session_count < 2 or clean_sessions.get("independent") is not True or clean_sessions.get("attested") is not True:
        return "Validate"
    return "Promote"


def markdown_table(results: Iterable[Mapping[str, Any]]) -> str:
    rows = ["| Candidate | Exact | Median | p90 | Speedup | Memory | Decision |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for result in results:
        timing = result.get("timing") or {}
        ref = result.get("reference_timing") or timing
        exact = all(c.get("exact") for c in result.get("correctness", []))
        median = timing.get("median_ms")
        p90 = timing.get("p90_ms")
        speedup = ref.get("median_ms", 0) / median if median else None
        memory = timing.get("memory_bytes")
        memory_text = f"{memory / 2**20:.1f} MiB" if memory is not None else "—"
        rows.append(
            f"| {result['name']} | {'Yes' if exact else 'No'} | "
            f"{median:.3f} ms | {p90:.3f} ms | {speedup:.2f}× | "
            f"{memory_text} | {result.get('decision', '—')} |"
            if median is not None else
            f"| {result['name']} | {'Yes' if exact else 'No'} | — | — | — | — | {result.get('decision', '—')} |"
        )
    return "\n".join(rows)


def write_json(path: str | Path, report: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
