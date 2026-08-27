"""Coordinator adapter for the coalesced-router + position-major MoE screen.

This is deliberately a default-off perfect-draft diagnostic.  It combines two
already isolated switches in ``benchmark_perfect_draft``; it does not alter
the warm autoregressive path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


TOKEN_IDS = "163584,220,41325,378,375,4068,59,136129"


def main() -> int:
    run_dir = Path(os.environ["K3_BENCH_RUN_DIR"])
    raw = run_dir / "coalesced_position_major_raw.json"
    command = [
        sys.executable,
        "-m",
        "k3_probe.benchmark_perfect_draft",
        "--cache",
        str(Path.home() / "Library/Caches/kimi-k3-probe"),
        "--widths",
        "8",
        "--token-ids",
        TOKEN_IDS,
        "--last-layer",
        "92",
        "--repeats",
        "2",
        "--coalesced-router-scoring",
        "--position-major-moe",
        "--output",
        str(raw),
    ]
    environment = os.environ.copy()
    repository = Path(__file__).resolve().parents[2]
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(repository / "k3_probe"), str(repository), environment.get("PYTHONPATH", ""))
    )
    completed = subprocess.run(command, check=False, env=environment)
    if completed.returncode:
        return completed.returncode

    payload = json.loads(raw.read_text(encoding="utf-8"))
    row = payload["results"]["8"]
    checks = row.get("checks") or []
    state_checks = row.get("state_checks") or {}
    candidate = {
        "schema": "k3.coalesced_position_major_screen.v1",
        "status": "complete",
        "exact": bool(row.get("exact")),
        "checks": {
            "token": all(
                item.get("token_id_in") and item.get("predicted_next_token_id")
                for item in checks
            ),
            "hidden": all(item.get("final_hidden_sha256") for item in checks),
            "logits": all(item.get("logits_sha256") for item in checks),
            "routes": all(
                item.get("chosen_experts_by_layer") and item.get("routes_sha256")
                for item in checks
            ),
            "kda": bool(state_checks.get("kda_state_root_sha256")),
            "mla": bool(state_checks.get("mla_state_root_sha256")),
        },
        "fallback_used": False,
        "experiment": payload,
        "run_id": os.environ.get("K3_BENCH_RUN_ID"),
        "producer_pid": os.getpid(),
    }
    Path(os.environ["K3_BENCH_CANDIDATE_RESULT"]).write_text(
        json.dumps(candidate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
