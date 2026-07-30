import json
import hashlib
from pathlib import Path

import warm_handlers
import warm_server


ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "benchmark_results"


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def test_canonical_state_matches_raw_evidence_and_live_defaults():
    current = _load("CURRENT_STATE.json")
    generation = _load("warm_sequence_external_ingestion_2026-07-28.json")[
        "response"
    ]["result"]
    quality = _load("quality_perplexity_resident16_2026-07-28.json")
    checkpoint = _load("checkpoint_self_validation_2026-07-28.json")

    token_chain = [generation["steps"][0]["token_id_in"]] + [
        step["predicted_next_token_id"] for step in generation["steps"]
    ]
    assert current["autoregressive_generation"]["token_chain"] == token_chain
    assert current["autoregressive_generation"]["total_seconds"] == (
        generation["wall_time_ms_total"] / 1000
    )
    assert current["autoregressive_generation"]["all_steps_full_depth"] is True

    quality_summary = quality["configs"]["resident_8bit"]["summary"]
    assert current["teacher_forced_quality_smoke"]["perplexity"] == quality_summary[
        "perplexity"
    ]
    assert current["teacher_forced_quality_smoke"]["positions"] == quality_summary[
        "tokens_per_config"
    ]
    assert current["memory"]["peak_gib"] == quality["metal_memory_mib"]["peak"] / 1024

    assert current["checkpoint"]["valid_shards"] == checkpoint["totals"]["complete"]
    assert checkpoint["totals"]["invalid"] == 0
    assert current["checkpoint"]["bytes"] == checkpoint["totals"]["actual_bytes"]

    assert current["production_configuration"][
        "parallel_expert_read_workers"
    ] == warm_handlers.PARALLEL_EXPERT_READ_WORKERS
    assert current["production_configuration"][
        "max_resident_guard_gib"
    ] == warm_server.DEFAULT_MAX_RESIDENT_GIB


def test_production_source_fingerprint_matches_current_files():
    current = _load("CURRENT_STATE.json")
    relative_paths = [
        "k3_probe/benchmark_moe_packed.py",
        "k3_probe/benchmark_multilayer.py",
        "k3_probe/benchmark_expert_cache.py",
        "k3_probe/benchmark_token_window.py",
        "k3_probe/generate_token.py",
        "k3_probe/kda.py",
        "k3_probe/mla.py",
        "k3_probe/quantized_linear.py",
        "k3_probe/resident_weights.py",
        "k3_probe/safetensor_reader.py",
        "k3_probe/warm_handlers.py",
        "k3_probe/warm_protocol.py",
        "k3_probe/warm_server.py",
        "k3_probe/external_expert_ingestion.py",
        "native/external_expert_reader/CMakeLists.txt",
        "native/external_expert_reader/setup.py",
        "native/external_expert_reader/bindings.cpp",
        "native/external_expert_reader/grouped_batch.cpp",
        "native/external_expert_reader/grouped_batch.h",
        "native/external_expert_reader/external_expert_reader/__init__.py",
    ]
    manifest = "".join(
        f"{hashlib.sha256((ROOT / path).read_bytes()).hexdigest()}  {path}\n"
        for path in relative_paths
    ).encode()
    assert len(relative_paths) == current["production_source_fingerprint"][
        "file_count"
    ]
    assert hashlib.sha256(manifest).hexdigest() == current[
        "production_source_fingerprint"
    ]["sha256"]


def test_every_canonical_evidence_artifact_exists():
    current = _load("CURRENT_STATE.json")

    def evidence_paths(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "evidence":
                    yield child
                else:
                    yield from evidence_paths(child)
        elif isinstance(value, list):
            for child in value:
                yield from evidence_paths(child)

    paths = list(evidence_paths(current))
    assert paths
    assert all((RESULTS / path).is_file() for path in paths)
