#!/usr/bin/env python3
"""Compute a useful-work-first shard download order from the official weight index.

The live downloader (`download_shards.py`) fetches shards in numeric order, which
has no relationship to which shards unlock a working forward pass. This tool reads
`model.safetensors.index.json` (the tensor-name -> shard-file map Hugging Face
ships alongside the checkpoint) plus each shard's safetensors header to report,
per shard, which layers and component types it holds; a recommended fetch order
that front-loads embedding/final-norm/LM-head and then layers in ascending order;
and, for every K, the shard set needed for a complete forward pass through layers
0..K, plus the shard set needed for one full generated token and the shard set
that text generation never touches at all (vision tower / vision projector).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import time
from pathlib import Path

import requests

DEFAULT_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
DEFAULT_HEADERS = Path("/tmp/k3-headers")
FALLBACK_INDEX = Path("/tmp/kimi-k3-model.index.json")
INDEX_URL = "https://huggingface.co/moonshotai/Kimi-K3/resolve/main/model.safetensors.index.json"
LAYER_RE = re.compile(r"language_model\.model\.layers\.(\d+)\.")


def read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as stream:
        raw_size = stream.read(8)
        if len(raw_size) != 8:
            raise EOFError(f"{path}: missing 8-byte safetensors header length")
        header_size = struct.unpack("<Q", raw_size)[0]
        raw_header = stream.read(header_size)
        if len(raw_header) != header_size:
            raise EOFError(f"{path}: incomplete header prefix")
    return header_size, json.loads(raw_header)


def expected_size(header_path: Path) -> int:
    header_size, header = read_header(header_path)
    tensors = (value for key, value in header.items() if key != "__metadata__")
    data_bytes = max(value["data_offsets"][1] for value in tensors)
    return 8 + header_size + data_bytes


def locate_index(cache: Path, explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else []
    candidates += [cache / "model.safetensors.index.json", FALLBACK_INDEX]
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    print(f"index missing everywhere checked; fetching the single small index file from {INDEX_URL}")
    FALLBACK_INDEX.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(INDEX_URL, stream=True, timeout=(15, 60)) as resp:
        resp.raise_for_status()
        with FALLBACK_INDEX.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                fh.write(chunk)
    return FALLBACK_INDEX


def component_type(name: str) -> str:
    if name == "language_model.model.embed_tokens.weight":
        return "embedding"
    if name == "language_model.lm_head.weight":
        return "lm_head"
    if name in (
        "language_model.model.norm.weight",
        "language_model.model.output_attn_res_norm.weight",
        "language_model.model.output_attn_res_proj.weight",
    ):
        return "final_norm"
    if name.startswith("vision_tower."):
        return "vision_tower"
    if name.startswith("mm_projector."):
        return "vision_projector"
    if ".block_sparse_moe.experts." in name:
        return "moe_experts"
    if ".block_sparse_moe.shared_experts." in name:
        return "moe_shared_experts"
    if ".block_sparse_moe." in name:
        return "moe_router"
    if ".self_attn." in name:
        return "attention"
    if ".mlp." in name:
        return "dense_mlp"
    return "layernorm_or_residual"


GENERATION_COMPONENTS = {
    "embedding",
    "lm_head",
    "final_norm",
    "moe_experts",
    "moe_shared_experts",
    "moe_router",
    "attention",
    "dense_mlp",
    "layernorm_or_residual",
}


def shard_number(filename: str) -> int:
    return int(filename[len("model-") : -len(".safetensors")].split("-of-")[0])


def on_disk_status(cache: Path, filename: str, expected: int) -> str:
    real = cache / filename
    if real.exists() and real.stat().st_size == expected:
        return "complete"
    part = cache / (filename + ".part")
    if part.exists() and part.stat().st_size > 0:
        return "partial"
    if real.exists() and real.stat().st_size > 0:
        return "partial"
    return "missing"


def build_shard_records(index: dict, headers_dir: Path, cache: Path) -> list[dict]:
    weight_map: dict[str, str] = index["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for tensor_name, filename in weight_map.items():
        by_shard.setdefault(filename, []).append(tensor_name)

    records = []
    for filename in sorted(by_shard, key=shard_number):
        header_path = headers_dir / (filename + ".header")
        if not header_path.exists():
            raise SystemExit(
                f"missing header prefix for {filename} under {headers_dir}; "
                "run verify_shards.py's header-fetch step first"
            )
        expected = expected_size(header_path)
        tensors = by_shard[filename]
        layers = sorted({int(m.group(1)) for name in tensors if (m := LAYER_RE.search(name))})
        components = sorted({component_type(name) for name in tensors})
        component_bytes: dict[str, int] = {}
        _, header = read_header(header_path)
        header.pop("__metadata__", None)
        for name, value in header.items():
            kind = component_type(name)
            size = value["data_offsets"][1] - value["data_offsets"][0]
            component_bytes[kind] = component_bytes.get(kind, 0) + size
        records.append(
            {
                "shard": filename,
                "shard_number": shard_number(filename),
                "layers": layers,
                "layer_range": [layers[0], layers[-1]] if layers else None,
                "components": components,
                "component_bytes": component_bytes,
                "tensor_count": len(tensors),
                "bytes": expected,
                "on_disk_status": on_disk_status(cache, filename, expected),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--headers", type=Path, default=DEFAULT_HEADERS)
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path, default=Path("benchmark_results/shard_priority_2026-07-27.json")
    )
    args = parser.parse_args()

    index_path = locate_index(args.cache, args.index)
    index = json.loads(index_path.read_text())
    records = build_shard_records(index, args.headers, args.cache)
    by_name = {r["shard"]: r for r in records}

    core_shards = [
        r["shard"] for r in records if set(r["components"]) & {"embedding", "lm_head", "final_norm"}
    ]
    layer_shards = sorted(
        (r for r in records if r["layers"]), key=lambda r: r["layers"][0]
    )
    vision_shards = [
        r["shard"]
        for r in records
        if set(r["components"]) & {"vision_tower", "vision_projector"} and r["shard"] not in core_shards
    ]

    order = list(core_shards)
    order += [r["shard"] for r in layer_shards if r["shard"] not in order]
    order += [s for s in vision_shards if s not in order]
    remaining = [r["shard"] for r in records if r["shard"] not in order]
    order += remaining

    forward_pass_by_layer = []
    embed_shards = [r["shard"] for r in records if "embedding" in r["components"]]
    running: list[str] = list(embed_shards)
    layer_to_shard = {r["layers"][0]: r["shard"] for r in layer_shards}
    max_layer = max(layer_to_shard) if layer_to_shard else -1
    for k in range(max_layer + 1):
        shard = layer_to_shard[k]
        if shard not in running:
            running.append(shard)
        shard_set = sorted(running, key=shard_number)
        total_bytes = sum(by_name[s]["bytes"] for s in shard_set)
        forward_pass_by_layer.append(
            {
                "k": k,
                "through_layer": k,
                "shards": shard_set,
                "shard_count": len(shard_set),
                "bytes": total_bytes,
            }
        )

    full_generation_shards = sorted(
        {s for r in records if set(r["components"]) & GENERATION_COMPONENTS for s in [r["shard"]]},
        key=shard_number,
    )
    full_generation_bytes = sum(by_name[s]["bytes"] for s in full_generation_shards)

    not_needed_shards = sorted(
        (r["shard"] for r in records if r["shard"] not in full_generation_shards), key=shard_number
    )
    not_needed_bytes = sum(by_name[s]["bytes"] for s in not_needed_shards)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "index_source": str(index_path),
        "headers_source": str(args.headers),
        "num_shards": len(records),
        "num_layers": max_layer + 1,
        "shards": records,
        "recommended_download_order": order,
        "recommended_order_rationale": (
            "embedding/final-norm/LM-head shard first, then one shard per layer in "
            "ascending layer order (unlocks an ever-deeper correct forward pass "
            "prefix as early as possible), then vision-only shards last since they "
            "are never touched during text generation"
        ),
        "forward_pass_by_layer": forward_pass_by_layer,
        "full_generation_set": {
            "description": (
                "shards needed to run all 93 layers (0..92) plus embedding, final "
                "norm and LM head -- the complete set required to produce one "
                "generated text token"
            ),
            "shards": full_generation_shards,
            "shard_count": len(full_generation_shards),
            "bytes": full_generation_bytes,
        },
        "not_needed_for_text_generation": {
            "description": "vision tower and vision-language projector shards; never read for text-only generation",
            "shards": not_needed_shards,
            "shard_count": len(not_needed_shards),
            "bytes": not_needed_bytes,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    total_bytes = sum(r["bytes"] for r in records)
    print(f"{len(records)} shards, {args.headers} headers, index={index_path}")
    print(f"total checkpoint bytes = {total_bytes / 2**30:.3f} GiB across {max_layer + 1} layers")
    print()
    print("recommended order (first 6): " + ", ".join(order[:6]))
    print("recommended order (last 6):  " + ", ".join(order[-6:]))
    print()
    print(
        f"full generation set (93 layers + embed/norm/lm_head): "
        f"{len(full_generation_shards)} shards, {full_generation_bytes / 2**30:.3f} GiB"
    )
    print(
        f"not needed for text generation (vision): "
        f"{len(not_needed_shards)} shards, {not_needed_bytes / 2**30:.3f} GiB"
    )
    print()
    milestones = [0, 1, 9, 45, max_layer - 1, max_layer]
    for k in sorted({m for m in milestones if 0 <= m <= max_layer}):
        entry = forward_pass_by_layer[k]
        print(
            f"forward pass through layer {k:2d}: {entry['shard_count']:3d} shards, "
            f"{entry['bytes'] / 2**30:8.3f} GiB"
        )
    print()
    on_disk_complete = sum(1 for r in records if r["on_disk_status"] == "complete")
    on_disk_partial = sum(1 for r in records if r["on_disk_status"] == "partial")
    print(
        f"currently on disk: {on_disk_complete} complete, {on_disk_partial} partial, "
        f"{len(records) - on_disk_complete - on_disk_partial} missing "
        f"(informational only; this tool does not reorder the live download)"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
