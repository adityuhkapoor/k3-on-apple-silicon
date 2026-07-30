"""Full-depth A/B: MLX's native MXFP4 matmul vs our custom Metal kernel.

Loads resident weights once, then interleaves (custom, native, custom, native)
so page-cache warmth cannot flatter whichever runs second.

The single-matvec probe measured 0.4675 ms custom vs 0.1828 ms native (2.56x,
agreement 7.7e-08). This checks whether that holds across the real 48-matvec
per-layer path, and whether the full-depth output is unchanged.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import mlx.core as mx

import benchmark_packed_expert
import benchmark_token_window
from benchmark_multilayer import CACHE
from generate_token import TOTAL_LAYERS, apply_exit_path, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import ResidentWeightCache, install_residency_patches

BOS = 163584


def one_token(token_id: int, cache_dir: Path, top_k: int, tokenizer) -> dict:
    started = time.perf_counter()
    window = benchmark_token_window.run_window(
        token_id, cache_dir, TOTAL_LAYERS - 1, top_k=top_k
    )
    logits, _ = apply_exit_path(
        window["hidden"], window["block_residual"], cache_dir
    )
    mx.eval(logits)
    wall = (time.perf_counter() - started) * 1000
    records = window["records"]
    return {
        "wall_ms": wall,
        "final_hidden_l2": float(records[-1]["output_l2"]),
        "top5": [c["token_id"] for c in top_candidates(logits, tokenizer, 5)],
        "experts": {r["layer"]: list(r["chosen_experts"]) for r in records
                    if r.get("chosen_experts")},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--token-id", type=int, default=BOS)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-resident-gib", type=float, default=62.0)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    print("loading resident weights...")
    t0 = time.perf_counter()
    resident = ResidentWeightCache(
        max_resident_bytes=int(args.max_resident_gib * 2**30), log=lambda *a: None
    )
    install_residency_patches(resident)
    tokenizer = load_tokenizer(args.cache)
    benchmark_packed_expert.USE_NATIVE_MXFP4 = False
    warm = one_token(args.token_id, args.cache, args.top_k, tokenizer)
    print(f"ready in {time.perf_counter()-t0:.1f}s | "
          f"resident {resident.stats['bytes_resident']/2**30:.2f} GiB")

    custom_ms, native_ms = [], []
    identical = True
    first_native = None
    for i in range(args.pairs):
        benchmark_packed_expert.USE_NATIVE_MXFP4 = False
        c = one_token(args.token_id, args.cache, args.top_k, tokenizer)
        custom_ms.append(c["wall_ms"])

        benchmark_packed_expert.USE_NATIVE_MXFP4 = True
        n = one_token(args.token_id, args.cache, args.top_k, tokenizer)
        native_ms.append(n["wall_ms"])
        if first_native is None:
            first_native = n

        if n["top5"] != c["top5"] or n["experts"] != c["experts"]:
            identical = False
        print(f"  pair {i+1}: custom {c['wall_ms']:.0f} ms | native {n['wall_ms']:.0f} ms "
              f"| l2 {c['final_hidden_l2']:.6f} vs {n['final_hidden_l2']:.6f}")

    cm, nm = st.median(custom_ms), st.median(native_ms)
    result = {
        "custom_median_ms": cm,
        "native_median_ms": nm,
        "speedup": cm / nm,
        "saved_ms": cm - nm,
        "top5_and_routing_identical": identical,
        "custom_top5": warm["top5"],
        "native_top5": first_native["top5"],
        "custom_final_hidden_l2": warm["final_hidden_l2"],
        "native_final_hidden_l2": first_native["final_hidden_l2"],
        "custom_ms_all": custom_ms,
        "native_ms_all": native_ms,
        "resident_gib": resident.stats["bytes_resident"] / 2**30,
    }
    print(f"\ncustom {cm:.0f} ms | native {nm:.0f} ms | {cm/nm:.3f}x "
          f"| saved {cm-nm:.0f} ms | routing+top5 identical: {identical}")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
