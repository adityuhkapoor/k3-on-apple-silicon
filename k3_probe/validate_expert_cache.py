"""Measure the expert cache: bit-identical check, interleaved A/B, capacity sweep.

Loads resident weights ONCE, then runs every configuration against them, so a
sweep costs seconds per config instead of a fresh ~150 s load each time.

Runs are INTERLEAVED (off, on, off, on) rather than grouped, because the OS page
cache warms between runs and would otherwise flatter whichever configuration
went second. A cold expert read measures 2.44 ms against 0.93 ms warm.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import mlx.core as mx

import benchmark_token_window
from benchmark_multilayer import CACHE
from expert_cache import create_expert_cache
from generate_token import TOTAL_LAYERS, apply_exit_path, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import ResidentWeightCache, install_residency_patches

BOS = 163584


def one_token(token_id: int, cache_dir: Path, top_k: int, cache, tokenizer) -> dict:
    started = time.perf_counter()
    window = benchmark_token_window.run_window(
        token_id, cache_dir, TOTAL_LAYERS - 1, top_k=top_k, expert_cache=cache
    )
    logits, exit_info = apply_exit_path(
        window["hidden"], window["block_residual"], cache_dir
    )
    mx.eval(logits)
    wall = (time.perf_counter() - started) * 1000
    records = window["records"]
    return {
        "wall_ms": wall,
        "final_hidden_l2": float(records[-1]["output_l2"]),
        "top5": [c["token_id"] for c in top_candidates(logits, tokenizer, 5)],
        "experts": {r["layer"]: list(r.get("chosen_experts", [])) for r in records
                    if r.get("chosen_experts")},
        "hidden": window["hidden"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--token-id", type=int, default=BOS)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-resident-gib", type=float, default=62.0)
    parser.add_argument("--capacities-gib", type=str, default="4,8,12")
    parser.add_argument(
        "--policy",
        choices=("lru", "heuristic", "layer_heuristic"),
        default="lru",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    result: dict = {"status": "running", "capacities_gib": args.capacities_gib}

    print(f"loading resident weights (ceiling {args.max_resident_gib} GiB)...")
    t0 = time.perf_counter()
    resident = ResidentWeightCache(
        max_resident_bytes=int(args.max_resident_gib * 2**30), log=lambda *a: None
    )
    install_residency_patches(resident)
    tokenizer = load_tokenizer(args.cache)
    warm = one_token(args.token_id, args.cache, args.top_k, None, tokenizer)
    load_s = time.perf_counter() - t0
    print(f"ready in {load_s:.1f}s | resident {resident.stats["bytes_resident"]/2**30:.2f} GiB")
    result["load_s"] = load_s
    result["resident_gib"] = resident.stats["bytes_resident"] / 2**30
    result["resident_stats"] = dict(resident.stats)

    reference = {"final_hidden_l2": warm["final_hidden_l2"], "top5": warm["top5"],
                 "experts": warm["experts"]}
    result["reference"] = {k: v for k, v in reference.items() if k != "experts"}

    caps = [float(c) for c in args.capacities_gib.split(",")]
    rows = []
    for cap in caps:
        print(f"\n=== capacity {cap} GiB ===")
        cache = create_expert_cache(
            True, capacity_gib=cap, policy=args.policy, log=lambda *a: None
        )
        # Fill the cache first: the first run with an empty cache pays
        # allocation and eviction bookkeeping that a steady-state run does
        # not, and that fill cost otherwise dominates a small sample.
        fill = one_token(args.token_id, args.cache, args.top_k, cache, tokenizer)
        print(f"  (cache-fill run, excluded: {fill['wall_ms']:.0f} ms)")
        off_ms, on_ms = [], []
        identical = True
        for i in range(args.repeats):
            r_off = one_token(args.token_id, args.cache, args.top_k, None, tokenizer)
            off_ms.append(r_off["wall_ms"])
            r_on = one_token(args.token_id, args.cache, args.top_k, cache, tokenizer)
            on_ms.append(r_on["wall_ms"])
            if (r_on["final_hidden_l2"] != reference["final_hidden_l2"]
                    or r_on["top5"] != reference["top5"]
                    or r_on["experts"] != reference["experts"]):
                identical = False
            print(f"  pair {i+1}: off {r_off['wall_ms']:.0f} ms | on {r_on['wall_ms']:.0f} ms")
        summary = cache.summary()
        row = {
            "capacity_gib": cap,
            "off_median_ms": st.median(off_ms),
            "on_median_ms": st.median(on_ms),
            "speedup": st.median(off_ms) / st.median(on_ms),
            "bit_identical": identical,
            "cache_summary": summary,
            "active_gib_after": mx.get_active_memory() / 2**30,
        }
        rows.append(row)
        print(f"  -> off {row['off_median_ms']:.0f} ms | on {row['on_median_ms']:.0f} ms "
              f"| {row['speedup']:.3f}x | identical={identical}")

    result["rows"] = rows
    result["status"] = "complete"
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
