#!/usr/bin/env python3
"""Analyze a multi-token routing trace (from trace_routes.py) for expert
working-set size and LRU cache-hit behaviour.

NOTE ON THE FILENAME: `analyze_working_set.py` already exists in this
directory, but it is a memory-budget/SSD-capacity scenario calculator (KDA
state size, MLA cache size, expert-slot-count what-if tables) -- unrelated to
analyzing an actual routing trace. Rather than silently repurpose or destroy
that prior work, this is a new, separate file that does what this task
actually asked for: real trace-derived working-set and cache-hit analysis.

WHAT THIS ANSWERS (see trace_routes.py for how the trace was generated):
  - unique experts touched per layer across the whole trace vs. 896 available
    and vs. 16 used per token
  - reuse rate: for each token after the first, what fraction of its 16
    experts (per layer) had already appeared in an earlier token
  - simulated per-layer LRU cache hit rate for a range of cache sizes,
    expressed in experts-per-layer AND in GiB (using the REAL measured
    average packed-expert size read from the checkpoint's tensor headers,
    not an assumed constant)
  - bytes still needing to be read from SSD per token at each cache size
  - whether reuse differs by layer depth (early/mid/late)
  - whether high-route-weight experts are reused more than low-weight ones

HONESTY: a 32-64 token trace is small. All numbers below are exactly that:
observations from one short, single-topic sequence of one kind of content
(and, per the run, possibly not even genuinely autoregressive -- see the
`autoregressive` field echoed from the trace). They are not a general
"K3 expert cache hit rate" and must not be extrapolated to "typical use".
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import OrderedDict
from pathlib import Path


GIB = 2**30
MIB = 2**20
TOTAL_EXPERTS_PER_LAYER = 896
EXPERTS_PER_TOKEN = 16
CACHE_SIZES_EXPERTS = (16, 32, 64, 128, 256, 896)
WEIGHT_RANK_BUCKETS = (
    ("top_4", range(0, 4)),
    ("mid_low_4", range(4, 8)),
    ("mid_high_4", range(8, 12)),
    ("bottom_4", range(12, 16)),
)


# ---------------------------------------------------------------------------
# Real average packed-expert size, measured from the checkpoint (not assumed).
# ---------------------------------------------------------------------------


def measure_average_expert_bytes(cache_dir: Path, sample_layers: tuple[int, ...]) -> dict:
    """Read only the safetensors JSON header (no tensor data) for every
    expert's w1/w2/w3 packed weight + scale in a sample of layers, and
    average their real on-disk byte sizes. Earlier interactive spot-checks
    across layers 1/30/60/91 showed every one of the 896 experts is exactly
    the same size in every layer (uniform MXFP4 packing), so a small layer
    sample is sufficient to get an exact, checkpoint-measured figure -- this
    function still measures it fresh here rather than hardcoding that
    result, and reports the observed min/max so any non-uniformity would be
    visible.
    """
    from safetensor_reader import SafeTensorShard  # local import: analysis-only dep

    sizes = []
    for layer in sample_layers:
        path = cache_dir / f"model-{layer + 1:05d}-of-000096.safetensors"
        if not path.exists():
            continue
        shard = SafeTensorShard(path)
        prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts"
        for expert in range(TOTAL_EXPERTS_PER_LAYER):
            total = 0
            for proj in ("w1", "w2", "w3"):
                for suffix in ("weight_packed", "weight_scale"):
                    info = shard.info(f"{prefix}.{expert}.{proj}.{suffix}")
                    total += info.end - info.start
            sizes.append(total)
    if not sizes:
        raise RuntimeError(f"could not measure any expert sizes under {cache_dir}")
    return {
        "sampled_layers": list(sample_layers),
        "sampled_expert_count": len(sizes),
        "average_bytes": statistics.mean(sizes),
        "average_mib": statistics.mean(sizes) / MIB,
        "min_mib": min(sizes) / MIB,
        "max_mib": max(sizes) / MIB,
        "uniform_across_sample": min(sizes) == max(sizes),
    }


# ---------------------------------------------------------------------------
# Trace loading / reshaping.
# ---------------------------------------------------------------------------


def load_trace(trace_path: Path) -> dict:
    return json.loads(trace_path.read_text())


def routes_by_layer(trace: dict) -> dict[int, list[list[int]]]:
    """layer -> [token0's 16 chosen experts (sorted desc by weight), token1's, ...]"""
    by_layer: dict[int, list[list[int]]] = {}
    for token in trace["tokens"]:
        for layer_record in token["layers"]:
            by_layer.setdefault(layer_record["layer"], []).append(layer_record["chosen_experts"])
    return by_layer


def weights_by_layer(trace: dict) -> dict[int, list[list[float]]]:
    by_layer: dict[int, list[list[float]]] = {}
    for token in trace["tokens"]:
        for layer_record in token["layers"]:
            by_layer.setdefault(layer_record["layer"], []).append(layer_record["route_weights"])
    return by_layer


# ---------------------------------------------------------------------------
# Unique-experts-touched.
# ---------------------------------------------------------------------------


def unique_experts_report(routes: dict[int, list[list[int]]]) -> dict:
    per_layer = {}
    all_unique_counts = []
    for layer, token_routes in sorted(routes.items()):
        touched = set()
        for route in token_routes:
            touched.update(route)
        per_layer[layer] = {
            "unique_experts_touched": len(touched),
            "of_896_available": len(touched) / TOTAL_EXPERTS_PER_LAYER,
            "tokens_seen": len(token_routes),
            "experts_per_token": EXPERTS_PER_TOKEN,
        }
        all_unique_counts.append(len(touched))
    return {
        "per_layer": per_layer,
        "mean_unique_experts_per_layer": statistics.mean(all_unique_counts),
        "min_unique_experts_per_layer": min(all_unique_counts),
        "max_unique_experts_per_layer": max(all_unique_counts),
    }


# ---------------------------------------------------------------------------
# Unbounded "seen-before" reuse rate (infinite cache, no eviction).
# ---------------------------------------------------------------------------


def seen_before_reuse(routes: dict[int, list[list[int]]]) -> dict:
    """For each token after the first (per layer), what fraction of its 16
    experts had appeared in ANY strictly earlier token at that layer.
    """
    per_layer = {}
    per_token_fraction_all_layers: list[list[float]] = []
    for layer, token_routes in sorted(routes.items()):
        seen: set[int] = set()
        fractions = []
        for idx, route in enumerate(token_routes):
            if idx == 0:
                seen.update(route)
                continue
            reused = sum(1 for expert in route if expert in seen)
            fractions.append(reused / len(route))
            seen.update(route)
        per_layer[layer] = {
            "mean_reuse_fraction": statistics.mean(fractions) if fractions else None,
            "tokens_after_first": len(fractions),
            "per_token_fraction": fractions,
        }
        per_token_fraction_all_layers.append(fractions)
    overall = [f for layer_fractions in per_token_fraction_all_layers for f in layer_fractions]
    return {
        "per_layer": per_layer,
        "overall_mean_reuse_fraction": statistics.mean(overall) if overall else None,
        "overall_stdev_reuse_fraction": statistics.pstdev(overall) if len(overall) > 1 else None,
        "note": (
            "Fraction of a token's 16 chosen experts (per layer) that some "
            "EARLIER token in this trace also chose at that same layer -- an "
            "infinite-cache, no-eviction measure of raw repeat-usage, distinct "
            "from the bounded LRU hit rates below."
        ),
    }


def reuse_by_depth(routes: dict[int, list[list[int]]]) -> dict:
    """Bucket layers into early/mid/late thirds (by traced layer index) and
    report the mean unbounded seen-before reuse fraction per bucket."""
    layers_sorted = sorted(routes.keys())
    n = len(layers_sorted)
    third = max(1, n // 3)
    buckets = {
        "early": layers_sorted[:third],
        "mid": layers_sorted[third : 2 * third],
        "late": layers_sorted[2 * third :],
    }
    reuse = seen_before_reuse(routes)["per_layer"]
    report = {}
    for name, layer_list in buckets.items():
        fractions = [
            reuse[layer]["mean_reuse_fraction"]
            for layer in layer_list
            if reuse[layer]["mean_reuse_fraction"] is not None
        ]
        report[name] = {
            "layers": layer_list,
            "mean_reuse_fraction": statistics.mean(fractions) if fractions else None,
        }
    return report


def reuse_by_route_weight_rank(
    routes: dict[int, list[list[int]]],
) -> dict:
    """chosen_experts within each token/layer is already sorted descending by
    route weight (rank 0 = highest weight). For each weight-rank bucket,
    what fraction of tokens-after-the-first reused an expert already seen at
    that same rank position, at that layer, in an earlier token? Aggregated
    across all layers and tokens. This tests whether top-weighted experts
    are more stable (reused more) than low-weight ones.
    """
    bucket_hits = {name: 0 for name, _ in WEIGHT_RANK_BUCKETS}
    bucket_total = {name: 0 for name, _ in WEIGHT_RANK_BUCKETS}
    for layer, token_routes in routes.items():
        seen: set[int] = set()
        for idx, route in enumerate(token_routes):
            if idx > 0:
                for name, rank_range in WEIGHT_RANK_BUCKETS:
                    for rank in rank_range:
                        if rank >= len(route):
                            continue
                        expert = route[rank]
                        bucket_total[name] += 1
                        if expert in seen:
                            bucket_hits[name] += 1
            seen.update(route)
    report = {}
    for name, _ in WEIGHT_RANK_BUCKETS:
        total = bucket_total[name]
        report[name] = {
            "reuse_fraction": (bucket_hits[name] / total) if total else None,
            "sample_size": total,
        }
    return report


# ---------------------------------------------------------------------------
# Bounded LRU simulation.
# ---------------------------------------------------------------------------


def simulate_lru(token_routes: list[list[int]], capacity: int) -> dict:
    cache: OrderedDict[int, None] = OrderedDict()
    hits = misses = 0
    hits_by_token = []
    for route in token_routes:
        route_hits = 0
        for expert in route:
            if expert in cache:
                hits += 1
                route_hits += 1
                cache.move_to_end(expert)
            else:
                misses += 1
                cache[expert] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
        hits_by_token.append(route_hits)
    return {
        "capacity": capacity,
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / max(1, hits + misses),
        "hits_by_token": hits_by_token,
    }


def lru_cache_table(
    routes: dict[int, list[list[int]]], avg_expert_bytes: float, num_moe_layers: int
) -> list[dict]:
    """One row per cache-size-in-experts-per-layer, with GiB (this capacity
    replicated identically in every one of num_moe_layers layers -- the same
    convention already used by simulate_expert_cache.py's older scenario
    tables) and the resulting average bytes still read per token from SSD.
    """
    rows = []
    for capacity in CACHE_SIZES_EXPERTS:
        per_layer_results = {
            layer: simulate_lru(token_routes, min(capacity, TOTAL_EXPERTS_PER_LAYER))
            for layer, token_routes in routes.items()
        }
        total_hits = sum(r["hits"] for r in per_layer_results.values())
        total_misses = sum(r["misses"] for r in per_layer_results.values())
        overall_hit_rate = total_hits / max(1, total_hits + total_misses)

        # Average per-token misses per layer, then scaled to bytes still
        # needing an SSD read for one token across all traced MoE layers.
        avg_misses_per_token_per_layer = []
        for layer, result in per_layer_results.items():
            hits_by_token = result["hits_by_token"]
            if not hits_by_token:
                continue
            misses_by_token = [EXPERTS_PER_TOKEN - h for h in hits_by_token]
            avg_misses_per_token_per_layer.append(statistics.mean(misses_by_token))
        mean_misses_per_token_per_layer = (
            statistics.mean(avg_misses_per_token_per_layer)
            if avg_misses_per_token_per_layer
            else 0.0
        )
        bytes_per_token_per_layer = mean_misses_per_token_per_layer * avg_expert_bytes
        bytes_per_token_all_layers = bytes_per_token_per_layer * num_moe_layers

        rows.append(
            {
                "capacity_experts_per_layer": capacity,
                "capacity_gib_all_layers": capacity * avg_expert_bytes * num_moe_layers / GIB,
                "overall_hit_rate": overall_hit_rate,
                "mean_misses_per_token_per_layer": mean_misses_per_token_per_layer,
                "bytes_still_read_per_token_per_layer": bytes_per_token_per_layer,
                "bytes_still_read_per_token_all_layers": bytes_per_token_all_layers,
                "mib_still_read_per_token_all_layers": bytes_per_token_all_layers / MIB,
            }
        )
    return rows


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace", type=Path, default=Path("benchmark_results/route_trace_2026-07-28.json")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
    )
    parser.add_argument(
        "--json", type=Path, default=Path("benchmark_results/expert_working_set_2026-07-28.json")
    )
    parser.add_argument(
        "--expert-size-sample-layers", type=int, nargs="+", default=[1, 30, 60, 91]
    )
    args = parser.parse_args()

    trace = load_trace(args.trace)
    routes = routes_by_layer(trace)
    num_moe_layers = len(routes)
    num_tokens = len(trace["tokens"])

    expert_size = measure_average_expert_bytes(args.cache, tuple(args.expert_size_sample_layers))
    avg_expert_bytes = expert_size["average_bytes"]

    unique = unique_experts_report(routes)
    reuse = seen_before_reuse(routes)
    depth = reuse_by_depth(routes)
    by_weight_rank = reuse_by_route_weight_rank(routes)
    lru_table = lru_cache_table(routes, avg_expert_bytes, num_moe_layers)

    sample_size_warning = (
        f"SMALL-SAMPLE WARNING: this analysis covers only {num_tokens} token(s) "
        f"over {num_moe_layers} MoE layer(s), from ONE sequence of ONE kind of "
        "content. Every number below is an observation from that single short "
        "run, NOT a general K3 expert-cache-hit-rate estimate. Do not "
        "extrapolate to 'typical use' -- a different prompt, language, domain, "
        "or longer context could show very different reuse."
    )
    if not trace.get("autoregressive", False):
        sample_size_warning += (
            " ADDITIONALLY: the underlying trace is NOT autoregressive (see "
            "trace_routes.py fallback) -- these tokens have no shared "
            "attention-state dependency, so reuse/hit-rate numbers here are "
            "even weaker evidence about real sequential generation behaviour."
        )

    result = {
        "warning": sample_size_warning,
        "source_trace": str(args.trace),
        "trace_autoregressive": trace.get("autoregressive"),
        "trace_aborted": trace.get("aborted"),
        "num_tokens_analyzed": num_tokens,
        "num_moe_layers_analyzed": num_moe_layers,
        "experts_per_token": EXPERTS_PER_TOKEN,
        "total_experts_per_layer": TOTAL_EXPERTS_PER_LAYER,
        "measured_average_expert_size": expert_size,
        "unique_experts_touched": unique,
        "seen_before_reuse_rate": reuse,
        "reuse_by_layer_depth": depth,
        "reuse_by_route_weight_rank": by_weight_rank,
        "lru_cache_table": lru_table,
    }

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")

    print(sample_size_warning)
    print(
        f"tokens_analyzed={num_tokens} moe_layers_analyzed={num_moe_layers} "
        f"measured_avg_expert_mib={expert_size['average_mib']:.4f} "
        f"(min={expert_size['min_mib']:.4f} max={expert_size['max_mib']:.4f} "
        f"uniform={expert_size['uniform_across_sample']})"
    )
    print(
        f"unique_experts_per_layer: mean={unique['mean_unique_experts_per_layer']:.1f} "
        f"min={unique['min_unique_experts_per_layer']} max={unique['max_unique_experts_per_layer']} "
        f"(of {TOTAL_EXPERTS_PER_LAYER} available, {EXPERTS_PER_TOKEN} used/token)"
    )
    print(
        f"overall seen-before reuse rate (infinite cache) = "
        f"{reuse['overall_mean_reuse_fraction']:.4f}"
        if reuse["overall_mean_reuse_fraction"] is not None
        else "overall seen-before reuse rate: n/a (only 1 token)"
    )
    print("reuse by depth:", {k: v["mean_reuse_fraction"] for k, v in depth.items()})
    print(
        "reuse by route-weight rank:",
        {k: v["reuse_fraction"] for k, v in by_weight_rank.items()},
    )
    print("capacity(experts/layer)  capacity(GiB, all layers)  hit_rate  MiB_still_read/token(all layers)")
    for row in lru_table:
        print(
            f"{row['capacity_experts_per_layer']:6d}  "
            f"{row['capacity_gib_all_layers']:10.2f}  "
            f"{100 * row['overall_hit_rate']:7.2f}%  "
            f"{row['mib_still_read_per_token_all_layers']:10.1f}"
        )
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
