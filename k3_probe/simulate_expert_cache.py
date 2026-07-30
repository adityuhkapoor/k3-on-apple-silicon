#!/usr/bin/env python3
"""LRU cache simulator for router traces stored as JSON lists of expert IDs."""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path


def simulate(routes: list[list[int]], capacity: int) -> dict:
    cache: OrderedDict[int, None] = OrderedDict()
    hits = misses = 0
    per_route = []
    for route in routes:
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
        per_route.append(route_hits)
    return {
        "capacity": capacity,
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / max(1, hits + misses),
        "hits_per_route": per_route,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    base_routes = [json.loads(path.read_text())["chosen_experts"] for path in args.traces]
    routes = base_routes * args.repeat
    results = [simulate(routes, capacity) for capacity in (16, 24, 32, 48, 64)]
    document = {
        "source_files": [str(path) for path in args.traces],
        "source_route_count": len(base_routes),
        "repetitions": args.repeat,
        "warning": (
            "This repeats a tiny synthetic Layer 1 probe. It validates simulator "
            "mechanics and gives observed overlap, but is not a full-model cache prediction."
        ),
        "source_route_overlap": len(set(base_routes[0]).intersection(base_routes[1]))
        if len(base_routes) > 1
        else None,
        "results": results,
    }
    for row in results:
        print(
            f"capacity={row['capacity']:2d} hits={row['hits']:4d} "
            f"misses={row['misses']:4d} hit_rate={100 * row['hit_rate']:.2f}%"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
