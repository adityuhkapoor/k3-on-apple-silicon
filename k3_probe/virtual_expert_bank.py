"""Projection-view contract for a future virtual expert bank.

The native prototype is currently disabled because MLX cannot safely adopt its
mmap arena on this host. These views remain model-free metadata checks only;
they must not be used to claim runtime speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import mlx.core as mx


@dataclass(frozen=True)
class ProjectionSpec:
    name: str
    offset: int
    rows: int
    columns: int


EXPERT_BYTES = 17_547_264
PROJECTIONS = (
    ProjectionSpec("w1_packed", 0, 3072, 1792),
    ProjectionSpec("w1_scale", 5_505_024, 3072, 112),
    ProjectionSpec("w2_packed", 5_849_088, 3584, 1536),
    ProjectionSpec("w2_scale", 11_354_112, 3584, 96),
    ProjectionSpec("w3_packed", 11_698_176, 3072, 1792),
    ProjectionSpec("w3_scale", 17_203_200, 3072, 112),
)


def projection_views(base: mx.array, positions: int) -> Mapping[str, mx.array]:
    """Return [positions, 16, rows, cols] metadata-only views.

    The base is a uint8 array over the native arena. Strides are expressed in
    uint8 elements, with one complete expert record between adjacent slots.
    """
    if isinstance(positions, bool) or not isinstance(positions, int) or not 0 < positions <= 8:
        raise ValueError("positions must be in 1..8")
    slots = positions * 16
    if base.dtype != mx.uint8 or base.ndim != 1 or base.size < slots * EXPERT_BYTES:
        raise ValueError("base does not cover the requested virtual slot arena")
    result = {}
    for spec in PROJECTIONS:
        flat = mx.as_strided(
            base,
            shape=(slots, spec.rows, spec.columns),
            strides=(EXPERT_BYTES, spec.columns, 1),
            offset=spec.offset,
        )
        result[spec.name] = mx.reshape(flat, (positions, 16, spec.rows, spec.columns))
    return result


__all__ = ["EXPERT_BYTES", "PROJECTIONS", "ProjectionSpec", "projection_views"]
