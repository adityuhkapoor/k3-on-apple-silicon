"""Optional zero-copy native ingestion for fixed-size K3 routed experts.

The extension is deliberately optional and the production default remains
off.  Import failure is reported by :func:`available`; callers requesting
the path explicitly receive a diagnostic exception rather than silently
changing benchmark semantics.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx

from safetensor_reader import SafeTensorShard


EXPERT_BYTES = 17_547_264
_KEYS = (
    "w1_packed",
    "w1_scale",
    "w2_packed",
    "w2_scale",
    "w3_packed",
    "w3_scale",
)

try:
    import external_expert_reader as _native
except ImportError as exc:
    _native = None
    _IMPORT_ERROR: Exception | None = exc
else:
    _IMPORT_ERROR = None


class _Plan(NamedTuple):
    absolute_start: int
    absolute_end: int


def available() -> bool:
    return _native is not None


def import_error() -> Exception | None:
    return _IMPORT_ERROR


@lru_cache(maxsize=None)
def _plan_for(
    shard: SafeTensorShard, expert: int, experts_prefix: str
) -> _Plan:
    spans = []
    for projection in ("w1", "w2", "w3"):
        for kind in ("packed", "scale"):
            info = shard.info(
                f"{experts_prefix}.{expert}.{projection}.weight_{kind}"
            )
            spans.append(
                (
                    shard.data_start + info.start,
                    shard.data_start + info.end,
                )
            )
    spans.sort()
    if any(left[1] != right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError(
            f"expert {expert} in {shard.path} is not one contiguous record"
        )
    start, end = spans[0][0], spans[-1][1]
    if end - start != EXPERT_BYTES:
        raise ValueError(
            f"expert {expert} in {shard.path} is {end-start:,} bytes, "
            f"expected {EXPERT_BYTES:,}"
        )
    return _Plan(start, end)


def read_external_expert(
    shard: SafeTensorShard,
    expert: int,
    experts_prefix: str,
) -> tuple[mx.array, ...]:
    """Read one expert into six U8 arrays; safe to execute on an I/O worker."""
    if _native is None:
        raise RuntimeError(
            "external expert ingestion requested but native extension is "
            f"unavailable: {_IMPORT_ERROR}"
        )
    plan = _plan_for(shard, expert, experts_prefix)
    return _native.pread_expert(shard.fileno(), plan.absolute_start)


def external_expert_arrays(
    values: tuple[mx.array, ...],
) -> dict[str, mx.array]:
    """Build packed dtype views on the consuming/main MLX thread."""
    arrays = dict(zip(_KEYS, values, strict=True))
    for key in ("w1_packed", "w2_packed", "w3_packed"):
        arrays[key] = arrays[key].view(mx.uint32)
    return arrays


def load_external_packed_expert(
    shard: SafeTensorShard,
    expert: int,
    experts_prefix: str,
) -> dict[str, mx.array]:
    """Synchronous convenience wrapper for callers already on the MLX thread."""
    return external_expert_arrays(
        read_external_expert(shard, expert, experts_prefix)
    )


def stats() -> dict:
    return dict(_native.stats()) if _native is not None else {"available": False}


def reset_stats() -> None:
    if _native is None:
        raise RuntimeError("external expert reader is unavailable")
    _native.reset_stats()
