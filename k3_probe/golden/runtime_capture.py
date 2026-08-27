"""Canonical capture helpers for the opt-in warm golden-trace command.

This module is deliberately separate from the normal inference path.  It
materializes MLX arrays, preserves their dtype, creates explicit contiguous
little-endian host copies, and delegates all digest construction to the
canonical verifier primitives.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any, Iterable, Mapping

import mlx.core as mx
import numpy as np

from . import canonical


class RuntimeCaptureError(ValueError):
    pass


def materialize(array: Any) -> np.ndarray:
    """Return an evaluated, C-contiguous, explicitly little-endian host copy."""
    mx.eval(array)
    host = np.asarray(array)
    if host.dtype.kind not in "biuf":
        raise RuntimeCaptureError(f"unsupported runtime dtype: {host.dtype!r}")
    little = host.dtype.newbyteorder("<") if host.dtype.itemsize > 1 else host.dtype
    return np.array(host, dtype=little, order="C", copy=True)


def array_record(field_name: str, index: tuple[int, ...], array: Any) -> dict:
    host = materialize(array)
    return {
        "dtype": host.dtype.str,
        "shape": list(host.shape),
        "sha256": canonical.canonical_array_digest(field_name, index, host),
    }


def _state_components(state: Any) -> Iterable[tuple[str, Any]]:
    if not is_dataclass(state):
        raise RuntimeCaptureError(f"unsupported recurrent state type: {type(state)!r}")
    for field in fields(state):
        value = getattr(state, field.name)
        if value is None:
            raise RuntimeCaptureError(
                f"null recurrent-state component {type(state).__name__}.{field.name}"
            )
        yield field.name, value


def recurrent_state_root(
    states_by_layer: Mapping[int, Any],
    *,
    state_kind: str,
    step: int,
) -> str:
    """Hash all matching KDA or MLA state components in layer/component order."""
    leaves: list[bytes] = []
    for layer in sorted(states_by_layer):
        state = states_by_layer[layer]
        class_name = type(state).__name__
        is_match = class_name == "KDAState" if state_kind == "kda" else class_name in {
            "MLAState",
            "MLALatentState",
        }
        if not is_match:
            continue
        for component_name, array in _state_components(state):
            host = materialize(array)
            digest = canonical.canonical_array_digest(
                component_name, (step, layer), host
            )
            leaves.append(
                canonical.component_leaf_preimage(
                    layer_index=layer,
                    state_type=state_kind,
                    component_name=component_name,
                    dtype=host.dtype.str,
                    shape=list(host.shape),
                    digest_hex=digest,
                )
            )
    if not leaves:
        raise RuntimeCaptureError(f"no {state_kind} recurrent-state components captured")
    return canonical.merkle_root(leaves)


def routes_root(layer_records: Iterable[Mapping[str, Any]], *, step: int) -> str:
    """Bind exact ordered expert IDs and float32 route-weight bytes per MoE layer."""
    leaves: list[bytes] = []
    for record in layer_records:
        if "chosen_experts" not in record:
            continue
        layer = int(record["layer"])
        ids = np.asarray(
            record.get("compute_chosen_experts", record["chosen_experts"]),
            dtype="<i4",
        )
        weights = np.asarray(
            record.get("compute_route_weights", record["route_weights"]),
            dtype="<f4",
        )
        if ids.shape != weights.shape:
            raise RuntimeCaptureError(
                f"route ids/weights shape mismatch at layer {layer}: "
                f"{ids.shape} != {weights.shape}"
            )
        for name, array in (("expert_ids", ids), ("routing_weights", weights)):
            array = np.ascontiguousarray(array)
            digest = canonical.canonical_array_digest(name, (step, layer), array)
            leaves.append(
                canonical.component_leaf_preimage(
                    layer_index=layer,
                    state_type="routes",
                    component_name=name,
                    dtype=array.dtype.str,
                    shape=list(array.shape),
                    digest_hex=digest,
                )
            )
    if not leaves:
        raise RuntimeCaptureError("no routed-expert records captured")
    return canonical.merkle_root(leaves)


def execution_sites(
    layer_records: Iterable[Mapping[str, Any]], *, direct_grouped: bool
) -> list[dict]:
    """Report execution from observed layer records, never from the request flag alone."""
    sites = []
    for record in layer_records:
        if "chosen_experts" not in record:
            continue
        observed_direct = record.get("direct_grouped_expert_ingestion") is True
        sites.append(
            {
                "layer": int(record["layer"]),
                "fill_count": int(observed_direct),
                "compute_count": 1,
                "fallback_count": int(direct_grouped and not observed_direct),
            }
        )
    return sites
