"""Experimental grouped Metal gate/up/SiLU candidate.

This is intentionally harness-only. It groups the 16 selected experts into
one Metal dispatch for gate/up and produces the clipped SiLU product directly,
then uses the unchanged production MLX down projections and ordered reduction.
There is no fallback path.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from ..models import CandidateMetadata
from .production_mlx import ExpertRecordError, _ordered_records

CANDIDATE_NAME = "metal_grouped_gate_up"
EXPERT_COUNT = 16
SUPPORTED_ROWS_PER_GROUP = (32, 64, 128)

METADATA = CandidateMetadata(
    name=CANDIDATE_NAME,
    supported_hardware=frozenset({"apple_silicon_mlx"}),
    supported_shapes=((3584,), (1, 3584)),
    supported_weight_formats=frozenset({"mxfp4_packed"}),
    configuration_options={"rows_per_group": SUPPORTED_ROWS_PER_GROUP},
    implementation_version="0.1.0",
)

_HEADER = r"""
METAL_FUNC float k3_fp4_value(uchar nibble) {
    uchar magnitude = nibble & 7;
    float value;
    switch (magnitude) {
        case 0: value = 0.0f; break;
        case 1: value = 0.5f; break;
        case 2: value = 1.0f; break;
        case 3: value = 1.5f; break;
        case 4: value = 2.0f; break;
        case 5: value = 3.0f; break;
        case 6: value = 4.0f; break;
        default: value = 6.0f; break;
    }
    return (nibble & 8) ? -value : value;
}
"""


@lru_cache(maxsize=None)
def _gate_up_kernel(
    experts: int,
    rows: int,
    packed_columns: int,
    rows_per_group: int,
):
    import mlx.core as mx

    groups = packed_columns // 16
    source = f"""
        uint flat_row = thread_position_in_grid.x;
        if (flat_row >= {experts * rows}) return;
        uint expert = flat_row / {rows};
        uint row = flat_row - expert * {rows};
        uint packed_base = (expert * {rows} + row) * {packed_columns};
        uint scale_base = (expert * {rows} + row) * {groups};
        float gate = 0.0f;
        float up = 0.0f;
        for (uint group = 0; group < {groups}; ++group) {{
            float gate_scale =
                metal::exp2(float(gate_scales[scale_base + group]) - 127.0f);
            float up_scale =
                metal::exp2(float(up_scales[scale_base + group]) - 127.0f);
            uint first_byte = group * 16;
            for (uint within = 0; within < 16; ++within) {{
                uint byte_column = first_byte + within;
                uchar gate_byte = gate_packed[packed_base + byte_column];
                uchar up_byte = up_packed[packed_base + byte_column];
                uint input_column = byte_column * 2;
                float x0 = float(x[input_column]);
                float x1 = float(x[input_column + 1]);
                gate += x0 * k3_fp4_value(gate_byte & 15) * gate_scale;
                gate += x1 * k3_fp4_value(gate_byte >> 4) * gate_scale;
                up += x0 * k3_fp4_value(up_byte & 15) * up_scale;
                up += x1 * k3_fp4_value(up_byte >> 4) * up_scale;
            }}
        }}
        float clipped_gate = 4.0f * metal::tanh(gate / 4.0f);
        float sigmoid_gate = 1.0f / (1.0f + metal::exp(-gate));
        float clipped_up = 25.0f * metal::tanh(up / 25.0f);
        activated[flat_row] = clipped_gate * sigmoid_gate * clipped_up;
    """
    return mx.fast.metal_kernel(
        name=(
            f"k3_grouped_gate_up_silu_{experts}_{rows}_"
            f"{packed_columns}_{rows_per_group}"
        ),
        input_names=[
            "x",
            "gate_packed",
            "gate_scales",
            "up_packed",
            "up_scales",
        ],
        output_names=["activated"],
        source=source,
        header=_HEADER,
    )


class MetalGroupedGateUpCandidate:
    """Stateful candidate caching only prepared, stacked weight buffers."""

    metadata = {
        "name": CANDIDATE_NAME,
        "implementation_version": METADATA.implementation_version,
        "fallback_used": False,
    }

    def __init__(self) -> None:
        self._prepared: dict[tuple[int, ...], tuple[Any, Any, Any, Any]] = {}

    @staticmethod
    def _validate_records(records: Sequence[Any]) -> tuple[int, int]:
        if len(records) != EXPERT_COUNT:
            raise ExpertRecordError(
                f"{CANDIDATE_NAME} requires exactly {EXPERT_COUNT} experts"
            )
        required = {
            f"{projection}_{kind}"
            for projection in ("w1", "w2", "w3")
            for kind in ("packed", "scale")
        }
        for record in records:
            if set(record) != required:
                raise ExpertRecordError("expert tensor schema mismatch")
        rows, packed_columns = records[0]["w1_packed"].shape
        expected_packed = (rows, packed_columns)
        expected_scale = (rows, packed_columns // 16)
        for record in records:
            if (
                tuple(record["w1_packed"].shape) != expected_packed
                or tuple(record["w3_packed"].shape) != expected_packed
                or tuple(record["w1_scale"].shape) != expected_scale
                or tuple(record["w3_scale"].shape) != expected_scale
            ):
                raise ExpertRecordError("gate/up expert shapes are not uniform")
        return int(rows), int(packed_columns)

    def _stacked(self, records: Sequence[Any]) -> tuple[Any, Any, Any, Any]:
        import mlx.core as mx

        key = tuple(
            id(record[name])
            for record in records
            for name in ("w1_packed", "w1_scale", "w3_packed", "w3_scale")
        )
        prepared = self._prepared.get(key)
        if prepared is None:
            prepared = tuple(
                mx.stack([record[name] for record in records])
                for name in ("w1_packed", "w1_scale", "w3_packed", "w3_scale")
            )
            mx.eval(*prepared)
            self._prepared[key] = prepared
        return prepared

    def __call__(
        self,
        hidden_state: Any,
        expert_records: Any,
        expert_ids: Sequence[int],
        routing_scores: Any,
        *,
        rows_per_group: int = 64,
    ) -> Any:
        import mlx.core as mx
        from benchmark_moe_packed import situ
        from benchmark_packed_expert import _mxfp4_matvec

        del situ  # The Metal source expands the exact production expression.
        if rows_per_group not in SUPPORTED_ROWS_PER_GROUP:
            raise ValueError(
                f"rows_per_group must be one of {SUPPORTED_ROWS_PER_GROUP}"
            )
        records = _ordered_records(expert_records, expert_ids)
        rows, packed_columns = self._validate_records(records)
        scores = np.asarray(routing_scores)
        if scores.shape != (EXPERT_COUNT,) or not np.all(np.isfinite(scores)):
            raise ExpertRecordError(
                f"routing_scores must be finite shape ({EXPERT_COUNT},)"
            )
        latent = hidden_state
        if latent.ndim == 2 and latent.shape[0] == 1:
            latent = latent[0]
        if latent.ndim != 1 or latent.shape[0] != packed_columns * 2:
            raise ExpertRecordError("hidden_state shape does not match gate/up weights")
        latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)
        gate_packed, gate_scales, up_packed, up_scales = self._stacked(records)
        kernel = _gate_up_kernel(
            EXPERT_COUNT, rows, packed_columns, rows_per_group
        )
        activated = kernel(
            inputs=[
                latent32,
                gate_packed,
                gate_scales,
                up_packed,
                up_scales,
            ],
            grid=(EXPERT_COUNT * rows, 1, 1),
            threadgroup=(rows_per_group, 1, 1),
            output_shapes=[(EXPERT_COUNT, rows)],
            output_dtypes=[mx.float32],
        )[0]
        downs = [
            _mxfp4_matvec(
                activated[index],
                record["w2_packed"],
                record["w2_scale"],
            )
            for index, record in enumerate(records)
        ]
        contributions = [
            output * float(weight)
            for output, weight in zip(downs, scores, strict=True)
        ]
        return mx.sum(mx.stack(contributions), axis=0)


metal_grouped_gate_up_candidate = MetalGroupedGateUpCandidate()
