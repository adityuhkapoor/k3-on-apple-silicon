"""Grouped 16-expert candidate using MLX's native MXFP4 Metal primitive."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..models import CandidateMetadata
from .production_mlx import ExpertRecordError, _ordered_records

CANDIDATE_NAME = "mlx_grouped_16"
EXPERT_COUNT = 16

METADATA = CandidateMetadata(
    name=CANDIDATE_NAME,
    supported_hardware=frozenset({"apple_silicon_mlx"}),
    supported_shapes=((3584,), (1, 3584)),
    supported_weight_formats=frozenset({"mxfp4_packed"}),
    configuration_options={},
    implementation_version="0.1.0",
)


class MLXGrouped16Candidate:
    metadata = {
        "name": CANDIDATE_NAME,
        "implementation_version": METADATA.implementation_version,
        "fallback_used": False,
    }

    def __init__(self) -> None:
        self._prepared: dict[tuple[int, ...], dict[str, Any]] = {}

    def _stacked(self, records: Sequence[Any]) -> dict[str, Any]:
        import mlx.core as mx

        key = tuple(
            id(record[name])
            for record in records
            for name in (
                "w1_packed", "w1_scale",
                "w2_packed", "w2_scale",
                "w3_packed", "w3_scale",
            )
        )
        prepared = self._prepared.get(key)
        if prepared is None:
            prepared = {}
            for projection in ("w1", "w2", "w3"):
                packed = [
                    record[f"{projection}_packed"]
                    if record[f"{projection}_packed"].dtype == mx.uint32
                    else record[f"{projection}_packed"].view(mx.uint32)
                    for record in records
                ]
                prepared[f"{projection}_packed"] = mx.stack(packed)
                prepared[f"{projection}_scale"] = mx.stack(
                    [record[f"{projection}_scale"] for record in records]
                )
            mx.eval(*prepared.values())
            self._prepared[key] = prepared
        return prepared

    def __call__(
        self,
        hidden_state: Any,
        expert_records: Any,
        expert_ids: Sequence[int],
        routing_scores: Any,
    ) -> Any:
        import mlx.core as mx
        from benchmark_moe_packed import situ

        records = _ordered_records(expert_records, expert_ids)
        if len(records) != EXPERT_COUNT:
            raise ExpertRecordError(
                f"{CANDIDATE_NAME} requires exactly {EXPERT_COUNT} experts"
            )
        scores = np.asarray(routing_scores)
        if scores.shape != (EXPERT_COUNT,) or not np.all(np.isfinite(scores)):
            raise ExpertRecordError(
                f"routing_scores must be finite shape ({EXPERT_COUNT},)"
            )
        latent = hidden_state
        if latent.ndim == 2 and latent.shape[0] == 1:
            latent = latent[0]
        if latent.ndim != 1 or latent.shape[0] != 3584:
            raise ExpertRecordError("hidden_state must have shape (3584,)")
        latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)
        weights = self._stacked(records)
        inputs = mx.broadcast_to(latent32, (EXPERT_COUNT, 1, latent32.shape[0]))

        def projection(value: Any, name: str) -> Any:
            return mx.quantized_matmul(
                value,
                weights[f"{name}_packed"],
                weights[f"{name}_scale"],
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
            )

        gate = projection(inputs, "w1")
        up = projection(inputs, "w3")
        down = projection(situ(gate, up), "w2")[:, 0, :]
        return mx.sum(
            down * mx.array(scores, dtype=mx.float32)[:, None],
            axis=0,
        )


mlx_grouped_16_candidate = MLXGrouped16Candidate()
