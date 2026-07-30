"""Immutable registry mapping candidate names to metadata and implementations."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping, Protocol, Sequence, Tuple

from .models import CandidateMetadata, UnsupportedCandidate

class CandidateCallable(Protocol):
    """The one routed-expert candidate interface accepted by the harness."""

    def __call__(
        self,
        hidden_state: Any,
        expert_records: Any,
        expert_ids: Sequence[int],
        routing_scores: Any,
    ) -> Any: ...


_Entry = Tuple[CandidateMetadata, CandidateCallable]


class DuplicateCandidateError(ValueError):
    """Raised when registering a name that is already present in the registry."""


class CandidateRegistry:
    """An immutable collection of registered candidates.

    Every mutating operation (`register`) returns a new `CandidateRegistry`
    instead of modifying the instance in place, so previously handed-out
    registries and snapshots stay valid.
    """

    def __init__(self, entries: Mapping[str, _Entry] | None = None) -> None:
        self._entries: Mapping[str, _Entry] = MappingProxyType(dict(entries or {}))

    def register(
        self, metadata: CandidateMetadata, implementation: CandidateCallable
    ) -> "CandidateRegistry":
        if metadata.name in self._entries:
            raise DuplicateCandidateError(
                f"candidate {metadata.name!r} is already registered"
            )
        updated = dict(self._entries)
        updated[metadata.name] = (metadata, implementation)
        return CandidateRegistry(updated)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def names(self) -> Tuple[str, ...]:
        return tuple(self._entries.keys())

    def metadata_for(self, name: str) -> CandidateMetadata:
        return self._entry(name)[0]

    def implementation_for(self, name: str) -> CandidateCallable:
        return self._entry(name)[1]

    def snapshot(self) -> Mapping[str, CandidateMetadata]:
        """A point-in-time, immutable name -> metadata view."""
        return MappingProxyType(
            {name: metadata for name, (metadata, _impl) in self._entries.items()}
        )

    def resolve(
        self,
        name: str,
        *,
        hardware: str,
        weight_format: str,
        shape: tuple[int, ...],
    ) -> CandidateCallable:
        """Return the implementation for `name` if it supports the given envelope.

        Raises `UnsupportedCandidate` explicitly when the named candidate
        cannot service the requested hardware/shape/weight-format -- this
        never silently substitutes a different registered candidate.
        """
        metadata, implementation = self._entry(name)
        if hardware not in metadata.supported_hardware:
            raise UnsupportedCandidate(
                f"candidate {name!r} does not support hardware {hardware!r}"
            )
        if weight_format not in metadata.supported_weight_formats:
            raise UnsupportedCandidate(
                f"candidate {name!r} does not support weight format {weight_format!r}"
            )
        if tuple(shape) not in metadata.supported_shapes:
            raise UnsupportedCandidate(
                f"candidate {name!r} does not support shape {tuple(shape)!r}"
            )
        return implementation

    def _entry(self, name: str) -> _Entry:
        try:
            return self._entries[name]
        except KeyError as exc:
            raise KeyError(f"no candidate registered under name {name!r}") from exc


# The v1 harness always has an explicit reference implementation. Importing
# this adapter is safe: it deliberately defers benchmark_moe_packed/MLX until
# the candidate is actually called.
from .candidates.production_mlx import (  # noqa: E402
    METADATA as _PRODUCTION_METADATA,
    production_mlx_candidate as _production_mlx_candidate,
)
from .candidates.metal_grouped_gate_up import (  # noqa: E402
    METADATA as _METAL_GROUPED_GATE_UP_METADATA,
    metal_grouped_gate_up_candidate as _metal_grouped_gate_up_candidate,
)
from .candidates.mlx_grouped_16 import (  # noqa: E402
    METADATA as _MLX_GROUPED_16_METADATA,
    mlx_grouped_16_candidate as _mlx_grouped_16_candidate,
)

REGISTRY = CandidateRegistry().register(
    _PRODUCTION_METADATA,
    _production_mlx_candidate,
).register(
    _METAL_GROUPED_GATE_UP_METADATA,
    _metal_grouped_gate_up_candidate,
).register(
    _MLX_GROUPED_16_METADATA,
    _mlx_grouped_16_candidate,
)


def get_registry() -> CandidateRegistry:
    """Return the immutable built-in registry snapshot."""
    return REGISTRY
