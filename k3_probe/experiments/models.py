"""Typed metadata describing a MoE production candidate implementation."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class CandidateMetadata:
    """Immutable description of a candidate's supported operating envelope.

    Sequence/mapping fields are copied into immutable containers so callers
    cannot mutate a registry's declared operating envelope after registration.
    """

    name: str
    supported_hardware: frozenset[str]
    supported_shapes: tuple[tuple[int, ...], ...]
    supported_weight_formats: frozenset[str]
    configuration_options: Mapping[str, Any]
    implementation_version: str

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("candidate name must be non-empty")
        if not self.implementation_version or not self.implementation_version.strip():
            raise ValueError("implementation_version must be non-empty")
        object.__setattr__(self, "supported_hardware", frozenset(self.supported_hardware))
        object.__setattr__(
            self,
            "supported_shapes",
            tuple(tuple(shape) for shape in self.supported_shapes),
        )
        object.__setattr__(
            self, "supported_weight_formats", frozenset(self.supported_weight_formats)
        )
        object.__setattr__(
            self, "configuration_options", MappingProxyType(dict(self.configuration_options))
        )


class UnsupportedCandidate(Exception):
    """Raised when no candidate can service a requested operating envelope.

    Callers must never fall back to a different candidate implicitly; this
    exception is the only sanctioned signal that a request cannot be served.
    """
