"""Unit tests for experiments.models.CandidateMetadata and experiments.registry.

Run with: PYTHONPATH=k3_probe pytest -q k3_probe/tests/experiments/test_registry.py
"""

from __future__ import annotations

import dataclasses

import pytest

from experiments.models import CandidateMetadata, UnsupportedCandidate
from experiments.registry import (
    REGISTRY,
    CandidateRegistry,
    DuplicateCandidateError,
    get_registry,
)


def _metadata(name: str = "candidate-a", **overrides) -> CandidateMetadata:
    defaults = dict(
        name=name,
        supported_hardware=["apple_silicon_mlx"],
        supported_shapes=[(1, 7168)],
        supported_weight_formats=["mxfp4_packed"],
        configuration_options={"batch_expert_compute": False},
        implementation_version="1.0.0",
    )
    defaults.update(overrides)
    return CandidateMetadata(**defaults)


def _noop_implementation(*_args, **_kwargs):
    return "result"


class TestCandidateMetadata:
    def test_is_frozen(self):
        metadata = _metadata()
        with pytest.raises(dataclasses.FrozenInstanceError):
            metadata.name = "renamed"

    def test_coerces_hardware_and_weight_formats_to_frozensets(self):
        metadata = _metadata(
            supported_hardware=["a", "b", "a"],
            supported_weight_formats=["fmt1", "fmt1"],
        )
        assert metadata.supported_hardware == frozenset({"a", "b"})
        assert metadata.supported_weight_formats == frozenset({"fmt1"})

    def test_coerces_shapes_to_tuple_of_tuples(self):
        metadata = _metadata(supported_shapes=[[1, 7168], (2, 7168)])
        assert metadata.supported_shapes == ((1, 7168), (2, 7168))

    def test_configuration_options_is_immutable_mapping(self):
        metadata = _metadata(configuration_options={"a": 1})
        with pytest.raises(TypeError):
            metadata.configuration_options["a"] = 2

    def test_configuration_options_snapshot_is_independent_of_source_dict(self):
        source = {"a": 1}
        metadata = _metadata(configuration_options=source)
        source["a"] = 2
        assert metadata.configuration_options["a"] == 1

    def test_equal_metadata_instances_compare_equal(self):
        assert _metadata() == _metadata()


class TestCandidateRegistry:
    def test_starts_empty(self):
        registry = CandidateRegistry()
        assert len(registry) == 0
        assert registry.names() == ()

    def test_register_returns_new_registry_leaving_original_unchanged(self):
        registry = CandidateRegistry()
        updated = registry.register(_metadata(), _noop_implementation)
        assert len(registry) == 0
        assert len(updated) == 1
        assert "candidate-a" in updated
        assert "candidate-a" not in registry

    def test_duplicate_name_rejected(self):
        registry = CandidateRegistry().register(_metadata(), _noop_implementation)
        with pytest.raises(DuplicateCandidateError):
            registry.register(_metadata(), _noop_implementation)

    def test_metadata_for_and_implementation_for(self):
        metadata = _metadata()
        registry = CandidateRegistry().register(metadata, _noop_implementation)
        assert registry.metadata_for("candidate-a") is metadata
        assert registry.implementation_for("candidate-a") is _noop_implementation

    def test_unknown_name_raises_key_error(self):
        registry = CandidateRegistry()
        with pytest.raises(KeyError):
            registry.metadata_for("missing")

    def test_snapshot_is_immutable_and_independent_of_later_registrations(self):
        registry = CandidateRegistry().register(_metadata(), _noop_implementation)
        snapshot = registry.snapshot()
        assert dict(snapshot) == {"candidate-a": registry.metadata_for("candidate-a")}
        with pytest.raises(TypeError):
            snapshot["candidate-a"] = None

        registry.register(_metadata(name="candidate-b"), _noop_implementation)
        assert set(snapshot.keys()) == {"candidate-a"}

    def test_resolve_returns_implementation_within_supported_envelope(self):
        registry = CandidateRegistry().register(_metadata(), _noop_implementation)
        implementation = registry.resolve(
            "candidate-a",
            hardware="apple_silicon_mlx",
            weight_format="mxfp4_packed",
            shape=(1, 7168),
        )
        assert implementation is _noop_implementation

    def test_resolve_raises_unsupported_candidate_for_unsupported_hardware(self):
        registry = CandidateRegistry().register(_metadata(), _noop_implementation)
        with pytest.raises(UnsupportedCandidate):
            registry.resolve(
                "candidate-a",
                hardware="cuda",
                weight_format="mxfp4_packed",
                shape=(1, 7168),
            )

    def test_resolve_raises_unsupported_candidate_for_unsupported_shape(self):
        registry = CandidateRegistry().register(_metadata(), _noop_implementation)
        with pytest.raises(UnsupportedCandidate):
            registry.resolve(
                "candidate-a",
                hardware="apple_silicon_mlx",
                weight_format="mxfp4_packed",
                shape=(4, 7168),
            )

    def test_resolve_raises_unsupported_candidate_for_unsupported_weight_format(self):
        registry = CandidateRegistry().register(_metadata(), _noop_implementation)
        with pytest.raises(UnsupportedCandidate):
            registry.resolve(
                "candidate-a",
                hardware="apple_silicon_mlx",
                weight_format="fp16_dense",
                shape=(1, 7168),
            )

    def test_resolve_never_falls_back_to_another_registered_candidate(self):
        fallback_called = []

        def fallback_implementation(*_args, **_kwargs):
            fallback_called.append(True)
            return "fallback"

        registry = (
            CandidateRegistry()
            .register(_metadata(name="candidate-a"), _noop_implementation)
            .register(
                _metadata(name="candidate-b", supported_hardware=["cuda"]),
                fallback_implementation,
            )
        )
        with pytest.raises(UnsupportedCandidate):
            registry.resolve(
                "candidate-a",
                hardware="cuda",
                weight_format="mxfp4_packed",
                shape=(1, 7168),
            )
        assert fallback_called == []

    def test_builtin_registry_contains_explicit_production_reference(self):
        assert get_registry() is REGISTRY
        assert REGISTRY.names() == (
            "production_mlx",
            "metal_grouped_gate_up",
            "mlx_grouped_16",
        )
        assert REGISTRY.metadata_for("production_mlx").name == "production_mlx"
