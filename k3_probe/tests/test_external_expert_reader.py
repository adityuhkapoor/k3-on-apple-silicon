"""Independent correctness/safety tests for the direct external-buffer MLX
expert-ingestion bridge described in ``DIRECT_MLX_INGESTION_SPEC.md``.

The native bridge is a nanobind extension importable as
``external_expert_reader``. It exposes
``pread_expert(fd: int, absolute_offset: int) -> tuple[mx.array, ...]`` of six
MLX U8 arrays. Every native-dependent test still starts with
``_require_native()`` and skips cleanly when the optional extension has not
been built or installed, while becoming a stringent gate automatically when
it is available.

Two test-harness assumptions, made explicit because the spec's prose does
not pin them down precisely:

1. Return-tuple order. The spec's "Checkpoint invariant" section lists the
   six regions "in file order": w1_packed, w1_scale, w2_packed, w2_scale,
   w3_packed, w3_scale. This file assumes ``pread_expert`` returns its tuple
   in that same order (see ``REGION_LAYOUT`` / ``_native_tuple_to_kwargs``).
   If the real implementation ships a different order, the shape/dtype
   assertions in ``test_pread_expert_exact_shapes_dtypes_and_bytes_synthetic``
   will fail immediately and informatively -- that is the intended signal,
   not a bug in this file.
2. Diagnostic counters. The spec requires "diagnostic counters for bytes
   read, allocations, copies/fallbacks, and live external bytes" but does
   not name the API. ``_read_native_counters`` tries a short list of
   conventional spellings (a ``counters()``/``diagnostics()``/``stats()``
   callable returning a dict, or plain module attributes) and resolves
   whatever it can. ``test_diagnostic_counters_are_exposed`` FAILS (not
   skips) if none of those spellings resolve anything once the module is
   importable, since the spec makes counters a hard requirement -- update
   ``_COUNTER_ALIASES`` here to match whatever spelling the implementation
   actually chooses rather than silently accepting no counters at all.

Every test that needs real weight bytes builds its own small synthetic
safetensors fixture on disk (exact production tensor names, exact spec
shapes/byte counts, six regions contiguous in file order, same as the real
checkpoint) so the full suite runs on a machine with no Kimi-K3 checkpoint
downloaded. Tests whose path names reference "real_shard" additionally run
against the real Layer 1 (and, for the multi-layer gate, Layer 2) shards
under ``REAL_CACHE`` when present, and skip individually when that specific
shard is absent -- this is what "become stringent automatically when
available" means for this file: more/bigger fixtures, not different
assertions.

Set ``K3_EXPENSIVE_EXTERNAL_EXPERT_TESTS=1`` to widen the leak-loop
iteration count and the expert-ID sweep coverage; both stay small and fast
by default. See ``DIRECT_MLX_INGESTION_TESTS.md`` for the full test plan and
how this file maps onto the spec's ten correctness gates.

Set ``K3_ASYNC_EXTERNAL_EXPERT_TESTS=1`` to enable the adversarial
``mx.async_eval`` lifetime/poison test. It is deliberately default-off
because it repeatedly executes real checkpoint experts and stresses native
buffer-pool reuse; it never writes to the checkpoint or production state.
"""

from __future__ import annotations

import gc
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from benchmark_moe_packed import EXPERTS as LAYER1_EXPERTS_PREFIX
from benchmark_packed_expert import packed_expert
from benchmark_moe_packed import routed_experts
from safetensor_reader import SafeTensorShard


try:
    import external_expert_reader as _native_module
except ImportError:
    _native_module = None


REAL_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
PAGE_SIZE = 16 * 1024
RECORD_BYTES = 17_547_264
NUM_ROUTED_EXPERTS = 896  # per DIRECT_MLX_INGESTION_SPEC.md / HANDOFF.md
HIDDEN_LATENT_SIZE = 3584  # routed latent size, matches DIRECT_MLX_INGESTION_SPEC.md

# (region key, safetensors dtype, shape, exact byte count) -- the checkpoint
# invariant from DIRECT_MLX_INGESTION_SPEC.md, in file order.
REGION_LAYOUT = (
    ("w1_packed", "U8", (3072, 1792), 5_505_024),
    ("w1_scale", "U8", (3072, 112), 344_064),
    ("w2_packed", "U8", (3584, 1536), 5_505_024),
    ("w2_scale", "U8", (3584, 96), 344_064),
    ("w3_packed", "U8", (3072, 1792), 5_505_024),
    ("w3_scale", "U8", (3072, 112), 344_064),
)
REGION_KEYS = tuple(key for key, *_ in REGION_LAYOUT)
_TENSOR_SUFFIX = {
    "w1_packed": "w1.weight_packed",
    "w1_scale": "w1.weight_scale",
    "w2_packed": "w2.weight_packed",
    "w2_scale": "w2.weight_scale",
    "w3_packed": "w3.weight_packed",
    "w3_scale": "w3.weight_scale",
}

_COUNTER_ALIASES = {
    "bytes_read": ("bytes_read", "total_bytes_read", "read_bytes"),
    "allocations": ("allocations", "alloc_count", "num_allocations"),
    "copies_or_fallbacks": ("copies", "fallbacks", "copy_count", "fallback_count"),
    "live_external_bytes": (
        "live_external_bytes",
        "live_bytes",
        "external_bytes_live",
        "outstanding_bytes",
    ),
}


def _require_native():
    if _native_module is None:
        pytest.skip("external_expert_reader native extension not built/importable yet")
    return _native_module


def _expensive() -> bool:
    return os.environ.get("K3_EXPENSIVE_EXTERNAL_EXPERT_TESTS") == "1"


def _async_poison_enabled() -> bool:
    return os.environ.get("K3_ASYNC_EXTERNAL_EXPERT_TESTS") == "1"


def _experts_prefix(layer: int) -> str:
    return f"language_model.model.layers.{layer}.block_sparse_moe.experts"


def _native_tuple_to_kwargs(raw: tuple) -> dict[str, mx.array]:
    if len(raw) != len(REGION_KEYS):
        raise AssertionError(
            f"pread_expert returned {len(raw)} arrays, expected {len(REGION_KEYS)}"
        )
    return dict(zip(REGION_KEYS, raw))


def _read_native_counters(native) -> dict[str, int] | None:
    """Best-effort adapter over the native module's diagnostic counters.

    Tries a few conventional spellings; see the module docstring's
    "Diagnostic counters" assumption. Returns None if nothing resolves.
    """
    source = None
    for accessor in ("counters", "diagnostics", "stats"):
        function = getattr(native, accessor, None)
        if callable(function):
            try:
                candidate = function()
            except Exception:
                continue
            if candidate is not None:
                source = candidate
                break
    if source is None:
        source = native  # fall back to plain module-level attributes
    resolved: dict[str, int] = {}
    for metric, aliases in _COUNTER_ALIASES.items():
        for alias in aliases:
            value = source.get(alias) if isinstance(source, dict) else getattr(source, alias, None)
            if isinstance(value, (int, float)):
                resolved[metric] = value
                break
    return resolved or None


def _build_synthetic_shard(
    tmp_path: Path,
    *,
    layer: int,
    expert_ids: list[int],
    rng: np.random.Generator,
    prefix_pad_bytes: int = 777,
) -> tuple[Path, dict[int, dict[str, np.ndarray]]]:
    """Write one synthetic shard with exact-shaped six-region records for
    each expert in `expert_ids`, using real production tensor names for
    `layer` and contiguous file order matching the checkpoint invariant.

    A small leading unrelated tensor (`prefix_pad_bytes`) stands in for the
    router/norm/attention tensors that precede experts in a real shard, so
    record starts land at the same kind of arbitrary (not necessarily
    page-aligned) absolute file offset the real checkpoint has -- the native
    bridge must handle that regardless of internal page-aligned allocation.
    Tensor content is random but deterministic (caller-supplied rng); MXFP4
    validity of the bytes does not matter for these tests, only that they
    are read back byte-exact and are large enough for packed_expert()'s
    matmul shapes to run.
    """
    experts_prefix = _experts_prefix(layer)
    header: dict[str, dict] = {}
    payload = bytearray()
    reference: dict[int, dict[str, np.ndarray]] = {}

    if prefix_pad_bytes:
        pad = rng.integers(0, 256, size=prefix_pad_bytes, dtype=np.uint8)
        header["__prefix_pad__"] = {
            "dtype": "U8",
            "shape": [prefix_pad_bytes],
            "data_offsets": [0, prefix_pad_bytes],
        }
        payload += pad.tobytes()

    for expert in expert_ids:
        arrays: dict[str, np.ndarray] = {}
        for key, dtype_name, shape, nbytes in REGION_LAYOUT:
            values = rng.integers(0, 256, size=shape, dtype=np.uint8)
            assert values.nbytes == nbytes
            name = f"{experts_prefix}.{expert}.{_TENSOR_SUFFIX[key]}"
            start = len(payload)
            header[name] = {
                "dtype": dtype_name,
                "shape": list(shape),
                "data_offsets": [start, start + nbytes],
            }
            payload += values.tobytes()
            arrays[key] = values
        reference[expert] = arrays

    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    path = tmp_path / f"synthetic-layer{layer}.safetensors"
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))
    return path, reference


def _expert_record_range(
    shard: SafeTensorShard, experts_prefix: str, expert: int
) -> tuple[int, int, list[tuple[str, int, int]]]:
    """Absolute [start, end) for one expert's six-tensor record, sorted into
    file order, with the same contiguity assertions
    profile_expert_transfer.py's `_expert_layout` makes -- reimplemented
    here (rather than imported) so these tests do not depend on or mutate
    that script's module-global `EXPERTS`.
    """
    entries = []
    for key in REGION_KEYS:
        name = f"{experts_prefix}.{expert}.{_TENSOR_SUFFIX[key]}"
        info = shard.info(name)
        entries.append((key, shard.data_start + info.start, shard.data_start + info.end))
    entries.sort(key=lambda item: item[1])
    start = entries[0][1]
    end = entries[-1][2]
    if end - start != RECORD_BYTES:
        raise AssertionError(f"expert {expert}: record is {end - start} bytes, expected {RECORD_BYTES}")
    for left, right in zip(entries, entries[1:]):
        if left[2] != right[1]:
            raise AssertionError(f"expert {expert}: regions not contiguous ({left} -> {right})")
    return start, end, entries


def _real_shard_path(layer: int) -> Path:
    return REAL_CACHE / f"model-{layer + 1:05d}-of-000096.safetensors"


# ---------------------------------------------------------------------------
# Spec self-consistency (no native module needed -- guards this file itself
# against transcription errors from DIRECT_MLX_INGESTION_SPEC.md).
# ---------------------------------------------------------------------------


def test_region_layout_matches_spec_byte_budget():
    total = sum(nbytes for _key, _dtype, _shape, nbytes in REGION_LAYOUT)
    assert total == RECORD_BYTES
    assert RECORD_BYTES % PAGE_SIZE == 0
    for key, _dtype, shape, nbytes in REGION_LAYOUT:
        assert int(np.prod(shape)) == nbytes, key  # U8 -> element count == byte count
        assert nbytes % PAGE_SIZE == 0, key


def test_experts_prefix_template_matches_production_convention():
    assert _experts_prefix(1) == LAYER1_EXPERTS_PREFIX


def test_synthetic_fixture_is_contiguous_and_matches_declared_layout(tmp_path):
    rng = np.random.default_rng(20260728)
    path, _reference = _build_synthetic_shard(tmp_path, layer=4, expert_ids=[0, 9], rng=rng)
    shard = SafeTensorShard(path)
    try:
        for expert in (0, 9):
            start, end, entries = _expert_record_range(shard, _experts_prefix(4), expert)
            assert end - start == RECORD_BYTES
            assert [key for key, _s, _e in entries] == list(REGION_KEYS)
    finally:
        shard.close()


# ---------------------------------------------------------------------------
# Gate 1: exact shapes, dtypes, and byte content of all six arrays.
# ---------------------------------------------------------------------------


def test_pread_expert_exact_shapes_dtypes_and_bytes_synthetic(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(1)
    path, reference = _build_synthetic_shard(tmp_path, layer=2, expert_ids=[41], rng=rng)
    shard = SafeTensorShard(path)
    start, _end, _entries = _expert_record_range(shard, _experts_prefix(2), 41)
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = native.pread_expert(fd, start)
        assert len(raw) == 6
        arrays = _native_tuple_to_kwargs(raw)
        mx.eval(*arrays.values())
        for (key, _dtype_name, shape, _nbytes), array in zip(REGION_LAYOUT, arrays.values()):
            assert isinstance(array, mx.array), key
            assert array.dtype == mx.uint8, key
            assert tuple(array.shape) == shape, key
            np.testing.assert_array_equal(np.asarray(array), reference[41][key])
    finally:
        os.close(fd)
        shard.close()


def test_pread_expert_exact_bytes_real_shard_expert0():
    native = _require_native()
    shard_path = _real_shard_path(1)
    if not shard_path.exists():
        pytest.skip(f"no local Kimi-K3 shard at {shard_path}")
    shard = SafeTensorShard(shard_path)
    start, _end, _entries = _expert_record_range(shard, LAYER1_EXPERTS_PREFIX, 0)
    fd = os.open(shard_path, os.O_RDONLY)
    try:
        raw = native.pread_expert(fd, start)
        arrays = _native_tuple_to_kwargs(raw)
        mx.eval(*arrays.values())
        for key, _dtype_name, shape, _nbytes in REGION_LAYOUT:
            expected = shard.numpy(f"{LAYER1_EXPERTS_PREFIX}.0.{_TENSOR_SUFFIX[key]}")
            assert tuple(arrays[key].shape) == shape == expected.shape
            np.testing.assert_array_equal(np.asarray(arrays[key]), expected)
    finally:
        os.close(fd)
        shard.close()


# ---------------------------------------------------------------------------
# Gate 2: expert 0, middle, and final IDs, across multiple layers/shards.
# ---------------------------------------------------------------------------


def test_multiple_expert_ids_and_layers_synthetic(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(2)
    sample_ids = [0, NUM_ROUTED_EXPERTS // 2, NUM_ROUTED_EXPERTS - 1]
    if _expensive():
        sample_ids += [1, 17, 300, 511, 700, NUM_ROUTED_EXPERTS - 2]
    layers = [1, 50, 92] if _expensive() else [1, 50]

    for layer in layers:
        path, reference = _build_synthetic_shard(
            tmp_path, layer=layer, expert_ids=sample_ids, rng=rng
        )
        shard = SafeTensorShard(path)
        fd = os.open(path, os.O_RDONLY)
        try:
            for expert in sample_ids:
                start, _end, _entries = _expert_record_range(shard, _experts_prefix(layer), expert)
                arrays = _native_tuple_to_kwargs(native.pread_expert(fd, start))
                mx.eval(*arrays.values())
                for key in REGION_KEYS:
                    np.testing.assert_array_equal(
                        np.asarray(arrays[key]), reference[expert][key],
                        err_msg=f"layer={layer} expert={expert} key={key}",
                    )
        finally:
            os.close(fd)
            shard.close()


def test_multiple_expert_ids_real_shards_layer1_and_layer2():
    native = _require_native()
    sample_ids = [0, NUM_ROUTED_EXPERTS // 2, NUM_ROUTED_EXPERTS - 1]
    ran_any = False
    for layer in (1, 2):
        shard_path = _real_shard_path(layer)
        if not shard_path.exists():
            continue
        ran_any = True
        prefix = _experts_prefix(layer)
        shard = SafeTensorShard(shard_path)
        fd = os.open(shard_path, os.O_RDONLY)
        try:
            for expert in sample_ids:
                if f"{prefix}.{expert}.w1.weight_packed" not in shard.tensors:
                    continue
                start, _end, _entries = _expert_record_range(shard, prefix, expert)
                arrays = _native_tuple_to_kwargs(native.pread_expert(fd, start))
                mx.eval(*arrays.values())
                for key in REGION_KEYS:
                    expected = shard.numpy(f"{prefix}.{expert}.{_TENSOR_SUFFIX[key]}")
                    np.testing.assert_array_equal(np.asarray(arrays[key]), expected)
        finally:
            os.close(fd)
            shard.close()
    if not ran_any:
        pytest.skip(f"no local Kimi-K3 shards for layers 1/2 at {REAL_CACHE}")


# ---------------------------------------------------------------------------
# Gate 3: short reads and invalid descriptor/offset fail safely.
# ---------------------------------------------------------------------------


def test_invalid_fd_raises(tmp_path):
    native = _require_native()
    with pytest.raises(Exception):
        native.pread_expert(-1, 0)
    with pytest.raises(Exception):
        native.pread_expert(999_999, 0)  # very unlikely to be a live fd


def test_closed_fd_raises(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(3)
    path, _reference = _build_synthetic_shard(tmp_path, layer=5, expert_ids=[0], rng=rng)
    fd = os.open(path, os.O_RDONLY)
    os.close(fd)
    with pytest.raises(Exception):
        native.pread_expert(fd, 0)


def test_negative_offset_raises(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(4)
    path, _reference = _build_synthetic_shard(tmp_path, layer=6, expert_ids=[0], rng=rng)
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(Exception):
            native.pread_expert(fd, -1)
    finally:
        os.close(fd)


def test_offset_at_or_past_eof_raises(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(5)
    path, _reference = _build_synthetic_shard(tmp_path, layer=7, expert_ids=[0], rng=rng)
    file_size = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(Exception):
            native.pread_expert(fd, file_size)
        with pytest.raises(Exception):
            native.pread_expert(fd, file_size + RECORD_BYTES)
    finally:
        os.close(fd)


def test_short_read_near_eof_raises_not_zero_pads(tmp_path):
    """An offset that leaves fewer than RECORD_BYTES available before EOF
    must raise, not silently return a short/zero-padded record -- a silent
    short read would be a correctness hazard (wrong weights, not a crash).
    """
    native = _require_native()
    rng = np.random.default_rng(6)
    path, _reference = _build_synthetic_shard(tmp_path, layer=8, expert_ids=[0], rng=rng)
    file_size = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(Exception):
            native.pread_expert(fd, file_size - 100)
    finally:
        os.close(fd)


def test_invalid_calls_do_not_grow_live_external_bytes(tmp_path):
    native = _require_native()
    counters_before = _read_native_counters(native)
    if counters_before is None or "live_external_bytes" not in counters_before:
        pytest.skip("no discoverable live_external_bytes counter to check against")
    for _ in range(5):
        try:
            native.pread_expert(-1, 0)
        except Exception:
            pass
    counters_after = _read_native_counters(native)
    assert counters_after["live_external_bytes"] <= counters_before["live_external_bytes"], (
        "a failed pread_expert call left behind live external bytes"
    )


# ---------------------------------------------------------------------------
# Gate 4: arrays remain valid after Python/native temporaries are destroyed.
# ---------------------------------------------------------------------------


def test_arrays_survive_after_tuple_and_wrapper_objects_are_gced(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(7)
    path, reference = _build_synthetic_shard(tmp_path, layer=9, expert_ids=[0], rng=rng)
    shard = SafeTensorShard(path)
    start, _end, _entries = _expert_record_range(shard, _experts_prefix(9), 0)
    fd = os.open(path, os.O_RDONLY)
    try:
        def _read_without_retaining_anything_else():
            local_shard = SafeTensorShard(path)  # a throwaway wrapper object
            raw = native.pread_expert(fd, start)
            del local_shard
            return raw

        raw = _read_without_retaining_anything_else()
        gc.collect()
        gc.collect()
        arrays = _native_tuple_to_kwargs(raw)
        del raw
        gc.collect()
        mx.eval(*arrays.values())
        for key in REGION_KEYS:
            np.testing.assert_array_equal(np.asarray(arrays[key]), reference[0][key])
    finally:
        os.close(fd)
        shard.close()


def test_derived_views_survive_after_original_tuple_and_gc(tmp_path):
    """Slice a real view out of each returned array, drop every other
    reference (including the original six-tuple), force GC, and only then
    evaluate the views -- lifetime must be tied to the MLX array's own
    shared ownership of the underlying buffer, not to some Python object
    that a naive binding might let get collected first.
    """
    native = _require_native()
    rng = np.random.default_rng(8)
    path, reference = _build_synthetic_shard(tmp_path, layer=10, expert_ids=[0], rng=rng)
    shard = SafeTensorShard(path)
    start, _end, _entries = _expert_record_range(shard, _experts_prefix(10), 0)
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = native.pread_expert(fd, start)
        views = {key: array[:1] for key, array in zip(REGION_KEYS, raw)}
        del raw
        for _ in range(3):
            gc.collect()
        mx.eval(*views.values())
        for key in REGION_KEYS:
            np.testing.assert_array_equal(np.asarray(views[key]), reference[0][key][:1])
    finally:
        os.close(fd)
        shard.close()


def test_repeated_read_eval_drop_gc_cycle_stays_correct(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(9)
    path, reference = _build_synthetic_shard(tmp_path, layer=11, expert_ids=[0, 1, 2], rng=rng)
    shard = SafeTensorShard(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        for round_index in range(20):
            expert = round_index % 3
            start, _end, _entries = _expert_record_range(shard, _experts_prefix(11), expert)
            arrays = _native_tuple_to_kwargs(native.pread_expert(fd, start))
            mx.eval(*arrays.values())
            for key in REGION_KEYS:
                np.testing.assert_array_equal(np.asarray(arrays[key]), reference[expert][key])
            del arrays
            gc.collect()
    finally:
        os.close(fd)
        shard.close()


# ---------------------------------------------------------------------------
# Gate 5: 16 simultaneous reads on one descriptor are race-free.
# ---------------------------------------------------------------------------


def test_sixteen_concurrent_reads_on_one_fd_are_race_free(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(10)
    expert_ids = list(range(16))
    path, reference = _build_synthetic_shard(tmp_path, layer=13, expert_ids=expert_ids, rng=rng)
    shard = SafeTensorShard(path)
    prefix = _experts_prefix(13)
    layouts = {e: _expert_record_range(shard, prefix, e)[0] for e in expert_ids}
    fd = os.open(path, os.O_RDONLY)
    try:
        rounds = 5 if _expensive() else 3
        for _round_index in range(rounds):
            barrier = threading.Barrier(len(expert_ids))

            def read_one(expert: int):
                barrier.wait()
                raw = native.pread_expert(fd, layouts[expert])
                return expert, raw

            with ThreadPoolExecutor(max_workers=len(expert_ids)) as pool:
                futures = [pool.submit(read_one, expert) for expert in expert_ids]
                results = [future.result() for future in as_completed(futures)]
            assert len(results) == len(expert_ids)
            for expert, raw in results:
                arrays = _native_tuple_to_kwargs(raw)
                mx.eval(*arrays.values())
                for key in REGION_KEYS:
                    np.testing.assert_array_equal(
                        np.asarray(arrays[key]), reference[expert][key],
                        err_msg=f"expert={expert} key={key}",
                    )
    finally:
        os.close(fd)
        shard.close()


def test_same_record_read_concurrently_sixteen_times_is_consistent(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(11)
    path, reference = _build_synthetic_shard(tmp_path, layer=14, expert_ids=[5], rng=rng)
    shard = SafeTensorShard(path)
    start, _end, _entries = _expert_record_range(shard, _experts_prefix(14), 5)
    fd = os.open(path, os.O_RDONLY)
    try:
        def read_once(_index: int):
            arrays = _native_tuple_to_kwargs(native.pread_expert(fd, start))
            mx.eval(*arrays.values())
            return {key: np.asarray(value) for key, value in arrays.items()}

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(read_once, range(16)))
        for result in results:
            for key in REGION_KEYS:
                np.testing.assert_array_equal(result[key], reference[5][key])
    finally:
        os.close(fd)
        shard.close()


# ---------------------------------------------------------------------------
# Gate 6/7: production and external paths produce exact per-expert outputs,
# and an exact routed MoE-weighted sum built from the external path.
# ---------------------------------------------------------------------------


def test_native_expert_output_matches_production_path_synthetic(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(12)
    path, reference = _build_synthetic_shard(tmp_path, layer=15, expert_ids=[0], rng=rng)
    shard = SafeTensorShard(path)
    start, _end, _entries = _expert_record_range(shard, _experts_prefix(15), 0)
    fd = os.open(path, os.O_RDONLY)
    try:
        latent = mx.array(
            np.random.default_rng(999).standard_normal(HIDDEN_LATENT_SIZE, dtype=np.float32)
        )
        mx.eval(latent)

        production_kwargs = {
            key: mx.array(reference[0][key]) for key in REGION_KEYS
        }
        mx.eval(*production_kwargs.values())
        production_out = packed_expert(latent, **production_kwargs)

        native_kwargs = _native_tuple_to_kwargs(native.pread_expert(fd, start))
        native_out = packed_expert(latent, **native_kwargs)

        mx.eval(production_out, native_out)
        np.testing.assert_array_equal(np.asarray(production_out), np.asarray(native_out))
    finally:
        os.close(fd)
        shard.close()


def test_native_expert_output_matches_production_path_real_shard():
    native = _require_native()
    shard_path = _real_shard_path(1)
    if not shard_path.exists():
        pytest.skip(f"no local Kimi-K3 shard at {shard_path}")
    shard = SafeTensorShard(shard_path)
    fd = os.open(shard_path, os.O_RDONLY)
    try:
        latent = mx.array(
            np.random.default_rng(998).standard_normal(HIDDEN_LATENT_SIZE, dtype=np.float32)
        )
        mx.eval(latent)
        for expert in (0, NUM_ROUTED_EXPERTS // 2, NUM_ROUTED_EXPERTS - 1):
            start, _end, _entries = _expert_record_range(shard, LAYER1_EXPERTS_PREFIX, expert)
            production_kwargs = {
                key: mx.array(shard.numpy(f"{LAYER1_EXPERTS_PREFIX}.{expert}.{_TENSOR_SUFFIX[key]}"))
                for key in REGION_KEYS
            }
            mx.eval(*production_kwargs.values())
            production_out = packed_expert(latent, **production_kwargs)

            native_kwargs = _native_tuple_to_kwargs(native.pread_expert(fd, start))
            native_out = packed_expert(latent, **native_kwargs)

            mx.eval(production_out, native_out)
            np.testing.assert_array_equal(
                np.asarray(production_out), np.asarray(native_out),
                err_msg=f"expert={expert}",
            )
    finally:
        os.close(fd)
        shard.close()


def test_native_selected_moe_sum_matches_production_synthetic(tmp_path):
    native = _require_native()
    rng = np.random.default_rng(13)
    expert_ids = list(range(16))
    path, reference = _build_synthetic_shard(tmp_path, layer=16, expert_ids=expert_ids, rng=rng)
    shard = SafeTensorShard(path)
    prefix = _experts_prefix(16)
    fd = os.open(path, os.O_RDONLY)
    try:
        latent = mx.array(
            np.random.default_rng(997).standard_normal(HIDDEN_LATENT_SIZE, dtype=np.float32)
        )
        mx.eval(latent)
        weights = np.random.default_rng(996).dirichlet(np.ones(16)).astype(np.float32)

        production_experts = []
        native_experts = []
        for expert in expert_ids:
            production_experts.append({key: mx.array(reference[expert][key]) for key in REGION_KEYS})
            start, _end, _entries = _expert_record_range(shard, prefix, expert)
            native_experts.append(_native_tuple_to_kwargs(native.pread_expert(fd, start)))

        production_sum = routed_experts(latent, production_experts, weights)
        native_sum = routed_experts(latent, native_experts, weights)
        mx.eval(production_sum, native_sum)
        np.testing.assert_array_equal(np.asarray(production_sum), np.asarray(native_sum))
    finally:
        os.close(fd)
        shard.close()


# ---------------------------------------------------------------------------
# Gate 9 (+ counters from the native-bridge contract): no leaked external
# buffers or growing live memory after many layers'/tokens' worth of reads.
# ---------------------------------------------------------------------------


def test_diagnostic_counters_are_exposed():
    native = _require_native()
    counters = _read_native_counters(native)
    if counters is None:
        pytest.fail(
            "external_expert_reader exposes no discoverable diagnostic counters. "
            "DIRECT_MLX_INGESTION_SPEC.md requires counters for bytes read, "
            "allocations, copies/fallbacks, and live external bytes. Tried "
            "counters()/diagnostics()/stats() callables and plain module "
            "attributes for common spellings (see _COUNTER_ALIASES in this "
            "file) -- either expose one of those, or update _COUNTER_ALIASES "
            "to match the API actually chosen."
        )


def test_bytes_read_counter_increases_by_at_least_one_record(tmp_path):
    native = _require_native()
    counters_before = _read_native_counters(native)
    if counters_before is None or "bytes_read" not in counters_before:
        pytest.skip("no discoverable bytes_read counter to check against")
    rng = np.random.default_rng(14)
    path, _reference = _build_synthetic_shard(tmp_path, layer=17, expert_ids=[0], rng=rng)
    shard = SafeTensorShard(path)
    start, _end, _entries = _expert_record_range(shard, _experts_prefix(17), 0)
    fd = os.open(path, os.O_RDONLY)
    try:
        arrays = _native_tuple_to_kwargs(native.pread_expert(fd, start))
        mx.eval(*arrays.values())
        counters_after = _read_native_counters(native)
        assert counters_after["bytes_read"] >= counters_before["bytes_read"] + RECORD_BYTES
    finally:
        os.close(fd)
        shard.close()


def test_no_leaked_external_buffers_or_growing_active_memory(tmp_path):
    native = _require_native()
    iterations = 500 if _expensive() else 40
    rng = np.random.default_rng(15)
    expert_ids = list(range(8))
    path, _reference = _build_synthetic_shard(tmp_path, layer=18, expert_ids=expert_ids, rng=rng)
    shard = SafeTensorShard(path)
    prefix = _experts_prefix(18)
    layouts = {e: _expert_record_range(shard, prefix, e)[0] for e in expert_ids}
    fd = os.open(path, os.O_RDONLY)
    latent = mx.array(np.random.default_rng(995).standard_normal(HIDDEN_LATENT_SIZE, dtype=np.float32))
    mx.eval(latent)
    try:
        mx.clear_cache()
        baseline_counters = _read_native_counters(native)
        active_samples = []
        for i in range(iterations):
            expert = expert_ids[i % len(expert_ids)]
            arrays = _native_tuple_to_kwargs(native.pread_expert(fd, layouts[expert]))
            out = packed_expert(latent, **arrays)
            mx.eval(out)
            del arrays, out
            gc.collect()
            mx.clear_cache()
            active_samples.append(mx.get_active_memory())

        quarter = max(1, iterations // 4)
        first_quarter_max = max(active_samples[:quarter])
        last_quarter_max = max(active_samples[-quarter:])
        # A real per-iteration leak here retains one full 17.5 MB record
        # forever; this bound is generous (50% + 4 MiB slack) to absorb
        # benign MLX allocator-cache noise while still catching that.
        assert last_quarter_max <= first_quarter_max * 1.5 + 4 * 2**20, (
            f"active memory grew across {iterations} iterations: "
            f"first_quarter_max={first_quarter_max} last_quarter_max={last_quarter_max}"
        )

        final_counters = _read_native_counters(native)
        if (
            baseline_counters
            and final_counters
            and "live_external_bytes" in baseline_counters
            and "live_external_bytes" in final_counters
        ):
            assert (
                final_counters["live_external_bytes"]
                <= baseline_counters["live_external_bytes"] + RECORD_BYTES
            ), (
                "live_external_bytes grew beyond one record's slack after "
                f"{iterations} read/eval/drop/gc cycles: "
                f"baseline={baseline_counters['live_external_bytes']} "
                f"final={final_counters['live_external_bytes']}"
            )
    finally:
        os.close(fd)
        shard.close()


def test_async_eval_retains_external_expert_until_gpu_consumption_finishes():
    """Poison pooled storage immediately after enqueueing an expert result.

    This specifically guards the external-owner/scheduler boundary. If
    ``mx.async_eval`` lets the six input arrays release their shared record
    before Metal has consumed it, the distinct expert-B reads below can
    reacquire and overwrite that record. The already-enqueued expert-A
    output must nevertheless remain byte-exact on every iteration.

    Keep this opt-in and real-checkpoint-only: random synthetic MXFP4 bytes
    are not a meaningful arithmetic oracle, and the repeated 17.5 MiB reads
    plus quantized projections are intentionally adversarial.
    """
    if not _async_poison_enabled():
        pytest.skip("set K3_ASYNC_EXTERNAL_EXPERT_TESTS=1 to run async poison test")
    native = _require_native()
    shard_path = _real_shard_path(1)
    if not shard_path.exists():
        pytest.skip(f"no local Kimi-K3 shard at {shard_path}")

    shard = SafeTensorShard(shard_path)
    prefix = LAYER1_EXPERTS_PREFIX
    expert_a, expert_b = 0, NUM_ROUTED_EXPERTS - 1
    start_a = _expert_record_range(shard, prefix, expert_a)[0]
    start_b = _expert_record_range(shard, prefix, expert_b)[0]
    fd = os.open(shard_path, os.O_RDONLY)
    latent = mx.array(
        np.random.default_rng(20260729).standard_normal(
            HIDDEN_LATENT_SIZE, dtype=np.float32
        )
    )
    mx.eval(latent)

    try:
        # Establish a synchronized byte-exact oracle, then release its external
        # record so at least one buffer is available to the native pool.
        oracle_arrays = _native_tuple_to_kwargs(native.pread_expert(fd, start_a))
        oracle_output = packed_expert(latent, **oracle_arrays)
        mx.eval(oracle_output)
        expected = np.asarray(oracle_output).copy()
        assert np.isfinite(expected).all()
        del oracle_arrays, oracle_output
        gc.collect()
        mx.clear_cache()
        assert native.stats()["live_external_bytes"] == 0

        native.reset_stats()
        mx.reset_peak_memory()
        baseline_active = mx.get_active_memory()
        baseline_cache = mx.get_cache_memory()
        iterations = 24 if _expensive() else 8

        for _ in range(iterations):
            arrays_a = _native_tuple_to_kwargs(native.pread_expert(fd, start_a))
            output_a = packed_expert(latent, **arrays_a)
            mx.async_eval(output_a)

            # Retain only the enqueued output, drop all explicit expert-A
            # owners, and pressure the pool with distinct bytes immediately.
            del arrays_a
            gc.collect()
            for _pressure in range(4):
                poison = native.pread_expert(fd, start_b)
                del poison
                gc.collect()

            mx.eval(output_a)
            np.testing.assert_array_equal(np.asarray(output_a), expected)
            del output_a
            gc.collect()

        mx.clear_cache()
        gc.collect()
        final = native.stats()

        assert final["copied_arrays"] == 0
        assert final["zero_copy_arrays"] == final["allocations"] * len(REGION_KEYS)
        assert final["pool_hits"] > 0, "poison reads never exercised buffer-pool reuse"
        assert final["live_external_bytes"] == 0
        assert final["peak_live_external_bytes"] <= 2 * RECORD_BYTES
        assert final["system_allocations"] <= 2

        # MLX output/scratch allocations may be cached, but live memory must
        # remain bounded rather than growing once per adversarial iteration.
        assert mx.get_active_memory() <= baseline_active + 8 * 2**20
        assert mx.get_peak_memory() <= baseline_active + 128 * 2**20
        assert mx.get_cache_memory() <= baseline_cache + 128 * 2**20
    finally:
        os.close(fd)
        shard.close()
