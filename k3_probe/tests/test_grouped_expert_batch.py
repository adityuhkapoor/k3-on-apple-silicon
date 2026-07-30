"""Contract tests for direct projection-major grouped expert ingestion.

The native API is intentionally absent until the implementation lands. Tests
skip cleanly in that state; once present, the contract is exact:

    batch = external_expert_reader.GroupedExpertBatch()
    generation = batch.fill(fds[16], absolute_offsets[16])
    arrays = batch.arrays()  # six persistent U8 grouped MLX arrays
    batch.stats()            # includes generation/fill/read/lifetime counters
    batch.pointers()         # six backing addresses
"""

from __future__ import annotations

import gc
import inspect
import os
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest


EXPERT_BYTES = 17_547_264
REGION_OFFSETS = (0, 5_505_024, 5_849_088, 11_354_112, 11_698_176, 17_203_200)
REGION_LENGTHS = (5_505_024, 344_064, 5_505_024, 344_064, 5_505_024, 344_064)
SHAPES = (
    (16, 3072, 1792),
    (16, 3072, 112),
    (16, 3584, 1536),
    (16, 3584, 96),
    (16, 3072, 1792),
    (16, 3072, 112),
)


def _grouped_type():
    import external_expert_reader as native

    grouped = getattr(native, "GroupedExpertBatch", None)
    if grouped is None:
        pytest.skip("GroupedExpertBatch native API is not implemented")
    return native, grouped


@pytest.fixture(scope="module")
def sparse_records(tmp_path_factory):
    path = tmp_path_factory.mktemp("grouped-experts") / "records.bin"
    prefix = 12_304
    size = prefix + 16 * EXPERT_BYTES
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    os.ftruncate(fd, size)
    for expert in range(16):
        record = prefix + expert * EXPERT_BYTES
        for region, (offset, length) in enumerate(
            zip(REGION_OFFSETS, REGION_LENGTHS, strict=True)
        ):
            value = bytes([(expert * 11 + region + 1) % 251]) * 64
            os.pwrite(fd, value, record + offset)
            os.pwrite(fd, value, record + offset + length - len(value))
    os.close(fd)
    return path, prefix


def _fill(batch, fd, prefix, order):
    return batch.fill(
        [fd] * 16,
        [prefix + expert * EXPERT_BYTES for expert in order],
    )


def test_layout_order_bytes_shapes_and_no_copy(sparse_records):
    native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    fd = os.open(path, os.O_RDONLY)
    order = list(reversed(range(16)))
    try:
        batch = grouped_type()
        generation = _fill(batch, fd, prefix, order)
        arrays = batch.arrays()
    finally:
        os.close(fd)
    assert generation == batch.stats()["generation"]
    assert len(arrays) == 6
    assert tuple(value.shape for value in arrays) == SHAPES
    assert all(value.dtype == mx.uint8 for value in arrays)
    stats = dict(batch.stats())
    assert stats["bytes_read"] >= 16 * EXPERT_BYTES
    assert stats["fill_calls"] >= 1
    assert stats["read_calls"] >= 16
    assert stats["short_reads"] == 0
    assert stats["failed_fills"] == 0
    assert stats["live_bytes"] == 16 * EXPERT_BYTES
    for region, value in enumerate(arrays):
        materialized = np.asarray(value)
        for slot, expert in enumerate(order):
            marker = (expert * 11 + region + 1) % 251
            flat = materialized[slot].reshape(-1)
            np.testing.assert_array_equal(flat[:64], marker)
            np.testing.assert_array_equal(flat[-64:], marker)
    addresses = [native.u8_data_address(value) for value in arrays]
    assert tuple(addresses) == tuple(batch.pointers())
    assert all(address > 0 for address in addresses)
    assert len(set(addresses)) == 6


def test_fill_errors_do_not_commit_partial_generation(sparse_records):
    native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    batch = grouped_type()
    fd = os.open(path, os.O_RDONLY)
    try:
        committed = _fill(batch, fd, prefix, range(16))
        with pytest.raises((ValueError, RuntimeError, OSError)):
            batch.fill([fd] * 15, [prefix] * 15)
        assert batch.stats()["generation"] == committed
        with pytest.raises((ValueError, RuntimeError, OSError)):
            batch.fill([fd] * 16, [-1] * 16)
        assert batch.stats()["generation"] == committed
        with pytest.raises((ValueError, RuntimeError, OSError)):
            batch.fill([-1] * 16, [prefix] * 16)
        assert batch.stats()["generation"] == committed
        assert batch.stats()["failed_fills"] >= 3
    finally:
        os.close(fd)


def test_arrays_keep_owner_alive_after_batch_is_destroyed(sparse_records):
    _native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    fd = os.open(path, os.O_RDONLY)
    try:
        batch = grouped_type()
        _fill(batch, fd, prefix, range(16))
        survivor = batch.arrays()[1]
        del batch
        gc.collect()
        mx.eval(survivor)
        assert int(np.asarray(survivor)[0, 0, 0]) == 2
    finally:
        os.close(fd)


def test_same_arrays_observe_synchronized_a_then_b_refill(sparse_records):
    native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    fd = os.open(path, os.O_RDONLY)
    try:
        batch = grouped_type()
        first_generation = _fill(batch, fd, prefix, range(16))
        scales = batch.arrays()[1]
        first_pointers = tuple(batch.pointers())
        first = mx.sum(scales[0].astype(mx.uint32))
        mx.eval(first)
        first_value = int(first.item())

        second_generation = _fill(batch, fd, prefix, reversed(range(16)))
        assert second_generation == first_generation + 1
        assert tuple(batch.pointers()) == first_pointers
        assert native.u8_data_address(batch.arrays()[1]) == first_pointers[1]
        second = mx.sum(scales[0].astype(mx.uint32))
        mx.eval(second)
        second_value = int(second.item())
        assert first_value != second_value
    finally:
        os.close(fd)


def test_benchmark_source_contains_no_stack_or_per_expert_mlx_arrays():
    import benchmark_direct_grouped_ingestion as benchmark

    source = inspect.getsource(benchmark)
    assert "mx.stack" not in source
    assert "packed_expert_arrays" not in source
    assert "pread_expert(" not in inspect.getsource(benchmark._measure_grouped)


def test_persistent_workers_reuse_threads_and_report_jobs(sparse_records):
    _native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    fd = os.open(path, os.O_RDONLY)
    try:
        batch = grouped_type(persistent_workers=True)
        assert batch.stats()["persistent_workers"] is True
        assert batch.stats()["worker_jobs"] == 0
        assert _fill(batch, fd, prefix, range(16)) == 1
        assert _fill(batch, fd, prefix, reversed(range(16))) == 2
        stats = dict(batch.stats())
        assert stats["generation"] == 2
        assert stats["successful_fills"] == 2
        assert stats["worker_jobs"] == 32
    finally:
        os.close(fd)


def test_default_keeps_spawn_per_fill_behavior(sparse_records):
    _native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    fd = os.open(path, os.O_RDONLY)
    try:
        batch = grouped_type()
        assert batch.stats()["persistent_workers"] is False
        _fill(batch, fd, prefix, range(16))
        assert batch.stats()["worker_jobs"] == 16
    finally:
        os.close(fd)


def test_persistent_worker_fill_calls_are_serialized(sparse_records):
    _native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    fd = os.open(path, os.O_RDONLY)
    batch = grouped_type(persistent_workers=True)
    generations = []
    errors = []

    def run_fill(reverse):
        try:
            order = reversed(range(16)) if reverse else range(16)
            generations.append(_fill(batch, fd, prefix, order))
        except Exception as exc:  # noqa: BLE001 - assert cross-thread failures
            errors.append(exc)

    try:
        threads = [
            threading.Thread(target=run_fill, args=(index % 2,))
            for index in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
        assert errors == []
        assert sorted(generations) == [1, 2, 3]
        assert batch.stats()["worker_jobs"] == 48
    finally:
        os.close(fd)


def test_persistent_worker_validation_error_publishes_no_job(sparse_records):
    _native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    fd = os.open(path, os.O_RDONLY)
    try:
        batch = grouped_type(persistent_workers=True)
        with pytest.raises((ValueError, RuntimeError, OSError)):
            batch.fill([fd] * 15 + [-1], [prefix] * 16)
        stats = dict(batch.stats())
        assert stats["generation"] == 0
        assert stats["failed_fills"] == 1
        assert stats["worker_jobs"] == 0
    finally:
        os.close(fd)


def test_persistent_worker_io_errors_are_aggregated_without_commit(sparse_records):
    _native, grouped_type = _grouped_type()
    path, prefix = sparse_records
    # fstat/extent validation succeeds, but preadv on this write-only fd
    # fails inside every persistent worker with EBADF.
    fd = os.open(path, os.O_WRONLY)
    try:
        batch = grouped_type(persistent_workers=True)
        with pytest.raises((OSError, RuntimeError)):
            _fill(batch, fd, prefix, range(16))
        stats = dict(batch.stats())
        assert stats["generation"] == 0
        assert stats["successful_fills"] == 0
        assert stats["failed_fills"] == 1
        assert stats["worker_jobs"] == 16
    finally:
        os.close(fd)


def test_idle_persistent_workers_destroy_promptly():
    _native, grouped_type = _grouped_type()
    batch = grouped_type(persistent_workers=True)
    started = time.perf_counter()
    del batch
    gc.collect()
    assert time.perf_counter() - started < 2.0
