"""Contract tests for default-off position-major union expert ingestion."""

from __future__ import annotations

import gc
import os

import mlx.core as mx
import numpy as np
import pytest


EXPERT_BYTES = 17_547_264
REGION_OFFSETS = (0, 5_505_024, 5_849_088, 11_354_112, 11_698_176, 17_203_200)
REGION_LENGTHS = (5_505_024, 344_064, 5_505_024, 344_064, 5_505_024, 344_064)
SHAPES = (
    (2, 16, 3072, 1792),
    (2, 16, 3072, 112),
    (2, 16, 3584, 1536),
    (2, 16, 3584, 96),
    (2, 16, 3072, 1792),
    (2, 16, 3072, 112),
)


def _native_type():
    import external_expert_reader as native

    batch_type = getattr(native, "UnionGroupedExpertBatch", None)
    if batch_type is None:
        pytest.skip("UnionGroupedExpertBatch native API is not implemented")
    return native, batch_type


@pytest.fixture(scope="module")
def sparse_records(tmp_path_factory):
    path = tmp_path_factory.mktemp("union-grouped-experts") / "records.bin"
    prefix = 12_304
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.ftruncate(fd, prefix + 16 * EXPERT_BYTES)
        for expert in range(16):
            record = prefix + expert * EXPERT_BYTES
            for region, (offset, length) in enumerate(
                zip(REGION_OFFSETS, REGION_LENGTHS, strict=True)
            ):
                value = bytes([(expert * 13 + region + 3) % 251]) * 64
                os.pwrite(fd, value, record + offset)
                os.pwrite(fd, value, record + offset + length - len(value))
    finally:
        os.close(fd)
    return path, prefix


def _fill(batch, fd, prefix, orders):
    order = [expert for position in orders for expert in position]
    return batch.fill(
        [fd] * len(order),
        [prefix + expert * EXPERT_BYTES for expert in order],
    )


def test_union_reads_sources_once_and_preserves_position_major_order(sparse_records):
    native, batch_type = _native_type()
    path, prefix = sparse_records
    first = list(reversed(range(16)))
    second = list(range(16))
    fd = os.open(path, os.O_RDONLY)
    try:
        batch = batch_type(2)
        assert _fill(batch, fd, prefix, (first, second)) == 1
        arrays = batch.arrays()
        stats = dict(batch.stats())
    finally:
        os.close(fd)

    assert tuple(value.shape for value in arrays) == SHAPES
    assert all(value.dtype == mx.uint8 for value in arrays)
    assert stats["source_records"] == 32
    assert stats["unique_source_records"] == 16
    assert stats["bytes_read"] == 16 * EXPERT_BYTES
    assert stats["bytes_copied"] == 32 * EXPERT_BYTES
    assert stats["short_reads"] == 0
    assert stats["allocated_bytes"] == 2 * 16 * EXPERT_BYTES
    assert stats["scratch_bytes"] == 16 * EXPERT_BYTES
    assert len(set(batch.pointers())) == 6
    assert [native.u8_data_address(value) for value in arrays] == batch.pointers()
    for region, value in enumerate(arrays):
        materialized = np.asarray(value)
        for position, order in enumerate((first, second)):
            for slot, expert in enumerate(order):
                marker = (expert * 13 + region + 3) % 251
                flat = materialized[position, slot].reshape(-1)
                np.testing.assert_array_equal(flat[:64], marker)
                np.testing.assert_array_equal(flat[-64:], marker)


def test_union_validation_and_owner_lifetime(sparse_records):
    _native, batch_type = _native_type()
    path, prefix = sparse_records
    with pytest.raises(ValueError):
        batch_type(0)
    with pytest.raises(ValueError):
        batch_type(9)

    fd = os.open(path, os.O_RDONLY)
    try:
        batch = batch_type(2)
        with pytest.raises((ValueError, RuntimeError, OSError)):
            batch.fill([fd] * 31, [prefix] * 31)
        assert batch.stats()["generation"] == 0
        with pytest.raises((ValueError, RuntimeError, OSError)):
            batch.fill([fd] * 31 + [-1], [prefix] * 32)
        assert batch.stats()["generation"] == 0
        _fill(batch, fd, prefix, (range(16), range(16)))
        survivor = batch.arrays()[1]
        del batch
        gc.collect()
        mx.eval(survivor)
        assert int(np.asarray(survivor)[1, 0, 0, 0]) == 4
    finally:
        os.close(fd)
