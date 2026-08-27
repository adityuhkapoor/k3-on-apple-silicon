"""Focused correctness/lifetime tests for page-aligned expert-record mmap."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from external_expert_ingestion import _plan_for
from safetensor_reader import SafeTensorShard


EXPERT_BYTES = 17_547_264
OFFSETS = (0, 5_505_024, 5_849_088, 11_354_112, 11_698_176, 17_203_200)
LENGTHS = (5_505_024, 344_064, 5_505_024, 344_064, 5_505_024, 344_064)
REAL_SHARD = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe" / "model-00034-of-000096.safetensors"


def _native():
    import external_expert_reader

    if external_expert_reader.mmap_expert_record is None:
        pytest.skip("native extension was built without expert-record mmap")
    return external_expert_reader


def test_unaligned_record_mapping_is_no_copy_exact_and_lifetime_safe(tmp_path):
    native = _native()
    absolute_offset = 12_304  # uint32-aligned, deliberately not page-aligned
    path = tmp_path / "unaligned-record.bin"
    pattern = (np.arange(EXPERT_BYTES, dtype=np.uint64) % 251).astype(np.uint8)
    with path.open("wb") as stream:
        stream.write(bytes(absolute_offset))
        stream.write(memoryview(pattern))

    result = native.mmap_expert_record(str(path), absolute_offset)
    arrays, mapping_base, record_base, mapped_length = result[:6], *result[6:]
    assert record_base - mapping_base == absolute_offset % os.sysconf("SC_PAGE_SIZE")
    assert mapped_length == EXPERT_BYTES + (record_base - mapping_base)
    assert [native.u8_data_address(value) for value in arrays] == [
        record_base + offset for offset in OFFSETS
    ]
    assert sum(value.size for value in arrays) == EXPERT_BYTES

    for value, offset, length in zip(arrays, OFFSETS, LENGTHS, strict=True):
        actual = np.asarray(value).reshape(-1)
        np.testing.assert_array_equal(actual[:64], pattern[offset : offset + 64])
        np.testing.assert_array_equal(
            actual[-64:], pattern[offset + length - 64 : offset + length]
        )

    survivor = arrays[-1]
    del arrays, result
    gc.collect()
    mx.eval(survivor)
    np.testing.assert_array_equal(
        np.asarray(survivor).reshape(-1)[-64:], pattern[-64:]
    )


@pytest.mark.skipif(
    os.environ.get("K3_MMAP_EXPERT_REAL_TESTS") != "1",
    reason="set K3_MMAP_EXPERT_REAL_TESTS=1 for a real layer-33 record",
)
def test_real_record_survives_internal_fd_close_and_matches_pread():
    native = _native()
    if not REAL_SHARD.is_file():
        pytest.skip(f"real shard absent: {REAL_SHARD}")
    shard = SafeTensorShard(REAL_SHARD)
    prefix = "language_model.model.layers.33.block_sparse_moe.experts"
    plan = _plan_for(shard, 615, prefix)
    result = native.mmap_expert_record(str(REAL_SHARD), plan.absolute_start)
    arrays, record_base = result[:6], result[7]
    assert [native.u8_data_address(value) for value in arrays] == [
        record_base + offset for offset in OFFSETS
    ]
    fd = os.open(REAL_SHARD, os.O_RDONLY)
    try:
        for value, offset in zip(arrays, OFFSETS, strict=True):
            expected = os.pread(fd, 64, plan.absolute_start + offset)
            np.testing.assert_array_equal(
                np.asarray(value).reshape(-1)[:64],
                np.frombuffer(expected, dtype=np.uint8),
            )
    finally:
        os.close(fd)
        shard.close()
