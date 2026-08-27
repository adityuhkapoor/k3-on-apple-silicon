"""Feature-gated capability test for no-copy, whole-shard MLX mappings."""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest


REAL_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
LAYER_33_SHARD = REAL_CACHE / "model-00034-of-000096.safetensors"


@pytest.mark.skipif(
    os.environ.get("K3_MMAP_SHARD_TESTS") != "1",
    reason="set K3_MMAP_SHARD_TESTS=1 to map the real layer-33 shard",
)
def test_real_layer33_shard_is_no_copy_and_byte_exact() -> None:
    try:
        from external_expert_reader import mmap_shard_u8, u8_data_address
    except ImportError:
        pytest.skip("external_expert_reader native extension is not installed")
    if mmap_shard_u8 is None:
        pytest.skip("external_expert_reader was built without mmap support")
    if not LAYER_33_SHARD.is_file():
        pytest.skip(f"real layer-33 shard is absent: {LAYER_33_SHARD}")

    mapped, mmap_base, mlx_data, file_size = mmap_shard_u8(str(LAYER_33_SHARD))
    assert file_size == LAYER_33_SHARD.stat().st_size
    assert file_size % 8 == 0
    assert mapped.shape == (file_size // 8, 8)
    assert mapped.dtype == mx.uint8
    assert mmap_base % 8 == 0
    assert mlx_data == mmap_base

    byte_offset = 4096
    byte_count = 64
    fd = os.open(LAYER_33_SHARD, os.O_RDONLY)
    try:
        expected = os.pread(fd, byte_count, byte_offset)
    finally:
        os.close(fd)
    actual = np.asarray(
        mapped[byte_offset // 8 : (byte_offset + byte_count) // 8]
    ).reshape(-1)
    np.testing.assert_array_equal(actual, np.frombuffer(expected, dtype=np.uint8))
    derived = mapped[byte_offset // 8 : (byte_offset + byte_count) // 8]
    mx.eval(derived)
    assert u8_data_address(derived) == mmap_base + byte_offset
