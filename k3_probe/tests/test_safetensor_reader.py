import json
import struct
from pathlib import Path

import numpy as np
import pytest

from safetensor_reader import SafeTensorShard

# A shard known-complete at the time this test was written (Layer 0, dense,
# ~2.2 GiB). Only read, never written -- a live download is filling in the
# rest of the cache concurrently.
REAL_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
REAL_SHARD = REAL_CACHE / "model-00001-of-000096.safetensors"
REAL_TENSOR = "language_model.model.layers.0.self_attn.A_log"


def test_selective_bf16_row(tmp_path):
    values = np.array(
        [[0x3F80, 0x4000, 0x4040], [0x4080, 0x40A0, 0x40C0]], dtype="<u2"
    )
    header = json.dumps(
        {
            "embedding": {
                "dtype": "BF16",
                "shape": [2, 3],
                "data_offsets": [0, values.nbytes],
            }
        },
        separators=(",", ":"),
    ).encode()
    path = tmp_path / "tiny.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + values.tobytes())

    shard = SafeTensorShard(path)
    np.testing.assert_array_equal(shard.read_raw_region("embedding", 2, 4), values.tobytes()[2:6])
    np.testing.assert_allclose(shard.bf16_row("embedding", 1), [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(shard.numpy_mmap("embedding"), values)


def test_reads_real_shard_tensor_with_exact_byte_length_and_dtype():
    if not REAL_SHARD.exists():
        pytest.skip(f"no local Kimi-K3 shard at {REAL_SHARD}")
    shard = SafeTensorShard(REAL_SHARD)
    if REAL_TENSOR not in shard.tensors:
        pytest.skip(f"{REAL_TENSOR} not present in {REAL_SHARD.name}")

    info = shard.info(REAL_TENSOR)
    assert info.dtype == "F32"
    assert info.shape == (128,)

    raw = shard.read_raw(REAL_TENSOR)
    assert len(raw) == 128 * 4 == info.end - info.start
