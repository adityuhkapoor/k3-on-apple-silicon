"""Byte-identical checks for the persistent-fd / batched read path in
safetensor_reader.py, verified against a naive fresh-open-fresh-close pread
per tensor (the pattern the original implementation used).
"""

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from safetensor_reader import SafeTensorShard

REAL_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
REAL_SHARD = REAL_CACHE / "model-00001-of-000096.safetensors"


def _naive_read(path: Path, data_start: int, start: int, end: int) -> bytes:
    """Mirrors the pre-optimization read: open, pread, close per call."""
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.pread(fd, end - start, data_start + start)
    finally:
        os.close(fd)


def _make_tmp_shard(tmp_path: Path) -> tuple[Path, dict[str, bytes]]:
    small = np.arange(4, dtype="<f4").tobytes()  # 16 bytes: KB-scale stand-in
    mid = np.arange(4096, dtype="<f4").tobytes()  # 16 KiB
    large = np.arange(1_000_000, dtype="<f4").tobytes()  # ~3.8 MiB
    payload = small + mid + large
    header = {
        "small": {"dtype": "F32", "shape": [4], "data_offsets": [0, len(small)]},
        "mid": {
            "dtype": "F32",
            "shape": [4096],
            "data_offsets": [len(small), len(small) + len(mid)],
        },
        "large": {
            "dtype": "F32",
            "shape": [1_000_000],
            "data_offsets": [
                len(small) + len(mid),
                len(small) + len(mid) + len(large),
            ],
        },
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    path = tmp_path / "sample.safetensors"
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)
    return path, {"small": small, "mid": mid, "large": large}


def test_read_raw_matches_naive_open_close_per_call(tmp_path):
    path, expected = _make_tmp_shard(tmp_path)
    shard = SafeTensorShard(path)
    for name, want in expected.items():
        info = shard.info(name)
        naive = _naive_read(path, shard.data_start, info.start, info.end)
        assert naive == want
        assert shard.read_raw(name) == want
    shard.close()


def test_read_many_matches_naive_and_single_reads(tmp_path):
    path, expected = _make_tmp_shard(tmp_path)
    shard = SafeTensorShard(path)
    names = list(expected)
    batch = shard.read_many(names)
    for name in names:
        info = shard.info(name)
        naive = _naive_read(path, shard.data_start, info.start, info.end)
        assert batch[name] == naive == expected[name] == shard.read_raw(name)
    shard.close()


def test_read_many_empty_returns_empty_dict(tmp_path):
    path, _ = _make_tmp_shard(tmp_path)
    with SafeTensorShard(path) as shard:
        assert shard.read_many([]) == {}


def test_adjacent_tensors_coalesce_into_one_group(tmp_path):
    path, expected = _make_tmp_shard(tmp_path)
    with SafeTensorShard(path) as shard:
        names = list(expected)
        groups = shard.coalescing_plan(names, max_gap=4 * 1024 * 1024)
        # small, mid, large are laid out back-to-back with zero gap.
        assert len(groups) == 1
        assert sum(len(g.members) for g in groups) == len(names)

        groups_tight = shard.coalescing_plan(names, max_gap=0)
        assert len(groups_tight) == 1  # still contiguous even with max_gap=0


def test_close_then_read_raises(tmp_path):
    path, _ = _make_tmp_shard(tmp_path)
    shard = SafeTensorShard(path)
    shard.close()
    shard.close()  # idempotent, must not raise
    with pytest.raises(OSError):
        shard.read_raw("small")


def test_real_shard_byte_identical_varied_sizes():
    """KB-scale, mid-size, and large tensors from a real shard, all three
    read paths (naive per-call open/close, single read_raw, batched
    read_many) must return identical bytes.
    """
    if not REAL_SHARD.exists():
        pytest.skip(f"no local Kimi-K3 shard at {REAL_SHARD}")
    shard = SafeTensorShard(REAL_SHARD)
    sizes = sorted(
        ((info.end - info.start, name) for name, info in shard.tensors.items())
    )
    if len(sizes) < 3:
        pytest.skip("shard does not have enough tensors for a varied-size sample")

    kb_scale = next((n for sz, n in sizes if sz <= 64 * 1024), sizes[0][1])
    large = sizes[-1][1]
    mid_target = sizes[len(sizes) // 2][0]
    mid = min(sizes, key=lambda sn: abs(sn[0] - mid_target))[1]
    names = sorted({kb_scale, mid, large})

    naive = {}
    for name in names:
        info = shard.info(name)
        naive[name] = _naive_read(shard.path, shard.data_start, info.start, info.end)

    single = {name: shard.read_raw(name) for name in names}
    batch = shard.read_many(names)

    for name in names:
        size = shard.info(name).end - shard.info(name).start
        assert single[name] == naive[name], f"read_raw mismatch on {name} ({size:,} bytes)"
        assert batch[name] == naive[name], f"read_many mismatch on {name} ({size:,} bytes)"

    shard.close()
