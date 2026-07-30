"""Small selective safetensors reader for disk-backed K3 experiments."""

from __future__ import annotations

import json
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DTYPES = {
    "F32": np.dtype("<f4"),
    "U8": np.dtype("u1"),
    "BF16": np.dtype("<u2"),
}

DEFAULT_MAX_GAP = 4 * 1024 * 1024
_MAX_PREAD_CHUNK = 512 * 1024 * 1024  # os.pread can EINVAL near/above 2 GiB on macOS


def _pread_exact(fd: int, length: int, offset: int, label: str) -> bytes:
    """pread exactly length bytes, splitting into sub-chunks for very large reads.

    A single coalesced group (or a >2 GiB tensor) can exceed the read size
    some platforms accept in one os.pread call, so this loops in bounded
    chunks and concatenates rather than assuming one syscall always suffices.
    """
    if length <= _MAX_PREAD_CHUNK:
        data = os.pread(fd, length, offset)
        if len(data) != length:
            raise EOFError(
                f"{label} needs {length:,} bytes but only {len(data):,} were available"
            )
        return data
    chunks: list[bytes] = []
    remaining = length
    pos = offset
    while remaining > 0:
        chunk = os.pread(fd, min(_MAX_PREAD_CHUNK, remaining), pos)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
        pos += len(chunk)
    data = b"".join(chunks)
    if len(data) != length:
        raise EOFError(
            f"{label} needs {length:,} bytes but only {len(data):,} were available"
        )
    return data


@dataclass(frozen=True)
class TensorInfo:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass
class _Group:
    start: int
    end: int
    members: list[tuple[str, int, int]]  # name, absolute start, absolute end


def _plan_groups(
    names: list[str], tensors: dict[str, TensorInfo], data_start: int, max_gap: int
) -> list[_Group]:
    """Sort tensor spans and merge ones separated by at most max_gap bytes."""
    spans = sorted(
        ((data_start + tensors[n].start, data_start + tensors[n].end, n) for n in names)
    )
    groups: list[_Group] = []
    for abs_start, abs_end, name in spans:
        if groups and abs_start - groups[-1].end <= max_gap:
            groups[-1].end = max(groups[-1].end, abs_end)
            groups[-1].members.append((name, abs_start, abs_end))
        else:
            groups.append(_Group(abs_start, abs_end, [(name, abs_start, abs_end)]))
    return groups


class SafeTensorShard:
    """Read named tensors with pread, leaving unrelated bytes on disk.

    Keeps one file descriptor open for the instance's lifetime instead of
    opening/closing per read: os.pread takes an explicit offset and does not
    touch the shared file position, so concurrent pread calls from multiple
    threads on the same fd are safe without a lock around the read itself.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            self.header_size = struct.unpack("<Q", stream.read(8))[0]
            raw_header = json.loads(stream.read(self.header_size))
        raw_header.pop("__metadata__", None)
        self.data_start = 8 + self.header_size
        self.tensors = {
            name: TensorInfo(
                dtype=value["dtype"],
                shape=tuple(value["shape"]),
                start=value["data_offsets"][0],
                end=value["data_offsets"][1],
            )
            for name, value in raw_header.items()
        }
        self._fd = os.open(self.path, os.O_RDONLY)
        self._close_lock = threading.Lock()
        self._closed = False
        self._coalescing_plans: dict[tuple[tuple[str, ...], int], list[_Group]] = {}

    def close(self) -> None:
        with self._close_lock:
            if not self._closed:
                os.close(self._fd)
                self._closed = True

    def __enter__(self) -> "SafeTensorShard":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def info(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def fileno(self) -> int:
        """Return the live read-only descriptor for native exact-offset readers."""
        if self._closed:
            raise ValueError(f"shard is closed: {self.path}")
        return self._fd

    def read_raw(self, name: str) -> bytes:
        info = self.info(name)
        length = info.end - info.start
        return self.read_raw_region(name, 0, length)

    def read_raw_region(self, name: str, offset: int, length: int) -> bytes:
        """Read a byte range within one tensor without reading the whole tensor."""
        info = self.info(name)
        tensor_length = info.end - info.start
        if offset < 0 or length < 0 or offset + length > tensor_length:
            raise ValueError(
                f"requested [{offset:,}, {offset + length:,}) outside "
                f"{name}'s {tensor_length:,} bytes"
            )
        return _pread_exact(self._fd, length, self.data_start + info.start + offset, name)

    def read_many(
        self, names: list[str], *, max_gap: int = DEFAULT_MAX_GAP
    ) -> dict[str, bytes]:
        """Read many whole tensors, coalescing nearby ones into one pread each.

        Groups tensor spans that are within max_gap bytes of each other and
        issues a single os.pread per group, then slices each tensor's bytes
        back out of the shared buffer. Cuts syscall count for shards with
        many small, tightly packed tensors (norms, biases, router weights).
        """
        if not names:
            return {}
        groups = _plan_groups(names, self.tensors, self.data_start, max_gap)
        out: dict[str, bytes] = {}
        for group in groups:
            length = group.end - group.start
            blob = _pread_exact(
                self._fd, length, group.start, f"group [{group.start:,}, {group.end:,})"
            )
            for name, abs_start, abs_end in group.members:
                out[name] = blob[abs_start - group.start : abs_end - group.start]
        return out

    def numpy_many(
        self,
        names: list[str],
        *,
        max_gap: int = DEFAULT_MAX_GAP,
        bf16_as_float32: bool = True,
        cache_plan: bool = False,
    ) -> dict[str, np.ndarray]:
        if not names:
            return {}
        if cache_plan:
            key = (tuple(names), max_gap)
            groups = self._coalescing_plans.get(key)
            if groups is None:
                groups = _plan_groups(names, self.tensors, self.data_start, max_gap)
                self._coalescing_plans[key] = groups
        else:
            groups = _plan_groups(names, self.tensors, self.data_start, max_gap)
        out: dict[str, np.ndarray] = {}
        for group in groups:
            blob = _pread_exact(
                self._fd,
                group.end - group.start,
                group.start,
                f"group [{group.start:,}, {group.end:,})",
            )
            # memoryview slicing is zero-copy.  Each NumPy array retains its
            # view (and therefore the shared bytes object) as its base, so the
            # group buffer remains alive until every tensor consumer is done.
            view = memoryview(blob)
            for name, abs_start, abs_end in group.members:
                info = self.info(name)
                data = view[abs_start - group.start : abs_end - group.start]
                array = np.frombuffer(data, dtype=DTYPES[info.dtype]).reshape(info.shape)
                if info.dtype == "BF16" and bf16_as_float32:
                    array = (array.astype(np.uint32) << 16).view(np.float32)
                out[name] = array
        return out

    def coalescing_plan(self, names: list[str], max_gap: int = DEFAULT_MAX_GAP) -> list[_Group]:
        """Expose the group plan for inspection/testing without issuing reads."""
        return _plan_groups(names, self.tensors, self.data_start, max_gap)

    def bf16_row(self, name: str, row: int) -> np.ndarray:
        """Selectively read one row from a two-dimensional BF16 tensor."""
        info = self.info(name)
        if info.dtype != "BF16" or len(info.shape) != 2:
            raise ValueError(f"{name} is not a two-dimensional BF16 tensor")
        rows, columns = info.shape
        if not 0 <= row < rows:
            raise IndexError(f"row {row} outside [0, {rows})")
        raw = self.read_raw_region(name, row * columns * 2, columns * 2)
        packed = np.frombuffer(raw, dtype=DTYPES["BF16"])
        return (packed.astype(np.uint32) << 16).view(np.float32)

    def numpy(self, name: str, *, bf16_as_float32: bool = True) -> np.ndarray:
        info = self.info(name)
        array = np.frombuffer(self.read_raw(name), dtype=DTYPES[info.dtype])
        array = array.reshape(info.shape)
        if info.dtype == "BF16" and bf16_as_float32:
            expanded = array.astype(np.uint32) << 16
            return expanded.view(np.float32)
        return array

    def numpy_mmap(self, name: str) -> np.memmap:
        """Map one tensor without first copying it through a Python bytes object."""
        info = self.info(name)
        return np.memmap(
            self.path,
            dtype=DTYPES[info.dtype],
            mode="r",
            offset=self.data_start + info.start,
            shape=info.shape,
            order="C",
        )


# ---------------------------------------------------------------------------
# Process-wide shard cache. A shard's header (JSON-parsed into `self.tensors`)
# is 100% static for the life of the process -- every token, every layer
# reads the identical shard file. Measured: constructing SafeTensorShard for
# a typical MoE-layer shard (~5,400 tensor entries: ~256 experts x several
# tensors each, plus attention/router/norm weights) costs ~5.3ms EVEN FULLY
# OS-page-cache warm (pure JSON-parse + TensorInfo/dict-construction CPU
# cost, not disk I/O) -- confirmed by repeated construction of the same file
# in a loop. The real per-token hot path (benchmark_multilayer.run_layer,
# benchmark_token_window.run_layer0/load_embedding, generate_token.
# apply_exit_path) previously called `SafeTensorShard(path)` fresh on every
# layer of every token, re-paying that ~5.3ms parse 92 times per token
# (~488ms) for bytes that never change. get_shard() memoizes by resolved
# path so each of the ~96 shard files is opened and parsed exactly once per
# process; reads still go through read_raw/read_raw_region at the same
# offsets, so this changes only WHEN the header is parsed, never what bytes
# are read or how weights are computed -- no numerical effect.
# Not thread-safe (same single-process, single-caller-at-a-time assumption
# as SafeTensorShard itself). Callers that need a private, independently
# closeable shard on a background thread (expert_prefetch.py) should keep
# constructing SafeTensorShard directly rather than sharing this cache.
# ---------------------------------------------------------------------------

_SHARD_CACHE: dict[str, "SafeTensorShard"] = {}


def get_shard(path: str | Path) -> "SafeTensorShard":
    """Return a process-wide memoized SafeTensorShard for `path`.

    Constructs (opens + parses the header) at most once per distinct path
    for the life of the process; every later call for the same path returns
    the identical cached instance immediately (a dict lookup).
    """
    key = str(Path(path))
    shard = _SHARD_CACHE.get(key)
    if shard is None:
        shard = SafeTensorShard(key)
        _SHARD_CACHE[key] = shard
    return shard
