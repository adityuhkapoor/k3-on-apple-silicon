"""HTTP Range-request safetensors reader: the network twin of safetensor_reader.py.

Fetches only the bytes a caller asks for, via Range requests against the
Hugging Face resolve URL, instead of pread on a local file. Falls back to
local disk transparently once a shard has finished downloading underneath it.
Mirrors safetensor_reader.SafeTensorShard's method names and return shapes so
callers can swap backends with minimal change.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import HfApi, hf_hub_url

from safetensor_reader import DTYPES, SafeTensorShard, TensorInfo

REPO_ID = "moonshotai/Kimi-K3"
REVISION = "main"
DEFAULT_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
HEADER_DIRNAME = ".headers"
CONNECT_TIMEOUT = 15
READ_TIMEOUT = 60
DEFAULT_MAX_RETRIES = 6
DEFAULT_WORKERS = 8
DEFAULT_MAX_GAP = 4 * 1024 * 1024


class SourceBoundAdapter(requests.adapters.HTTPAdapter):
    """Pin every connection to a local source IP, selecting the network interface."""

    def __init__(self, source_ip: str, **kwargs: object) -> None:
        self._source_address = (source_ip, 0)
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
        kwargs["source_address"] = self._source_address
        super().init_poolmanager(connections, maxsize, block=block, **kwargs)


def _safe_repo_dirname(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def _header_cache_dir(cache: Path, repo_id: str) -> Path:
    return cache / HEADER_DIRNAME / _safe_repo_dirname(repo_id)


def build_session(source_ip: str | None, workers: int) -> requests.Session:
    session = requests.Session()
    if source_ip:
        adapter = SourceBoundAdapter(source_ip, pool_connections=workers, pool_maxsize=workers)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
    return session


def http_get_range(
    session: requests.Session,
    url: str,
    start: int,
    length: int,
    *,
    headers_base: dict | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> bytes:
    """Fetch exactly [start, start+length) via Range. Raises loudly on a 200."""
    headers = dict(headers_base or {})
    headers["Range"] = f"bytes={start}-{start + length - 1}"
    attempt = 0
    last_error: Exception | None = None
    while attempt < max_retries:
        attempt += 1
        try:
            resp = session.get(
                url, headers=headers, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
            )
        except requests.exceptions.RequestException as exc:
            last_error = exc
            time.sleep(min(2**attempt, 60))
            continue
        if resp.status_code == 200:
            last_error = RuntimeError(
                f"server returned 200 instead of 206 for a Range request on {url} "
                f"(bytes={start}-{start + length - 1}); refusing to trust the bytes"
            )
            time.sleep(min(2**attempt, 60))
            continue
        if resp.status_code != 206:
            try:
                resp.raise_for_status()
            except requests.exceptions.RequestException as exc:
                last_error = exc
            else:
                last_error = RuntimeError(f"unexpected status {resp.status_code} for {url}")
            time.sleep(min(2**attempt, 60))
            continue
        data = resp.content
        if len(data) != length:
            last_error = EOFError(
                f"{url} range [{start},{start + length}) returned {len(data):,} bytes, "
                f"expected {length:,}"
            )
            time.sleep(min(2**attempt, 60))
            continue
        return data
    assert last_error is not None
    raise last_error


def _expected_sizes(
    cache: Path, repo_id: str, revision: str, token: str | None, refresh: bool = False
) -> dict[str, int]:
    manifest = _header_cache_dir(cache, repo_id) / f"_sizes.{revision}.json"
    if manifest.exists() and not refresh:
        return json.loads(manifest.read_text())
    api = HfApi()
    info = api.model_info(repo_id, revision=revision, files_metadata=True, token=token)
    sizes = {sib.rfilename: sib.size for sib in info.siblings if sib.size is not None}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(sizes))
    return sizes


def _parse_header_bytes(raw_header: bytes) -> dict[str, TensorInfo]:
    header = json.loads(raw_header)
    header.pop("__metadata__", None)
    return {
        name: TensorInfo(
            dtype=value["dtype"],
            shape=tuple(value["shape"]),
            start=value["data_offsets"][0],
            end=value["data_offsets"][1],
        )
        for name, value in header.items()
    }


def _tensors_to_json(tensors: dict[str, TensorInfo]) -> str:
    return json.dumps(
        {
            name: {"dtype": info.dtype, "shape": list(info.shape), "start": info.start, "end": info.end}
            for name, info in tensors.items()
        }
    )


def _tensors_from_json(raw: str) -> dict[str, TensorInfo]:
    data = json.loads(raw)
    return {
        name: TensorInfo(dtype=v["dtype"], shape=tuple(v["shape"]), start=v["start"], end=v["end"])
        for name, v in data.items()
    }


@dataclass
class _Group:
    start: int
    end: int
    members: list[tuple[str, int, int]]  # name, absolute start, absolute end


def _plan_groups(
    names: list[str], tensors: dict[str, TensorInfo], data_start: int, max_gap: int
) -> list[_Group]:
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


class RemoteSafeTensorShard:
    """Read named tensors from a K3 shard over HTTPS Range requests.

    Reads locally with pread instead whenever the shard's on-disk size
    already matches the size Hugging Face reports for it, so this class
    stays correct as the bulk download completes shards underneath it.
    """

    def __init__(
        self,
        filename: str,
        *,
        repo_id: str = REPO_ID,
        revision: str = REVISION,
        cache: Path = DEFAULT_CACHE,
        token: str | None = None,
        source_ip: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        workers: int = DEFAULT_WORKERS,
        force_remote: bool = False,
        refresh_manifest: bool = False,
    ):
        self.filename = filename
        self.repo_id = repo_id
        self.revision = revision
        self.cache = cache
        self.token = token
        self.max_retries = max_retries
        self.workers = workers

        self._local_path = cache / filename
        self._expected_size = _expected_sizes(cache, repo_id, revision, token, refresh_manifest).get(
            filename
        )

        self.is_local = (not force_remote) and self._local_matches()
        self._local: SafeTensorShard | None = None
        self._session: requests.Session | None = None
        self._url: str | None = None
        self._headers_base = {"Authorization": f"Bearer {token}"} if token else {}

        if self.is_local:
            self._local = SafeTensorShard(self._local_path)
            self.header_size = self._local.header_size
            self.data_start = self._local.data_start
            self.tensors = self._local.tensors
        else:
            self._session = build_session(source_ip, workers)
            self._url = hf_hub_url(repo_id, filename, revision=revision)
            self.header_size, self.tensors = self._load_header()
            self.data_start = 8 + self.header_size

    def _local_matches(self) -> bool:
        if self._expected_size is None or not self._local_path.exists():
            return False
        return self._local_path.stat().st_size == self._expected_size

    def _header_cache_path(self) -> Path:
        return _header_cache_dir(self.cache, self.repo_id) / f"{self.filename}.{self.revision}.header.json"

    def _load_header(self) -> tuple[int, dict[str, TensorInfo]]:
        cache_path = self._header_cache_path()
        if cache_path.exists():
            cached = json.loads(cache_path.read_text())
            return cached["header_size"], _tensors_from_json(cached["tensors"])
        size_bytes = self._range(0, 8)
        header_size = struct.unpack("<Q", size_bytes)[0]
        raw_header = self._range(8, header_size)
        tensors = _parse_header_bytes(raw_header)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"header_size": header_size, "tensors": _tensors_to_json(tensors)}))
        return header_size, tensors

    def _range(self, start: int, length: int) -> bytes:
        assert self._session is not None and self._url is not None
        return http_get_range(
            self._session, self._url, start, length,
            headers_base=self._headers_base, max_retries=self.max_retries,
        )

    def info(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def read_raw(self, name: str) -> bytes:
        info = self.info(name)
        length = info.end - info.start
        return self.read_raw_region(name, 0, length)

    def read_raw_region(self, name: str, offset: int, length: int) -> bytes:
        if self.is_local:
            assert self._local is not None
            return self._local.read_raw_region(name, offset, length)
        info = self.info(name)
        tensor_length = info.end - info.start
        if offset < 0 or length < 0 or offset + length > tensor_length:
            raise ValueError(
                f"requested [{offset:,}, {offset + length:,}) outside "
                f"{name}'s {tensor_length:,} bytes"
            )
        data = self._range(self.data_start + info.start + offset, length)
        if len(data) != length:
            raise EOFError(f"{name} needs {length:,} bytes but only {len(data):,} were available")
        return data

    def bf16_row(self, name: str, row: int) -> np.ndarray:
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

    def numpy_mmap(self, name: str) -> np.ndarray:
        """Local: a true memmap. Remote: a plain array fetched over the network."""
        if self.is_local:
            assert self._local is not None
            return self._local.numpy_mmap(name)
        info = self.info(name)
        array = np.frombuffer(self.read_raw(name), dtype=DTYPES[info.dtype])
        return array.reshape(info.shape)

    def fetch_many(
        self, names: list[str], *, workers: int | None = None, max_gap: int = DEFAULT_MAX_GAP
    ) -> dict[str, bytes]:
        """Fetch many tensors' raw bytes, coalescing nearby ones into one Range each."""
        if not names:
            return {}
        workers = workers or self.workers
        if self.is_local:
            assert self._local is not None
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                results = list(pool.map(self._local.read_raw, names))
            return dict(zip(names, results))

        groups = _plan_groups(names, self.tensors, self.data_start, max_gap)

        def fetch_group(group: _Group) -> tuple[_Group, bytes]:
            blob = self._range(group.start, group.end - group.start)
            return group, blob

        out: dict[str, bytes] = {}
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for group, blob in pool.map(fetch_group, groups):
                for name, abs_start, abs_end in group.members:
                    out[name] = blob[abs_start - group.start : abs_end - group.start]
        return out

    def numpy_many(
        self,
        names: list[str],
        *,
        workers: int | None = None,
        max_gap: int = DEFAULT_MAX_GAP,
        bf16_as_float32: bool = True,
    ) -> dict[str, np.ndarray]:
        raw = self.fetch_many(names, workers=workers, max_gap=max_gap)
        out = {}
        for name, data in raw.items():
            info = self.info(name)
            array = np.frombuffer(data, dtype=DTYPES[info.dtype]).reshape(info.shape)
            if info.dtype == "BF16" and bf16_as_float32:
                array = (array.astype(np.uint32) << 16).view(np.float32)
            out[name] = array
        return out

    def coalescing_plan(self, names: list[str], max_gap: int = DEFAULT_MAX_GAP) -> list[_Group]:
        """Expose the group plan for inspection/testing without issuing requests."""
        return _plan_groups(names, self.tensors, self.data_start, max_gap)


# ---------------------------------------------------------------------------
# Self-test / validation CLI
# ---------------------------------------------------------------------------


def _pick_sample_tensors(local: SafeTensorShard, count: int) -> list[str]:
    sizes = sorted(
        ((info.end - info.start, name) for name, info in local.tensors.items())
    )
    if len(sizes) <= count:
        return [name for _, name in sizes]
    idxs = [int(i * (len(sizes) - 1) / (count - 1)) for i in range(count)]
    return [sizes[i][1] for i in idxs]


def _pick_expert_bundle(local: SafeTensorShard, n_experts: int, seed: int) -> list[str]:
    expert_ids = sorted(
        {
            name.split(".experts.")[1].split(".")[0]
            for name in local.tensors
            if ".experts." in name
        },
        key=int,
    )
    if not expert_ids:
        return []
    rng = random.Random(seed)
    chosen = rng.sample(expert_ids, min(n_experts, len(expert_ids)))
    prefix = next(name.split(".experts.")[0] for name in local.tensors if ".experts." in name)
    suffixes = ["w1.weight_packed", "w1.weight_scale", "w2.weight_packed", "w2.weight_scale", "w3.weight_packed", "w3.weight_scale"]
    return [f"{prefix}.experts.{eid}.{suf}" for eid in chosen for suf in suffixes]


def run_self_test(args: argparse.Namespace) -> int:
    local_path = args.cache / args.shard
    if not local_path.exists():
        print(f"FAIL: {local_path} does not exist locally; pick a shard verify_shards.py reports complete", file=sys.stderr)
        return 1
    local = SafeTensorShard(local_path)
    print(f"shard: {args.shard} ({local_path.stat().st_size / 2**30:.3f} GiB, {len(local.tensors)} tensors)")

    remote = RemoteSafeTensorShard(
        args.shard, repo_id=args.repo, cache=args.cache, token=args.token,
        source_ip=args.source_ip, workers=args.workers, force_remote=True,
    )
    print(f"remote reader is_local={remote.is_local} (expect False with --force-remote)")
    if remote.is_local:
        print("FAIL: --force-remote did not force the network path", file=sys.stderr)
        return 1

    if set(remote.tensors) != set(local.tensors):
        print("FAIL: remote header tensor set differs from local header", file=sys.stderr)
        return 1
    for name, linfo in local.tensors.items():
        rinfo = remote.tensors[name]
        if (linfo.dtype, linfo.shape, linfo.start, linfo.end) != (rinfo.dtype, rinfo.shape, rinfo.start, rinfo.end):
            print(f"FAIL: header mismatch for {name}", file=sys.stderr)
            return 1
    print(f"header check: OK, {len(local.tensors)} tensors match exactly (dtype/shape/offsets)")

    sample = _pick_sample_tensors(local, args.n_sample)
    print(f"\n--- single-fetch byte-identical check ({len(sample)} tensors, varying size) ---")
    all_match = True
    latencies = []
    for name in sample:
        info = local.info(name)
        size = info.end - info.start
        t0 = time.monotonic()
        remote_bytes = remote.read_raw(name)
        dt = time.monotonic() - t0
        latencies.append(dt)
        local_bytes = local.read_raw(name)
        match = remote_bytes == local_bytes
        all_match &= match
        status = "OK" if match else "MISMATCH"
        print(f"  {status:8s} {name}  {size:>12,} bytes  latency={dt*1000:7.1f} ms")
        if not match:
            print(f"    FAIL: byte mismatch on {name}", file=sys.stderr)

    if not all_match:
        print("\nBLOCKING DEFECT: at least one tensor did not match byte-for-byte.", file=sys.stderr)
        return 1

    print(f"\nall {len(sample)} tensors byte-identical between remote (network) and local (pread) paths")
    if latencies:
        print(
            f"single-fetch latency: min={min(latencies)*1000:.1f}ms "
            f"median={sorted(latencies)[len(latencies)//2]*1000:.1f}ms max={max(latencies)*1000:.1f}ms"
        )

    print(f"\n--- coalescing check ---")
    bundle = _pick_expert_bundle(local, args.n_experts, args.seed)
    if not bundle:
        print("no expert tensors in this shard; skipping coalescing/throughput checks")
    else:
        groups = remote.coalescing_plan(bundle, max_gap=args.max_gap)
        singles_bytes = sum(local.info(n).end - local.info(n).start for n in bundle)
        grouped_bytes = sum(g.end - g.start for g in groups)
        print(
            f"{len(bundle)} tensors across {len(set(n.split('.experts.')[1].split('.')[0] for n in bundle))} experts "
            f"-> {len(groups)} Range request(s) (max_gap={args.max_gap:,} bytes)"
        )
        print(
            f"payload without coalescing would be {singles_bytes/2**20:.2f} MiB tensor bytes; "
            f"coalesced Range spans total {grouped_bytes/2**20:.2f} MiB "
            f"({(grouped_bytes/singles_bytes - 1)*100:.1f}% overhead from padding gaps)"
        )
        coalesced_any = any(len(g.members) > 1 for g in groups)
        print(f"at least one group merged multiple tensors: {coalesced_any}")

        t0 = time.monotonic()
        via_batch = remote.fetch_many(bundle, workers=args.workers, max_gap=args.max_gap)
        batch_dt = time.monotonic() - t0
        mismatch = False
        for name in bundle:
            if via_batch[name] != local.read_raw(name):
                mismatch = True
                print(f"  FAIL: batch/coalesced bytes differ from local for {name}", file=sys.stderr)
        if mismatch:
            print("\nBLOCKING DEFECT: coalesced batch fetch produced wrong bytes for at least one tensor.", file=sys.stderr)
            return 1
        print(f"batch fetch of {len(bundle)} tensors: all byte-identical to local, wall time={batch_dt:.2f}s")
        throughput = (grouped_bytes / 2**20) / batch_dt if batch_dt > 0 else float("inf")
        useful_throughput = (singles_bytes / 2**20) / batch_dt if batch_dt > 0 else float("inf")
        print(
            f"effective throughput: {throughput:.1f} MiB/s of bytes-over-the-wire, "
            f"{useful_throughput:.1f} MiB/s of useful tensor bytes ({singles_bytes/2**20:.2f} MiB payload)"
        )

    print("\nSELF-TEST PASSED")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HTTP Range-request safetensors reader for K3 shards, with a validation self-test.")
    parser.add_argument("--repo", type=str, default=REPO_ID)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--shard", type=str, default="model-00002-of-000096.safetensors")
    parser.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--source-ip", type=str, default="192.168.1.160")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP)
    parser.add_argument("--n-sample", type=int, default=5, help="tensors of varying size to byte-compare")
    parser.add_argument("--n-experts", type=int, default=16, help="experts to bundle for the coalescing/throughput check")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-remote", action="store_true", help="present for CLI symmetry; self-test always forces remote")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.self_test:
        sys.exit(run_self_test(args))
    print("nothing to do; pass --self-test to run the validation suite")


if __name__ == "__main__":
    main()
