#!/usr/bin/env python3
"""Resumably download the moonshotai/Kimi-K3 repo using many parallel HTTP
range requests per file (aria2c-style), instead of one stream per file.

Rationale: a single curl stream against us.aws.cdn.hf.co on this machine's
WiFi hit 70-86 MiB/s, but `download_shards.py` (one stream per file, 10-16
files concurrently) only aggregates to ~30-47 MiB/s. N concurrent streams
should never total less than 1 stream, so throughput is being lost to
something other than the network link -- most likely disk write contention
from many interleaved sequential-append streams. This script preallocates
each file to its full size and fetches it with many concurrent range
requests that each write to their own fixed byte offset via os.pwrite, so
writes never conflict and a small number of FILES are processed at a time to
keep disk locality high.

Placement / interop scheme (must not corrupt work in progress from either
script, and must survive crashes at any point):
  - A file already present under its real filename with size == the exact
    Hugging Face API size, and with NO sidecar next to it, is treated as
    already complete and is left completely untouched (this is how both
    `download_shards.py` and this script mark a finished file).
  - A file this script is working on is preallocated to its full expected
    size immediately (via os.truncate) and gets a `<filename>.chunks.json`
    sidecar recording which fixed-size chunks have been fully written and
    fsynced. The sidecar, not the file size, is the source of truth for
    what is actually complete -- file size alone cannot mean "done" here
    because the file is full-size from the very first instant of work.
  - To make the size-alone-never-means-done rule crash-safe, the sidecar
    for a brand new file is written (and fsynced) *before* the file is
    preallocated. That ordering is what guarantees a process kill between
    "create file" and "first chunk written" can never be mistaken later
    for a legitimately complete, pre-existing file.
  - `download_shards.py` leaves partially-downloaded files as
    `<filename>.part` (sequentially appended, no sidecar). If this script
    finds a `.part` file and no sidecar, it adopts the existing bytes as a
    completed *sequential prefix*: it rounds DOWN to the last fully
    complete chunk (bytes past that boundary in a chunk-misaligned partial
    file are never trusted -- that chunk is simply refetched in full), then
    renames the `.part` file onto the real name and grows it to full size.
  - The sidecar is deleted only after every chunk is confirmed done and the
    file size matches the Hugging Face API size exactly.

IMPORTANT operational note: this script and `download_shards.py` must not
both be actively working on the *same* file at the same time. Both scripts
treat "real filename, size == expected, no sidecar" as the single signal
for "fully done" -- but this script's file is full-size from the moment
work starts. If `download_shards.py` were to reach that same filename while
this script still had incomplete chunks, it would see the matching size and
wrongly treat the file as complete, permanently skipping it and leaving
zero-holes. This is only a risk when both scripts run concurrently against
overlapping filenames; using `--only` to point this script at files far
ahead in `download_shards.py`'s queue avoids it during a benchmark, and
fully stopping `download_shards.py` before switching over avoids it for
good.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_url

REPO_ID = "moonshotai/Kimi-K3"
REVISION = "main"
DEFAULT_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
READ_BYTES = 1024 * 1024  # granularity of iter_content reads within a chunk
REPORT_INTERVAL_S = 30.0
MONITOR_TICK_S = 5.0
CONNECT_TIMEOUT = 15
READ_TIMEOUT = 60
SIDECAR_SUFFIX = ".chunks.json"

stop_event = threading.Event()
print_lock = threading.Lock()


def log(msg: str) -> None:
    with print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def handle_sigint(signum: int, frame: object) -> None:
    if not stop_event.is_set():
        log("SIGINT received; finishing in-flight chunks and stopping cleanly (no partial chunk is ever marked done)")
        stop_event.set()
    else:
        log("SIGINT received again; already shutting down, please wait")


@dataclasses.dataclass
class RemoteFile:
    filename: str
    expected_size: int


@dataclasses.dataclass
class FileResult:
    filename: str
    status: str  # completed | skipped | failed | interrupted
    transferred_bytes: int = 0
    expected_size: int = 0
    error: str | None = None


def list_remote_files(token: str | None) -> list[RemoteFile]:
    api = HfApi()
    info = api.model_info(REPO_ID, revision=REVISION, files_metadata=True, token=token)
    files = [
        RemoteFile(sib.rfilename, sib.size)
        for sib in info.siblings
        if sib.size is not None
    ]
    return sorted(files, key=lambda f: f.filename)


def shard_number(filename: str) -> int | None:
    if not (filename.startswith("model-") and filename.endswith(".safetensors")):
        return None
    head = filename[len("model-") : -len(".safetensors")].split("-of-")[0]
    try:
        return int(head)
    except ValueError:
        return None


class SourceBoundAdapter(requests.adapters.HTTPAdapter):
    """Pin every connection to a local source IP, selecting the network interface."""

    def __init__(self, source_ip: str, **kwargs: object) -> None:
        self._source_address = (source_ip, 0)
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
        kwargs["source_address"] = self._source_address
        super().init_poolmanager(connections, maxsize, block=block, **kwargs)


def num_chunks_for(expected_size: int, chunk_size: int) -> int:
    if expected_size == 0:
        return 0
    return (expected_size + chunk_size - 1) // chunk_size


def chunk_range(index: int, expected_size: int, chunk_size: int) -> tuple[int, int]:
    """Return [start, end) byte range for chunk `index`."""
    start = index * chunk_size
    end = min(start + chunk_size, expected_size)
    return start, end


class Sidecar:
    """Tracks which fixed-size chunks of one file have been fully written.

    Persisted as JSON next to the target file. Every mutation is written to
    a temp file and atomically renamed onto the sidecar path, so a crash
    mid-write never leaves a half-written, unparsable sidecar.
    """

    def __init__(self, path: Path, filename: str, expected_size: int, chunk_size: int, done: set[int]):
        self.path = path
        self.filename = filename
        self.expected_size = expected_size
        self.chunk_size = chunk_size
        self.done = done
        self.lock = threading.Lock()

    @classmethod
    def load(cls, path: Path) -> "Sidecar | None":
        try:
            raw = path.read_text()
        except FileNotFoundError:
            return None
        try:
            data = json.loads(raw)
            return cls(
                path,
                data["filename"],
                int(data["expected_size"]),
                int(data["chunk_size"]),
                set(int(i) for i in data["done_chunks"]),
            )
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            return None

    def _write_locked(self) -> None:
        payload = {
            "filename": self.filename,
            "expected_size": self.expected_size,
            "chunk_size": self.chunk_size,
            "num_chunks": num_chunks_for(self.expected_size, self.chunk_size),
            "done_chunks": sorted(self.done),
        }
        fd, tmp_name = tempfile.mkstemp(
            prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def save(self) -> None:
        with self.lock:
            self._write_locked()

    def mark_done(self, index: int) -> None:
        with self.lock:
            if index in self.done:
                return
            self.done.add(index)
            self._write_locked()

    def missing_chunks(self) -> list[int]:
        total = num_chunks_for(self.expected_size, self.chunk_size)
        with self.lock:
            done = self.done
            return [i for i in range(total) if i not in done]

    def is_complete(self) -> bool:
        total = num_chunks_for(self.expected_size, self.chunk_size)
        with self.lock:
            return len(self.done) >= total


def sidecar_path(cache: Path, filename: str) -> Path:
    return cache / (filename + SIDECAR_SUFFIX)


@dataclasses.dataclass
class PlannedFile:
    remote: RemoteFile
    target: Path
    sidecar_path: Path
    already_complete: bool
    prior_bytes: int  # bytes already present that will be adopted as a done prefix (informational)


def determine_plan(cache: Path, remote: RemoteFile, chunk_size: int) -> PlannedFile:
    """Read-only: figure out the state of one file without writing anything."""
    real = cache / remote.filename
    part = cache / (remote.filename + ".part")
    sc_path = sidecar_path(cache, remote.filename)

    if sc_path.exists():
        # our own (possibly in-progress) file; sidecar is the source of truth
        return PlannedFile(remote, real, sc_path, already_complete=False, prior_bytes=0)

    if real.exists():
        size = real.stat().st_size
        if size == remote.expected_size:
            return PlannedFile(remote, real, sc_path, already_complete=True, prior_bytes=size)
        # real file exists, wrong size, no sidecar: treat like a foreign
        # partial (defensive; download_shards.py never leaves this state,
        # it only renames to the real name once complete).
        return PlannedFile(remote, real, sc_path, already_complete=False, prior_bytes=size)

    if part.exists():
        return PlannedFile(remote, real, sc_path, already_complete=False, prior_bytes=part.stat().st_size)

    return PlannedFile(remote, real, sc_path, already_complete=False, prior_bytes=0)


def prepare_file(cache: Path, remote: RemoteFile, chunk_size: int) -> Sidecar:
    """Mutating: make sure `real` exists at full size and a valid sidecar
    exists next to it, adopting any prior bytes as a completed prefix.
    Idempotent -- safe to call again after a crash at any point inside it.
    """
    real = cache / remote.filename
    part = cache / (remote.filename + ".part")
    sc_path = sidecar_path(cache, remote.filename)

    existing = Sidecar.load(sc_path)
    if existing is not None:
        if existing.expected_size != remote.expected_size or existing.chunk_size != chunk_size:
            raise RuntimeError(
                f"{remote.filename}: sidecar {sc_path.name} does not match this run "
                f"(sidecar expected_size={existing.expected_size} chunk_size={existing.chunk_size}, "
                f"this run expected_size={remote.expected_size} chunk_size={chunk_size}); "
                "refusing to guess -- rerun with the same --chunk-size, or remove the stale "
                "sidecar by hand if you are sure it is safe to restart this file from scratch"
            )
        # Re-verify the sidecar matches the file's current on-disk size.
        cur_size = real.stat().st_size if real.exists() else -1
        if cur_size != remote.expected_size:
            log(
                f"WARNING {remote.filename}: sidecar present but on-disk size is "
                f"{cur_size} (expected {remote.expected_size}); re-truncating to full size, "
                "no already-recorded chunk is discarded"
            )
            fd = os.open(real, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                os.truncate(fd, remote.expected_size)
            finally:
                os.close(fd)
        return existing

    if real.exists() and real.stat().st_size == remote.expected_size:
        # Complete, no sidecar: exactly the "already complete, skip untouched" case.
        # (Caller checks this via determine_plan/already_complete before calling
        # prepare_file, so reaching here on a truly-complete file is harmless: we
        # still just hand back a sidecar with everything marked done.)
        total = num_chunks_for(remote.expected_size, chunk_size)
        sc = Sidecar(sc_path, remote.filename, remote.expected_size, chunk_size, set(range(total)))
        return sc

    # Figure out what prior bytes exist to adopt as a completed prefix.
    if real.exists():
        prior_path = real
        prior_size = real.stat().st_size
    elif part.exists():
        prior_path = part
        prior_size = part.stat().st_size
    else:
        prior_path = None
        prior_size = 0

    if prior_size > remote.expected_size:
        log(
            f"WARNING {remote.filename}: on-disk size {prior_size:,} exceeds expected "
            f"{remote.expected_size:,}; discarding and restarting from scratch"
        )
        prior_path.unlink()
        prior_path = None
        prior_size = 0

    complete_prefix_chunks = prior_size // chunk_size  # round DOWN: partial final chunk is not trusted
    done = set(range(complete_prefix_chunks))

    # Sidecar-before-truncate ordering: write (and fsync) the sidecar first so a
    # crash between here and preallocation can never be mistaken for a complete file.
    sc = Sidecar(sc_path, remote.filename, remote.expected_size, chunk_size, done)
    sc.save()

    if prior_path is not None and prior_path != real:
        os.replace(prior_path, real)
    fd = os.open(real, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        os.truncate(fd, remote.expected_size)
    finally:
        os.close(fd)

    if done:
        log(
            f"adopt  {remote.filename}: {prior_size / 2**30:.3f} GiB of existing bytes -> "
            f"{len(done)} chunk(s) ({len(done) * chunk_size / 2**30:.3f} GiB) marked done, "
            f"remainder will be (re)fetched"
        )
    return sc


class Progress:
    def __init__(self, total_bytes: int):
        self.total_bytes = total_bytes
        self.done_bytes = 0
        self.lock = threading.Lock()
        self.start_time = time.monotonic()
        self.last_report_time = self.start_time
        self.last_report_bytes = 0

    def add(self, n: int) -> None:
        with self.lock:
            self.done_bytes += n

    def maybe_report(self, force: bool = False) -> None:
        now = time.monotonic()
        with self.lock:
            since = now - self.last_report_time
            if not force and since < REPORT_INTERVAL_S:
                return
            done = self.done_bytes
            delta = done - self.last_report_bytes
            self.last_report_time = now
            self.last_report_bytes = done
        rate = delta / max(since, 1e-6)
        pct = 100.0 * done / self.total_bytes if self.total_bytes else 100.0
        remaining = max(0, self.total_bytes - done)
        eta = fmt_duration(remaining / rate) if rate > 1e-6 else "unknown"
        log(
            f"progress {done / 2**30:.2f}/{self.total_bytes / 2**30:.2f} GiB "
            f"({pct:5.1f}%) rate={rate / 2**20:6.1f} MiB/s "
            f"elapsed={fmt_duration(now - self.start_time)} eta={eta}"
        )


def monitor_loop(progress: Progress, min_free_bytes: int, cache: Path) -> None:
    while not stop_event.wait(MONITOR_TICK_S):
        free = shutil.disk_usage(cache).free
        if free < min_free_bytes:
            log(
                f"WARNING free space {free / 2**30:.1f} GiB is below "
                f"--min-free-gib threshold; stopping cleanly"
            )
            stop_event.set()
            break
        progress.maybe_report()


def fetch_chunk(
    session: requests.Session, url: str, fd: int, index: int, remote: RemoteFile,
    chunk_size: int, headers_base: dict, max_retries: int, progress: Progress,
) -> int:
    """Fetch one byte range and pwrite it to its exact offset. Returns bytes
    transferred on success. Raises on unrecoverable failure."""
    start, end = chunk_range(index, remote.expected_size, chunk_size)
    want = end - start
    attempt = 0
    last_error: Exception | None = None
    while attempt < max_retries and not stop_event.is_set():
        attempt += 1
        headers = dict(headers_base)
        headers["Range"] = f"bytes={start}-{end - 1}"
        offset = start
        transferred = 0
        try:
            with session.get(url, headers=headers, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)) as resp:
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                for piece in resp.iter_content(chunk_size=READ_BYTES):
                    if not piece:
                        continue
                    os.pwrite(fd, piece, offset)
                    offset += len(piece)
                    transferred += len(piece)
                    progress.add(len(piece))
                    if stop_event.is_set():
                        break
            if stop_event.is_set() and transferred < want:
                return 0  # interrupted mid-chunk; caller will not mark it done
            if transferred != want:
                raise OSError(
                    f"short chunk read: got {transferred} bytes, expected {want} "
                    f"(range {start}-{end - 1})"
                )
            os.fsync(fd)
            return transferred
        except (requests.exceptions.RequestException, OSError) as exc:
            last_error = exc
            if stop_event.is_set():
                return 0
            backoff = min(2 ** attempt, 60)
            log(
                f"WARNING {remote.filename} chunk {index}: attempt {attempt}/{max_retries} "
                f"failed ({exc}); retrying in {backoff}s"
            )
            time.sleep(backoff)
    if stop_event.is_set():
        return 0
    raise RuntimeError(f"chunk {index} of {remote.filename} failed after {max_retries} attempts: {last_error}")


def download_file(
    get_session, remote: RemoteFile, cache: Path, headers_base: dict,
    max_retries: int, progress: Progress, chunk_size: int, chunk_workers: int,
) -> FileResult:
    planned = determine_plan(cache, remote, chunk_size)
    if planned.already_complete:
        return FileResult(remote.filename, "skipped", 0, remote.expected_size)

    if stop_event.is_set():
        return FileResult(remote.filename, "interrupted", 0, remote.expected_size)

    sc = prepare_file(cache, remote, chunk_size)
    if sc.is_complete():
        # e.g. adopted a prior file that was already exactly complete
        if sc.path.exists():
            sc.path.unlink(missing_ok=True)
        return FileResult(remote.filename, "completed", 0, remote.expected_size)

    real = cache / remote.filename
    missing = sc.missing_chunks()
    done_bytes_already = sum(
        chunk_range(i, remote.expected_size, chunk_size)[1] - chunk_range(i, remote.expected_size, chunk_size)[0]
        for i in range(num_chunks_for(remote.expected_size, chunk_size))
        if i not in missing
    )
    log(
        f"start {remote.filename} resuming at "
        f"{done_bytes_already / 2**30:.3f}/{remote.expected_size / 2**30:.3f} GiB "
        f"({len(missing)} of {num_chunks_for(remote.expected_size, chunk_size)} chunks remaining)"
    )

    url = hf_hub_url(REPO_ID, remote.filename, revision=REVISION)
    transferred = 0
    error: str | None = None
    fd = os.open(real, os.O_RDWR)
    try:
        with ThreadPoolExecutor(max_workers=max(1, chunk_workers)) as executor:
            futures = {}
            for idx in missing:
                if stop_event.is_set():
                    break
                session = get_session()
                futures[executor.submit(
                    fetch_chunk, session, url, fd, idx, remote, chunk_size, headers_base, max_retries, progress,
                )] = idx
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    n = future.result()
                except Exception as exc:  # noqa: BLE001
                    error = str(exc)
                    log(f"FAILED {remote.filename} chunk {idx}: {exc}")
                    continue
                if n > 0:
                    transferred += n
                    sc.mark_done(idx)
    finally:
        os.close(fd)

    if stop_event.is_set() and not sc.is_complete():
        remaining = len(sc.missing_chunks())
        log(f"interrupted {remote.filename}: {remaining} chunk(s) still missing, sidecar preserved for resume")
        return FileResult(remote.filename, "interrupted", transferred, remote.expected_size, error)

    if not sc.is_complete():
        msg = error or "one or more chunks failed"
        return FileResult(remote.filename, "failed", transferred, remote.expected_size, msg)

    final_size = real.stat().st_size
    if final_size != remote.expected_size:
        return FileResult(
            remote.filename, "failed", transferred, remote.expected_size,
            f"all chunks marked done but final size {final_size:,} != expected {remote.expected_size:,}",
        )

    sc.path.unlink(missing_ok=True)
    log(f"done  {remote.filename} {remote.expected_size / 2**30:.3f} GiB")
    return FileResult(remote.filename, "completed", transferred, remote.expected_size)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumably download the Kimi-K3 Hugging Face repo using many parallel range requests per file."
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--file-workers", type=int, default=2, help="files processed concurrently")
    parser.add_argument("--chunk-workers", type=int, default=16, help="concurrent range requests per file")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_BYTES, help="range request size in bytes")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", type=str, default=None, help="comma-separated shard numbers, e.g. 16,23,45")
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument("--min-free-gib", type=float, default=50.0)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument(
        "--source-ip",
        type=str,
        default=None,
        help="bind connections to this local IP, choosing the network interface",
    )
    return parser


def plan(args: argparse.Namespace) -> tuple[list[RemoteFile], list[RemoteFile]]:
    log(f"fetching file list and sizes for {REPO_ID} from the Hugging Face API...")
    remote_files = list_remote_files(args.token)
    if args.only:
        wanted = {int(x) for x in args.only.split(",") if x.strip()}
        remote_files = [f for f in remote_files if shard_number(f.filename) in wanted]

    needs_work = []
    already_complete = 0
    total_remaining = 0
    for remote in remote_files:
        planned = determine_plan(args.cache, remote, args.chunk_size)
        if planned.already_complete:
            already_complete += 1
            continue
        needs_work.append(remote)
        total_remaining += remote.expected_size - planned.prior_bytes

    if args.limit_files is not None:
        needs_work = needs_work[: args.limit_files]

    log(
        f"{len(remote_files)} repo files considered, {already_complete} already complete, "
        f"{len(needs_work)} need work"
    )
    return remote_files, needs_work


def main() -> None:
    args = build_arg_parser().parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    if args.chunk_size <= 0:
        log("ERROR --chunk-size must be positive")
        sys.exit(1)

    _, needs_work = plan(args)

    if args.dry_run:
        grand_total = 0
        for remote in needs_work:
            planned = determine_plan(args.cache, remote, args.chunk_size)
            remaining = remote.expected_size - planned.prior_bytes
            grand_total += remaining
            print(
                f"{remote.filename} adopt_prefix={planned.prior_bytes / 2**30:.3f} GiB "
                f"expected={remote.expected_size / 2**30:.3f} GiB remaining~={remaining / 2**30:.3f} GiB"
            )
        print(f"total ~{grand_total / 2**30:.3f} GiB across {len(needs_work)} files")
        return

    if not needs_work:
        log("nothing to do")
        return

    min_free_bytes = int(args.min_free_gib * 2**30)
    free_bytes = shutil.disk_usage(args.cache).free
    if free_bytes < min_free_bytes:
        log(
            f"ERROR only {free_bytes / 2**30:.1f} GiB free, below --min-free-gib "
            f"{args.min_free_gib:.1f}; refusing to start"
        )
        sys.exit(1)

    signal.signal(signal.SIGINT, handle_sigint)

    # total_remaining computed for progress reporting only; recomputed here
    # (after the dry-run branch above may have already consumed nothing since
    # dry-run returns early) so a live run always has an accurate denominator.
    total_remaining = 0
    for remote in needs_work:
        planned = determine_plan(args.cache, remote, args.chunk_size)
        total_remaining += remote.expected_size - planned.prior_bytes

    progress = Progress(total_remaining)
    headers_base = {"Authorization": f"Bearer {args.token}"} if args.token else {}
    monitor = threading.Thread(target=monitor_loop, args=(progress, min_free_bytes, args.cache), daemon=True)
    monitor.start()

    session_local = threading.local()

    def get_session() -> requests.Session:
        session = getattr(session_local, "session", None)
        if session is None:
            session = requests.Session()
            if args.source_ip:
                session.mount("https://", SourceBoundAdapter(args.source_ip))
                session.mount("http://", SourceBoundAdapter(args.source_ip))
            session_local.session = session
        return session

    def worker(remote: RemoteFile) -> FileResult:
        return download_file(
            get_session, remote, args.cache, headers_base, args.max_retries,
            progress, args.chunk_size, args.chunk_workers,
        )

    start_time = time.monotonic()
    results: list[FileResult] = []
    with ThreadPoolExecutor(max_workers=max(1, args.file_workers)) as executor:
        futures = {executor.submit(worker, remote): remote for remote in needs_work}
        for future in as_completed(futures):
            results.append(future.result())

    stop_event.set()
    progress.maybe_report(force=True)
    elapsed = time.monotonic() - start_time

    completed = [r for r in results if r.status == "completed"]
    skipped_now = [r for r in results if r.status == "skipped"]
    failed = [r for r in results if r.status == "failed"]
    interrupted = [r for r in results if r.status == "interrupted"]
    transferred = sum(r.transferred_bytes for r in results)

    log("==== summary ====")
    log(
        f"completed={len(completed)} skipped={len(skipped_now)} "
        f"failed={len(failed)} interrupted={len(interrupted)}"
    )
    log(f"transferred {transferred / 2**30:.3f} GiB in {fmt_duration(elapsed)}")
    if elapsed > 0 and transferred > 0:
        log(f"average throughput {transferred / 2**20 / elapsed:.1f} MiB/s")
    for r in failed:
        log(f"  FAILED {r.filename}: {r.error}")
    for r in interrupted:
        log(f"  INTERRUPTED {r.filename}")

    if failed:
        sys.exit(1)
    if interrupted:
        sys.exit(130)


if __name__ == "__main__":
    main()
