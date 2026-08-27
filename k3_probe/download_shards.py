#!/usr/bin/env python3
"""Resumably download the moonshotai/Kimi-K3 repo into a local cache dir.

Placement scheme (must survive restarts without corrupting a good prefix):
a file that already exists under its real filename (complete or partial) is
resumed in place there, so files that were already partially downloaded
under their real name before this script ever ran keep working; a file with
no real-named copy is downloaded into `<name>.part` and only renamed to the
real name once its size matches the Hugging Face API's reported size, so a
crash never leaves a same-named file that merely looks trustworthy.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import shutil
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_url

REPO_ID = "moonshotai/Kimi-K3"
REVISION = "main"
DEFAULT_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
CHUNK_BYTES = 1024 * 1024
FLUSH_BYTES = 32 * 1024 * 1024
REPORT_INTERVAL_S = 30.0
MONITOR_TICK_S = 5.0
CONNECT_TIMEOUT = 15
READ_TIMEOUT = 60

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
        log("SIGINT received; finishing the current chunk on each file and stopping cleanly")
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
    local_size: int = 0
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


def current_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


class SourceBoundAdapter(requests.adapters.HTTPAdapter):
    """Pin every connection to a local source IP, selecting the network interface."""

    def __init__(self, source_ip: str, **kwargs: object) -> None:
        self._source_address = (source_ip, 0)
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
        kwargs["source_address"] = self._source_address
        super().init_poolmanager(connections, maxsize, block=block, **kwargs)


def resolve_target(cache: Path, filename: str, expected: int) -> Path:
    real = cache / filename
    part = cache / (filename + ".part")
    real.parent.mkdir(parents=True, exist_ok=True)
    if real.exists():
        size = real.stat().st_size
        if size > expected:
            log(
                f"WARNING {filename}: on-disk size {size:,} exceeds expected "
                f"{expected:,} bytes under its real name; deleting and restarting"
            )
            real.unlink()
        else:
            return real
    if part.exists() and part.stat().st_size > expected:
        log(
            f"WARNING {filename}: on-disk size {part.stat().st_size:,} exceeds "
            f"expected {expected:,} bytes in {part.name}; deleting and restarting"
        )
        part.unlink()
    return part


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


def stream_once(
    session: requests.Session, url: str, target: Path, local_size: int,
    headers_base: dict, progress: Progress,
) -> int:
    headers = dict(headers_base)
    headers["Range"] = f"bytes={local_size}-"
    transferred = 0
    with session.get(url, headers=headers, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)) as resp:
        if resp.status_code == 200 and local_size > 0:
            resp.close()
            target.unlink(missing_ok=True)
            raise OSError("server ignored Range header and returned 200 for a resume request")
        if resp.status_code == 416:
            return 0
        if resp.status_code not in (200, 206):
            resp.raise_for_status()
        unflushed = 0
        with target.open("ab") as fh:
            for chunk in resp.iter_content(chunk_size=CHUNK_BYTES):
                if not chunk:
                    continue
                fh.write(chunk)
                transferred += len(chunk)
                unflushed += len(chunk)
                progress.add(len(chunk))
                if unflushed >= FLUSH_BYTES:
                    fh.flush()
                    os.fsync(fh.fileno())
                    unflushed = 0
                if stop_event.is_set():
                    break
            fh.flush()
            os.fsync(fh.fileno())
    return transferred


def download_file(
    session: requests.Session, remote: RemoteFile, cache: Path,
    headers_base: dict, max_retries: int, progress: Progress,
) -> FileResult:
    target = resolve_target(cache, remote.filename, remote.expected_size)
    if current_size(target) == remote.expected_size:
        if target.suffix == ".part":
            os.replace(target, cache / remote.filename)
        return FileResult(remote.filename, "skipped", 0, remote.expected_size, remote.expected_size)

    if stop_event.is_set():
        return FileResult(remote.filename, "interrupted", 0, remote.expected_size, current_size(target))

    start_size = current_size(target)
    log(f"start {remote.filename} resuming at {start_size / 2**30:.3f}/{remote.expected_size / 2**30:.3f} GiB")
    url = hf_hub_url(REPO_ID, remote.filename, revision=REVISION)
    transferred = 0
    attempt = 0
    error: str | None = None
    while current_size(target) < remote.expected_size and not stop_event.is_set():
        attempt += 1
        if attempt > max_retries:
            error = error or "exceeded max retries"
            log(f"FAILED {remote.filename}: {error}")
            break
        try:
            transferred += stream_once(session, url, target, current_size(target), headers_base, progress)
        except (requests.exceptions.RequestException, OSError) as exc:
            error = str(exc)
            if stop_event.is_set():
                break
            backoff = min(2 ** attempt, 60)
            log(f"WARNING {remote.filename}: attempt {attempt}/{max_retries} failed ({exc}); retrying in {backoff}s")
            time.sleep(backoff)
            continue
        if current_size(target) < remote.expected_size and not stop_event.is_set():
            backoff = min(2 ** attempt, 60)
            log(
                f"WARNING {remote.filename}: response ended early at "
                f"{current_size(target) / 2**30:.3f} GiB, retrying in {backoff}s"
            )
            time.sleep(backoff)

    final_size = current_size(target)
    if stop_event.is_set() and final_size < remote.expected_size:
        log(f"interrupted {remote.filename} at {final_size / 2**30:.3f}/{remote.expected_size / 2**30:.3f} GiB")
        return FileResult(remote.filename, "interrupted", transferred, remote.expected_size, final_size, error)
    if final_size != remote.expected_size:
        msg = error or f"size mismatch: got {final_size:,}, expected {remote.expected_size:,}"
        return FileResult(remote.filename, "failed", transferred, remote.expected_size, final_size, msg)

    if target.suffix == ".part":
        os.replace(target, cache / remote.filename)
    log(f"done  {remote.filename} {remote.expected_size / 2**30:.3f} GiB")
    return FileResult(remote.filename, "completed", transferred, remote.expected_size, remote.expected_size)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resumably download the Kimi-K3 Hugging Face repo.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=4)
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


def plan(args: argparse.Namespace) -> tuple[list[RemoteFile], list[tuple[RemoteFile, int]]]:
    log(f"fetching file list and sizes for {REPO_ID} from the Hugging Face API...")
    remote_files = list_remote_files(args.token)
    if args.only:
        wanted = {int(x) for x in args.only.split(",") if x.strip()}
        remote_files = [f for f in remote_files if shard_number(f.filename) in wanted]

    needs_work = []
    already_complete = 0
    for remote in remote_files:
        target = resolve_target(args.cache, remote.filename, remote.expected_size)
        local_size = current_size(target)
        if local_size == remote.expected_size:
            already_complete += 1
            if target.suffix == ".part":
                os.replace(target, args.cache / remote.filename)
            continue
        needs_work.append((remote, local_size))

    if args.limit_files is not None:
        needs_work = needs_work[: args.limit_files]

    total_remaining = sum(r.expected_size - local for r, local in needs_work)
    log(
        f"{len(remote_files)} repo files considered, {already_complete} already complete, "
        f"{len(needs_work)} need work, {total_remaining / 2**30:.3f} GiB remaining"
    )
    return remote_files, needs_work


def main() -> None:
    args = build_arg_parser().parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    _, needs_work = plan(args)
    total_remaining = sum(r.expected_size - local for r, local in needs_work)

    if args.dry_run:
        for remote, local in needs_work:
            print(
                f"{remote.filename} {local / 2**30:.3f}/{remote.expected_size / 2**30:.3f} GiB "
                f"({(remote.expected_size - local) / 2**30:.3f} GiB remaining)"
            )
        print(f"total {total_remaining / 2**30:.3f} GiB across {len(needs_work)} files")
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
        return download_file(get_session(), remote, args.cache, headers_base, args.max_retries, progress)

    start_time = time.monotonic()
    results: list[FileResult] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(worker, remote): remote for remote, _ in needs_work}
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
        log(f"  INTERRUPTED {r.filename} at {r.local_size / 2**30:.3f}/{r.expected_size / 2**30:.3f} GiB")

    if failed:
        sys.exit(1)
    if interrupted:
        sys.exit(130)


if __name__ == "__main__":
    main()
