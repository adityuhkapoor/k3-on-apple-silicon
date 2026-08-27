#!/usr/bin/env python3
"""Incrementally verify K3 shards as the live download completes them.

Reuses `verify_shards.read_header` / `verify_shards.expected_size` for header
parsing and expected-size accounting rather than duplicating that logic. Only
shards whose on-disk size already equals the expected size are opened at all,
and only their header plus a few small byte windows are read -- never a whole
multi-gigabyte shard -- so this is safe to run alongside the active
downloader: it never writes into the cache dir, never reads a growing file's
tail, and treats any file that is missing, growing, or briefly unreadable
(e.g. mid-rename) as "in progress" rather than corrupt.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from verify_shards import expected_size, read_header

DEFAULT_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
DEFAULT_HEADERS = Path("/tmp/k3-headers")
DEFAULT_OUT = Path("benchmark_results/integrity_status_2026-07-27.json")
DEFAULT_INTERVAL_S = 120.0
SPOT_CHECK_BYTES = 4096


def current_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def resolve_present_bytes(cache: Path, shard_name: str) -> int:
    """Bytes present under either the real filename or download_shards.py's `.part`.

    A shard only ever becomes "complete" under its real filename (download_shards.py
    renames `.part` to the real name atomically once the size matches), so treating
    a `.part` file's size as in-progress rather than complete is always correct here.
    """
    real = current_size(cache / shard_name)
    if real:
        return real
    return current_size(cache / (shard_name + ".part"))


def spot_check(shard_path: Path, header: dict) -> list[str]:
    """Read small windows at the start and end of a couple of tensors.

    Confirms the file is actually readable at those byte offsets without
    reading the tensors in full; a truncated or sparse-holed file will fail
    a pread for the exact byte count requested.
    """
    tensors = [v for k, v in header.items() if k != "__metadata__"]
    if not tensors:
        return ["no tensors in header"]
    issues: list[str] = []
    first = min(tensors, key=lambda t: t["data_offsets"][0])
    last = max(tensors, key=lambda t: t["data_offsets"][1])
    header_size, _ = read_header(shard_path)
    data_start = 8 + header_size
    try:
        fd = os.open(shard_path, os.O_RDONLY)
    except OSError as exc:
        return [f"could not open for spot check: {exc}"]
    try:
        for label, tensor in (("first", first), ("last", last)):
            start, end = tensor["data_offsets"]
            length = min(SPOT_CHECK_BYTES, end - start)
            if length <= 0:
                continue
            offset = data_start + start if label == "first" else data_start + end - length
            try:
                data = os.pread(fd, length, offset)
            except OSError as exc:
                issues.append(f"{label} tensor spot check failed: {exc}")
                continue
            if len(data) != length:
                issues.append(
                    f"{label} tensor spot check short read: wanted {length}, got {len(data)}"
                )
    finally:
        os.close(fd)
    return issues


def verify_complete_shard(shard_path: Path, reference_expected: int, reference_tensor_count: int) -> dict:
    result: dict = {"header_valid": False, "region_matches_length": False, "tensor_count_ok": False, "issues": []}
    try:
        header_size, header = read_header(shard_path)
    except (EOFError, OSError, ValueError) as exc:
        result["issues"].append(f"header did not parse: {exc}")
        return result
    try:
        header.pop("__metadata__", None)
        if not header:
            result["issues"].append("header has no tensors")
            return result
        result["header_valid"] = True
        data_bytes = max(v["data_offsets"][1] for v in header.values())
        own_expected = 8 + header_size + data_bytes
        actual = current_size(shard_path)
        if own_expected != actual:
            result["issues"].append(
                f"header-declared data region ({own_expected:,} bytes) does not match "
                f"on-disk file length ({actual:,} bytes)"
            )
        else:
            result["region_matches_length"] = True
        tensor_count = len(header)
        result["tensor_count"] = tensor_count
        if tensor_count != reference_tensor_count:
            result["issues"].append(
                f"tensor count {tensor_count} does not match official index/header "
                f"count {reference_tensor_count}"
            )
        else:
            result["tensor_count_ok"] = True
        result["issues"].extend(spot_check(shard_path, header))
    except (KeyError, ValueError) as exc:
        result["issues"].append(f"malformed header contents: {exc}")
    return result


def scan(cache: Path, headers_dir: Path) -> list[dict]:
    records = []
    for header_path in sorted(headers_dir.glob("model-*-of-000096.safetensors.header")):
        shard_name = header_path.name.removesuffix(".header")
        shard_path = cache / shard_name
        try:
            reference_expected, reference_tensor_count = expected_size(header_path)
        except (EOFError, ValueError) as exc:
            records.append({"file": shard_name, "status": "reference_header_error", "error": str(exc)})
            continue

        complete_actual = current_size(shard_path)
        present = complete_actual if complete_actual else resolve_present_bytes(cache, shard_name)
        record = {
            "file": shard_name,
            "expected_bytes": reference_expected,
            "actual_bytes": present,
            "tensor_count_expected": reference_tensor_count,
        }
        if present == 0:
            record["status"] = "missing"
        elif complete_actual != reference_expected:
            record["status"] = "in_progress"
            record["percent"] = 100.0 * present / reference_expected
        else:
            checked = verify_complete_shard(shard_path, reference_expected, reference_tensor_count)
            record.update(checked)
            record["status"] = "ok" if not checked["issues"] else "corrupt"
        records.append(record)
    return records


def summarize(records: list[dict]) -> dict:
    return {
        "ok": sum(r["status"] == "ok" for r in records),
        "corrupt": sum(r["status"] == "corrupt" for r in records),
        "in_progress": sum(r["status"] == "in_progress" for r in records),
        "missing": sum(r["status"] == "missing" for r in records),
        "reference_header_error": sum(r["status"] == "reference_header_error" for r in records),
    }


def write_report(out: Path, records: list[dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "totals": summarize(records),
        "shards": records,
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, out)


def print_full_summary(records: list[dict]) -> None:
    totals = summarize(records)
    for record in records:
        if record["status"] in ("missing",):
            continue
        extra = ""
        if record["status"] == "corrupt":
            extra = " -- " + "; ".join(record["issues"])
        elif record["status"] == "in_progress":
            extra = f" ({record['percent']:.1f}%)"
        print(f"{record['file']} {record['status']:8s}{extra}")
    print(
        f"total ok={totals['ok']} corrupt={totals['corrupt']} "
        f"in_progress={totals['in_progress']} missing={totals['missing']}"
    )


def diff_and_print(previous: dict[str, dict], records: list[dict]) -> None:
    reported = False
    for record in records:
        prev = previous.get(record["file"])
        prev_status = prev["status"] if prev else None
        if prev_status == record["status"]:
            continue
        if record["status"] == "ok":
            print(f"[new] {record['file']} verified OK ({record['actual_bytes'] / 2**30:.3f} GiB)")
            reported = True
        elif record["status"] == "corrupt":
            print(f"[FAIL] {record['file']} corrupt: {'; '.join(record['issues'])}")
            reported = True
        elif prev_status == "corrupt" and record["status"] != "corrupt":
            print(f"[note] {record['file']} no longer flagged corrupt (status={record['status']})")
            reported = True
    if not reported:
        print(f"[{time.strftime('%H:%M:%S')}] no new completions or failures")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--headers", type=Path, default=DEFAULT_HEADERS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S)
    args = parser.parse_args()

    records = scan(args.cache, args.headers)
    write_report(args.out, records)
    print_full_summary(records)
    print(f"wrote {args.out}")

    if not args.watch:
        return

    previous = {r["file"]: r for r in records}
    print(f"watching every {args.interval:.0f}s (Ctrl-C to stop)")
    try:
        while True:
            time.sleep(args.interval)
            records = scan(args.cache, args.headers)
            write_report(args.out, records)
            diff_and_print(previous, records)
            previous = {r["file"]: r for r in records}
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
