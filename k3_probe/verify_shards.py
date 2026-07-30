#!/usr/bin/env python3
"""Report exact completeness and header validity for K3 checkpoint shards."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as stream:
        raw_size = stream.read(8)
        if len(raw_size) != 8:
            raise EOFError("missing 8-byte safetensors header length")
        header_size = struct.unpack("<Q", raw_size)[0]
        raw_header = stream.read(header_size)
        if len(raw_header) != header_size:
            raise EOFError(
                f"incomplete header: expected {header_size:,}, got {len(raw_header):,}"
            )
    return header_size, json.loads(raw_header)


def expected_size(header_path: Path) -> tuple[int, int]:
    header_size, header = read_header(header_path)
    tensors = (value for key, value in header.items() if key != "__metadata__")
    data_bytes = max(value["data_offsets"][1] for value in tensors)
    return 8 + header_size + data_bytes, len(header) - ("__metadata__" in header)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--headers",
        type=Path,
        default=Path("/tmp/k3-headers"),
        help="directory containing official shard header prefixes",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    records = []
    header_paths = sorted(
        args.headers.glob("model-*-of-000096.safetensors.header")
    )
    if not header_paths:
        print(
            f"reference headers unavailable at {args.headers}; "
            "falling back to local header/length self-validation"
        )
        for shard_path in sorted(
            args.checkpoint.glob("model-*-of-000096.safetensors")
        ):
            error = None
            header_valid = False
            tensor_count = 0
            actual = shard_path.stat().st_size
            expected = 0
            try:
                header_size, local_header = read_header(shard_path)
                local_header.pop("__metadata__", None)
                tensor_count = len(local_header)
                data_bytes = max(
                    value["data_offsets"][1] for value in local_header.values()
                )
                expected = 8 + header_size + data_bytes
                header_valid = True
                status = "complete" if actual == expected else "invalid"
                if status == "invalid":
                    error = (
                        f"local header declares {expected:,} bytes, "
                        f"file has {actual:,}"
                    )
            except (EOFError, json.JSONDecodeError, struct.error, ValueError) as exc:
                status = "invalid"
                error = str(exc)
            records.append(
                {
                    "file": shard_path.name,
                    "status": status,
                    "actual_bytes": actual,
                    "expected_bytes": expected,
                    "remaining_bytes": max(0, expected - actual),
                    "percent": (
                        100.0 * min(actual, expected) / expected if expected else 0.0
                    ),
                    "header_valid": header_valid,
                    "tensor_count": tensor_count,
                    "error": error,
                    "validation": "local_header_length_only",
                }
            )

    for header_path in header_paths:
        shard_name = header_path.name.removesuffix(".header")
        shard_path = args.checkpoint / shard_name
        expected, tensor_count = expected_size(header_path)
        actual = shard_path.stat().st_size if shard_path.exists() else 0
        status = "complete" if actual == expected else "partial" if actual else "missing"
        header_valid = False
        error = None
        if actual:
            try:
                _, local_header = read_header(shard_path)
                header_valid = True
                local_tensors = len(local_header) - ("__metadata__" in local_header)
                if local_tensors != tensor_count:
                    status = "invalid"
                    error = (
                        f"tensor count differs: expected {tensor_count}, "
                        f"found {local_tensors}"
                    )
            except (EOFError, json.JSONDecodeError, struct.error) as exc:
                status = "invalid"
                error = str(exc)
        records.append(
            {
                "file": shard_name,
                "status": status,
                "actual_bytes": actual,
                "expected_bytes": expected,
                "remaining_bytes": max(0, expected - actual),
                "percent": 100.0 * min(actual, expected) / expected,
                "header_valid": header_valid,
                "tensor_count": tensor_count,
                "error": error,
            }
        )

    visible = [record for record in records if record["actual_bytes"]]
    for record in visible:
        print(
            f"{record['file']} {record['status']:8s} "
            f"{record['actual_bytes'] / 2**30:7.3f}/"
            f"{record['expected_bytes'] / 2**30:7.3f} GiB "
            f"({record['percent']:6.2f}%) header={record['header_valid']}"
        )
    totals = {
        "complete": sum(record["status"] == "complete" for record in records),
        "partial": sum(record["status"] == "partial" for record in records),
        "invalid": sum(record["status"] == "invalid" for record in records),
        "missing": sum(record["status"] == "missing" for record in records),
        "actual_bytes": sum(record["actual_bytes"] for record in records),
        "expected_bytes": sum(record["expected_bytes"] for record in records),
        "remaining_bytes": sum(record["remaining_bytes"] for record in records),
    }
    print(
        f"total complete={totals['complete']} partial={totals['partial']} "
        f"invalid={totals['invalid']} missing={totals['missing']} "
        f"present={totals['actual_bytes'] / 2**30:.3f} GiB"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"totals": totals, "shards": records}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
