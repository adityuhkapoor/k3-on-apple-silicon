import json
import struct
import sys

import verify_shards


def _write_shard(path, declared_bytes: int, actual_bytes: int) -> None:
    header = json.dumps(
        {
            "x": {
                "dtype": "U8",
                "shape": [declared_bytes],
                "data_offsets": [0, declared_bytes],
            }
        },
        separators=(",", ":"),
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"x" * actual_bytes)


def test_missing_reference_headers_falls_back_to_local_validation(
    tmp_path, monkeypatch, capsys
):
    _write_shard(
        tmp_path / "model-00001-of-000096.safetensors",
        declared_bytes=4,
        actual_bytes=4,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_shards.py",
            str(tmp_path),
            "--headers",
            str(tmp_path / "missing-headers"),
        ],
    )
    verify_shards.main()
    output = capsys.readouterr().out
    assert "falling back to local header/length self-validation" in output
    assert "total complete=1 partial=0 invalid=0 missing=0" in output


def test_local_validation_flags_truncated_shard(tmp_path, monkeypatch, capsys):
    _write_shard(
        tmp_path / "model-00001-of-000096.safetensors",
        declared_bytes=4,
        actual_bytes=3,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_shards.py",
            str(tmp_path),
            "--headers",
            str(tmp_path / "missing-headers"),
        ],
    )
    verify_shards.main()
    assert "total complete=0 partial=0 invalid=1 missing=0" in capsys.readouterr().out
