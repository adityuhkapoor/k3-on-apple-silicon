from __future__ import annotations

import os
from pathlib import Path

import pytest

native = pytest.importorskip("external_expert_reader")

EXPERT_BYTES = 17_547_264


def _fixture_file(tmp_path: Path) -> tuple[int, Path]:
    path = tmp_path / "indexed-experts.bin"
    prefix = 12_304
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    os.ftruncate(fd, prefix + 16 * EXPERT_BYTES)
    return fd, path


def test_indexed_bank_deduplicates_without_copy(tmp_path):
    fd, path = _fixture_file(tmp_path)
    try:
        bank = native.IndexedExpertBank()
        offsets = [12_304 + i * EXPERT_BYTES for i in range(16)] * 2
        bank.fill([fd] * len(offsets), offsets)
        assert bank.indices()[:16] == list(range(16))
        assert bank.indices()[16:] == list(range(16))
        stats = bank.stats()
        assert stats["source_records"] == 32
        assert stats["unique_source_records"] == 16
        assert stats["bytes_copied"] == 0
        assert stats["mapped_bytes"] == 16 * EXPERT_BYTES
        assert len(bank.arrays()) == 16 * 6
    finally:
        os.close(fd)
        path.unlink()


def test_indexed_bank_rejects_short_source(tmp_path):
    fd = os.open(tmp_path / "short.bin", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        bank = native.IndexedExpertBank()
        with pytest.raises((ValueError, RuntimeError)):
            bank.fill([fd], [0])
    finally:
        os.close(fd)
