"""Unit tests for download_shards.py's pure resume logic.

Guards the resumable-download path for the ~1.2 TiB checkpoint fetch, which
had only been manually verified once. Everything here operates on tmp_path
-- never the real cache directory ($HOME/Library/Caches/kimi-k3-probe, which
has a live download in progress) and never the network.
"""

from pathlib import Path

import pytest

from download_shards import current_size, resolve_target, shard_number


def test_current_size_missing_file_is_zero(tmp_path):
    assert current_size(tmp_path / "missing.safetensors") == 0


def test_current_size_matches_actual_bytes_on_disk(tmp_path):
    path = tmp_path / "present.safetensors"
    path.write_bytes(b"x" * 37)
    assert current_size(path) == 37


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("model-00016-of-000096.safetensors", 16),
        ("model-00001-of-000096.safetensors", 1),
        ("model-00096-of-000096.safetensors", 96),
        ("config.json", None),
        ("tokenizer_config.json", None),
        ("model-notanumber-of-000096.safetensors", None),
    ],
)
def test_shard_number_parses_only_well_formed_shard_filenames(filename, expected):
    assert shard_number(filename) == expected


def test_resolve_target_resumes_existing_real_file_in_place(tmp_path):
    # A file already downloading under its real (non-.part) name before this
    # script ran must keep resuming under that same name.
    real = tmp_path / "shard.bin"
    real.write_bytes(b"a" * 10)
    target = resolve_target(tmp_path, "shard.bin", expected=100)
    assert target == real
    assert target.read_bytes() == b"a" * 10


def test_resolve_target_uses_part_suffix_when_no_real_file_exists(tmp_path):
    target = resolve_target(tmp_path, "shard.bin", expected=100)
    assert target == tmp_path / "shard.bin.part"
    # resolve_target only names the target; it never creates the file.
    assert not target.exists()


def test_resolve_target_local_larger_than_expected_deletes_real_file(tmp_path):
    # A real-named file bigger than the server-reported size cannot be a
    # valid resumable prefix (stale/corrupt); it must be deleted and
    # restarted under .part rather than trusted or resumed.
    real = tmp_path / "shard.bin"
    real.write_bytes(b"a" * 200)
    target = resolve_target(tmp_path, "shard.bin", expected=100)
    assert not real.exists()
    assert target == tmp_path / "shard.bin.part"


def test_resolve_target_local_larger_than_expected_deletes_part_file(tmp_path):
    part = tmp_path / "shard.bin.part"
    part.write_bytes(b"a" * 200)
    target = resolve_target(tmp_path, "shard.bin", expected=100)
    assert target == tmp_path / "shard.bin.part"
    assert not target.exists()


def test_resolve_target_resumes_undersized_part_file_in_place(tmp_path):
    part = tmp_path / "shard.bin.part"
    part.write_bytes(b"a" * 40)
    target = resolve_target(tmp_path, "shard.bin", expected=100)
    assert target == part
    assert target.read_bytes() == b"a" * 40


def test_resolve_target_exact_size_real_file_is_returned_as_is(tmp_path):
    # Already-complete files (real name, exact size) are returned unchanged;
    # download_file()'s caller is responsible for recognizing completion.
    real = tmp_path / "shard.bin"
    real.write_bytes(b"a" * 100)
    target = resolve_target(tmp_path, "shard.bin", expected=100)
    assert target == real
    assert current_size(target) == 100


def test_resolve_target_creates_missing_parent_directories(tmp_path):
    cache = tmp_path / "nested" / "cache"
    target = resolve_target(cache, "shard.bin", expected=100)
    assert cache.is_dir()
    assert target == cache / "shard.bin.part"
