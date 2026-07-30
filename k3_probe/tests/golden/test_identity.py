import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

# k3_probe/tests/golden and k3_probe/golden are both packages named "golden",
# so a plain `from golden import identity` is ambiguous under pytest's import
# machinery (whichever "golden" package pytest resolves first for this test
# file wins, and it need not be k3_probe/golden). Load the module we own by
# its explicit file path instead of relying on that ambiguous package name.
_IDENTITY_SOURCE = Path(__file__).resolve().parents[2] / "golden" / "identity.py"
_SPEC = importlib.util.spec_from_file_location(
    "k3_probe_golden_identity", _IDENTITY_SOURCE
)
identity = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = identity
_SPEC.loader.exec_module(identity)


# ---------------------------------------------------------------------------
# sha256_stream
# ---------------------------------------------------------------------------


def test_sha256_stream_matches_hashlib_reference(tmp_path):
    data = b"the quick brown fox jumps over the lazy dog" * 1000
    path = tmp_path / "data.bin"
    path.write_bytes(data)

    assert identity.sha256_stream(path) == hashlib.sha256(data).hexdigest()


def test_sha256_stream_is_chunk_size_independent(tmp_path):
    data = bytes(range(256)) * 777
    path = tmp_path / "data.bin"
    path.write_bytes(data)

    digests = {
        identity.sha256_stream(path, chunk_size=size)
        for size in (1, 7, 64, 1 << 16, len(data) + 1)
    }
    assert digests == {hashlib.sha256(data).hexdigest()}


def test_sha256_stream_rejects_nonpositive_chunk_size(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"x")
    with pytest.raises(identity.IdentityError):
        identity.sha256_stream(path, chunk_size=0)


def test_sha256_stream_uses_injected_reader(tmp_path):
    import io

    path = tmp_path / "unused.bin"
    calls = []

    def fake_reader(p):
        calls.append(p)
        return io.BytesIO(b"injected-content")

    digest = identity.sha256_stream(path, reader=fake_reader)
    assert digest == hashlib.sha256(b"injected-content").hexdigest()
    assert calls == [path]


# ---------------------------------------------------------------------------
# build_source_manifest: determinism, ordering, and path safety
# ---------------------------------------------------------------------------


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_build_source_manifest_basic_entries(tmp_path):
    root = tmp_path / "root"
    _write(root / "a.py", b"aaa")
    _write(root / "sub" / "b.py", b"bbbb")

    manifest = identity.build_source_manifest(root, ["a.py", "sub/b.py"])

    assert [e.relative_path for e in manifest.entries] == ["a.py", "sub/b.py"]
    assert manifest.entries[0].size_bytes == 3
    assert manifest.entries[0].sha256 == hashlib.sha256(b"aaa").hexdigest()


def test_build_source_manifest_root_hash_ignores_input_order(tmp_path):
    root = tmp_path / "root"
    _write(root / "a.py", b"aaa")
    _write(root / "b.py", b"bbb")

    forward = identity.build_source_manifest(root, ["a.py", "b.py"])
    reversed_ = identity.build_source_manifest(root, ["b.py", "a.py"])

    assert forward.root_sha256 == reversed_.root_sha256


def test_build_source_manifest_detects_added_untracked_file(tmp_path):
    root = tmp_path / "root"
    _write(root / "a.py", b"aaa")
    baseline = identity.build_source_manifest(root, ["a.py"])

    _write(root / "b.py", b"new-file-added-later")
    with_new_file = identity.build_source_manifest(root, ["a.py", "b.py"])

    assert with_new_file.root_sha256 != baseline.root_sha256


def test_build_source_manifest_detects_same_size_byte_mutation(tmp_path):
    root = tmp_path / "root"
    _write(root / "a.py", b"aaaa")
    baseline = identity.build_source_manifest(root, ["a.py"])

    _write(root / "a.py", b"aaab")  # same size, one byte differs
    mutated = identity.build_source_manifest(root, ["a.py"])

    assert mutated.entries[0].size_bytes == baseline.entries[0].size_bytes
    assert mutated.root_sha256 != baseline.root_sha256


def test_build_source_manifest_rejects_duplicate_paths(tmp_path):
    root = tmp_path / "root"
    _write(root / "a.py", b"aaa")
    with pytest.raises(identity.PathSecurityError):
        identity.build_source_manifest(root, ["a.py", "a.py"])


def test_build_source_manifest_rejects_missing_file(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(identity.IdentityError):
        identity.build_source_manifest(root, ["nope.py"])


def test_build_source_manifest_rejects_path_traversal(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    _write(tmp_path / "outside.py", b"secret")
    with pytest.raises(identity.PathSecurityError):
        identity.build_source_manifest(root, ["../outside.py"])


def test_build_source_manifest_rejects_absolute_path_input(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(identity.PathSecurityError):
        identity.build_source_manifest(root, ["/etc/passwd"])


def test_build_source_manifest_rejects_symlinked_file(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.py"
    _write(outside, b"secret-source")
    (root / "escape.py").symlink_to(outside)

    with pytest.raises(identity.PathSecurityError):
        identity.build_source_manifest(root, ["escape.py"])


def test_build_source_manifest_rejects_symlinked_ancestor_directory(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside_dir = tmp_path / "outside_dir"
    _write(outside_dir / "b.py", b"secret")
    (root / "sub").symlink_to(outside_dir)

    with pytest.raises(identity.PathSecurityError):
        identity.build_source_manifest(root, ["sub/b.py"])


def test_build_source_manifest_ignores_stale_self_declared_hash(tmp_path):
    """A candidate cannot substitute a previously-computed hash for the real one."""
    root = tmp_path / "root"
    _write(root / "a.py", b"version-one")
    first = identity.build_source_manifest(root, ["a.py"])
    self_declared_expected_hash = first.root_sha256

    _write(root / "a.py", b"version-two-different-length")
    second = identity.build_source_manifest(root, ["a.py"])

    assert second.root_sha256 != self_declared_expected_hash


# ---------------------------------------------------------------------------
# hash_loaded_modules / hash_native_binaries
# ---------------------------------------------------------------------------


def test_hash_loaded_modules_basic_and_mutation_detection(tmp_path):
    module_path = tmp_path / "fake_module.py"
    _write(module_path, b"print('v1')\n")
    before = identity.hash_loaded_modules([str(module_path)])

    _write(module_path, b"print('v2')\n")
    after = identity.hash_loaded_modules([str(module_path)])

    assert before.root_sha256 != after.root_sha256


def test_hash_native_binaries_detects_changed_binary(tmp_path):
    binary_path = tmp_path / "libthing.dylib"
    _write(binary_path, b"\x00\x01\x02\x03native-bytes")
    before = identity.hash_native_binaries([str(binary_path)])

    _write(binary_path, b"\x00\x01\x02\x03native-BYTES")  # same size, mutated
    after = identity.hash_native_binaries([str(binary_path)])

    assert before.entries[0].size_bytes == after.entries[0].size_bytes
    assert before.root_sha256 != after.root_sha256


def test_hash_loaded_modules_rejects_relative_path(tmp_path):
    with pytest.raises(identity.PathSecurityError):
        identity.hash_loaded_modules(["relative/module.py"])


def test_hash_loaded_modules_rejects_missing_file(tmp_path):
    with pytest.raises(identity.IdentityError):
        identity.hash_loaded_modules([str(tmp_path / "missing.py")])


def test_hash_loaded_modules_rejects_duplicates(tmp_path):
    module_path = tmp_path / "m.py"
    _write(module_path, b"x")
    with pytest.raises(identity.PathSecurityError):
        identity.hash_loaded_modules([str(module_path), str(module_path)])


def test_hash_native_binaries_rejects_symlinked_binary(tmp_path):
    real = tmp_path / "real.dylib"
    _write(real, b"real-bytes")
    link = tmp_path / "link.dylib"
    link.symlink_to(real)

    with pytest.raises(identity.PathSecurityError):
        identity.hash_native_binaries([str(link)])


# ---------------------------------------------------------------------------
# hash_git_identity
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _write(repo / "tracked.py", b"tracked-v1\n")
    _git(repo, "add", "tracked.py")
    _git(repo, "commit", "-q", "-m", "initial")


def test_hash_git_identity_clean_repo(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    result = identity.hash_git_identity(repo)

    assert len(result.head_commit) == 40
    assert result.dirty is False
    assert result.untracked_files == ()


def test_hash_git_identity_detects_added_untracked_file(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    baseline = identity.hash_git_identity(repo)

    _write(repo / "new_untracked.py", b"surprise-new-source-file\n")
    after = identity.hash_git_identity(repo)

    assert after.dirty is True
    assert after.untracked_files == ("new_untracked.py",)
    assert after.combined_sha256 != baseline.combined_sha256


def test_hash_git_identity_detects_dirty_diff_on_tracked_file(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    baseline = identity.hash_git_identity(repo)

    _write(repo / "tracked.py", b"tracked-v2-modified\n")
    after = identity.hash_git_identity(repo)

    assert after.dirty is True
    assert after.diff_sha256 != baseline.diff_sha256
    assert after.head_commit == baseline.head_commit  # HEAD itself unmoved
    assert after.combined_sha256 != baseline.combined_sha256


def test_hash_git_identity_rejects_symlinked_untracked_file(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    outside = tmp_path / "outside_secret.py"
    _write(outside, b"secret")
    (repo / "escape.py").symlink_to(outside)

    with pytest.raises(identity.PathSecurityError):
        identity.hash_git_identity(repo)


def test_hash_git_identity_fails_closed_on_git_command_failure(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    def broken_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args, returncode=1, stdout=b"", stderr=b"fatal: broken"
        )

    with pytest.raises(identity.IdentityError):
        identity.hash_git_identity(repo, run=broken_run)


def test_hash_git_identity_rejects_malformed_head(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)

    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"not-a-sha\n", stderr=b"")
        return real_run(cmd, **kwargs)

    with pytest.raises(identity.IdentityError):
        identity.hash_git_identity(repo, run=fake_run)


# ---------------------------------------------------------------------------
# build_checkpoint_manifest: strong vs sampled, header/content digests
# ---------------------------------------------------------------------------


def _write_fake_shard(path: Path, data: bytes) -> None:
    header = json.dumps(
        {"x": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}},
        separators=(",", ":"),
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def test_build_checkpoint_manifest_strong_mode_fields(tmp_path):
    root = tmp_path / "checkpoint"
    data = b"\x42" * 4096
    _write_fake_shard(root / "model-00001-of-000002.safetensors", data)
    _write_fake_shard(root / "model-00002-of-000002.safetensors", data)

    manifest = identity.build_checkpoint_manifest(
        root,
        [
            "model-00001-of-000002.safetensors",
            "model-00002-of-000002.safetensors",
        ],
        mode=identity.STRONG,
    )

    assert manifest.mode == identity.STRONG
    entry = manifest.entries[0]
    assert entry.relative_path == "model-00001-of-000002.safetensors"
    assert entry.content_sha256 is not None
    assert entry.sample_sha256 is None
    full_bytes = (root / "model-00001-of-000002.safetensors").read_bytes()
    assert entry.content_sha256 == hashlib.sha256(full_bytes).hexdigest()
    assert entry.size_bytes == len(full_bytes)
    # Identical shard content across both files yields identical digests.
    assert manifest.entries[0].content_sha256 == manifest.entries[1].content_sha256


def test_build_checkpoint_manifest_root_hash_ignores_input_order(tmp_path):
    root = tmp_path / "checkpoint"
    _write_fake_shard(root / "a.safetensors", b"AAAA")
    _write_fake_shard(root / "b.safetensors", b"BBBB")

    forward = identity.build_checkpoint_manifest(root, ["a.safetensors", "b.safetensors"])
    reversed_ = identity.build_checkpoint_manifest(root, ["b.safetensors", "a.safetensors"])

    assert forward.root_sha256 == reversed_.root_sha256


def test_build_checkpoint_manifest_strong_mode_detects_same_size_mutation(tmp_path):
    root = tmp_path / "checkpoint"
    data = bytearray(b"\x00" * 4096)
    _write_fake_shard(root / "shard.safetensors", bytes(data))
    baseline = identity.build_checkpoint_manifest(root, ["shard.safetensors"], mode=identity.STRONG)

    data[2048] ^= 0xFF  # flip a byte in the middle, same size
    _write_fake_shard(root / "shard.safetensors", bytes(data))
    mutated = identity.build_checkpoint_manifest(root, ["shard.safetensors"], mode=identity.STRONG)

    assert baseline.entries[0].size_bytes == mutated.entries[0].size_bytes
    assert baseline.entries[0].header_sha256 == mutated.entries[0].header_sha256
    assert baseline.entries[0].content_sha256 != mutated.entries[0].content_sha256
    assert baseline.root_sha256 != mutated.root_sha256


def test_build_checkpoint_manifest_sampled_mode_can_miss_midfile_mutation_but_strong_catches_it(
    tmp_path,
):
    root = tmp_path / "checkpoint"
    data = bytearray(b"\x00" * 20000)
    _write_fake_shard(root / "shard.safetensors", bytes(data))
    baseline_sampled = identity.build_checkpoint_manifest(
        root, ["shard.safetensors"], mode=identity.SAMPLED, sample_size=16, num_samples=2
    )
    baseline_strong = identity.build_checkpoint_manifest(
        root, ["shard.safetensors"], mode=identity.STRONG
    )

    # Mutate a byte far from both the first-16 and last-16 byte sample windows.
    data[10000] ^= 0xFF
    _write_fake_shard(root / "shard.safetensors", bytes(data))
    mutated_sampled = identity.build_checkpoint_manifest(
        root, ["shard.safetensors"], mode=identity.SAMPLED, sample_size=16, num_samples=2
    )
    mutated_strong = identity.build_checkpoint_manifest(
        root, ["shard.safetensors"], mode=identity.STRONG
    )

    assert mutated_sampled.entries[0].sample_sha256 == baseline_sampled.entries[0].sample_sha256
    assert mutated_strong.entries[0].content_sha256 != baseline_strong.entries[0].content_sha256


def test_require_strong_checkpoint_manifest_rejects_sampled(tmp_path):
    root = tmp_path / "checkpoint"
    _write_fake_shard(root / "shard.safetensors", b"\x00" * 64)
    sampled = identity.build_checkpoint_manifest(root, ["shard.safetensors"], mode=identity.SAMPLED)

    with pytest.raises(identity.IdentityError):
        identity.require_strong_checkpoint_manifest(sampled)


def test_require_strong_checkpoint_manifest_accepts_strong(tmp_path):
    root = tmp_path / "checkpoint"
    _write_fake_shard(root / "shard.safetensors", b"\x00" * 64)
    strong = identity.build_checkpoint_manifest(root, ["shard.safetensors"], mode=identity.STRONG)

    assert identity.require_strong_checkpoint_manifest(strong) is strong


def test_build_checkpoint_manifest_rejects_duplicate_shard_paths(tmp_path):
    root = tmp_path / "checkpoint"
    _write_fake_shard(root / "shard.safetensors", b"\x00" * 16)
    with pytest.raises(identity.PathSecurityError):
        identity.build_checkpoint_manifest(
            root, ["shard.safetensors", "shard.safetensors"]
        )


def test_build_checkpoint_manifest_rejects_missing_shard(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    with pytest.raises(identity.IdentityError):
        identity.build_checkpoint_manifest(root, ["missing.safetensors"])


def test_build_checkpoint_manifest_rejects_symlink_escape(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    outside = tmp_path / "outside.safetensors"
    _write_fake_shard(outside, b"\x00" * 16)
    (root / "shard.safetensors").symlink_to(outside)

    with pytest.raises(identity.PathSecurityError):
        identity.build_checkpoint_manifest(root, ["shard.safetensors"])


def test_build_checkpoint_manifest_rejects_unknown_mode(tmp_path):
    root = tmp_path / "checkpoint"
    _write_fake_shard(root / "shard.safetensors", b"\x00" * 16)
    with pytest.raises(identity.IdentityError):
        identity.build_checkpoint_manifest(root, ["shard.safetensors"], mode="turbo")


def test_build_checkpoint_manifest_uses_injectable_chunk_size_consistently(tmp_path):
    root = tmp_path / "checkpoint"
    data = bytes(range(256)) * 500
    _write_fake_shard(root / "shard.safetensors", data)

    small_chunks = identity.build_checkpoint_manifest(
        root, ["shard.safetensors"], mode=identity.STRONG, chunk_size=17
    )
    large_chunks = identity.build_checkpoint_manifest(
        root, ["shard.safetensors"], mode=identity.STRONG, chunk_size=1 << 20
    )
    assert small_chunks.entries[0].content_sha256 == large_chunks.entries[0].content_sha256


# ---------------------------------------------------------------------------
# runtime identity
# ---------------------------------------------------------------------------


def test_hash_runtime_identity_reports_actual_interpreter():
    result = identity.hash_runtime_identity()
    import sys

    assert result.python_version == sys.version


def test_hash_runtime_identity_accepts_injected_mlx_module():
    class FakeMlx:
        __version__ = "9.9.9-test"

    result = identity.hash_runtime_identity(mlx_module=FakeMlx())
    assert result.mlx_version == "9.9.9-test"


def test_hash_runtime_identity_handles_absent_mlx(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocking_import(name, *args, **kwargs):
        if name == "mlx.core" or name == "mlx":
            raise ImportError("no mlx in this environment")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocking_import)
    result = identity.hash_runtime_identity()
    assert result.mlx_version is None
