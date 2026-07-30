"""Independent source/runtime/checkpoint identity primitives.

Everything here computes an identity from first principles (file bytes on
disk, `git` state, the running interpreter) rather than trusting any
self-declared value such as ``benchmark_results/CURRENT_STATE.json``. No
function in this module accepts a caller-supplied "expected" digest as a
substitute for recomputation: acceptance/comparison is the trusted verifier's
job, not this module's.

Nothing here reads or scans the full 1.42 TiB checkpoint by itself; callers
choose the file list, chunk size, and (for checkpoints) whether to demand a
full-content ("strong") digest or a cheaper deterministic sample.
"""

from __future__ import annotations

import hashlib
import platform
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Optional, Sequence

DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB
DEFAULT_SAMPLE_SIZE = 1 << 20  # 1 MiB per sampled window
DEFAULT_NUM_SAMPLES = 8

STRONG = "strong"
SAMPLED = "sampled"

Reader = Callable[[Path], "object"]


class IdentityError(Exception):
    """A required identity input was malformed, missing, or unreadable."""


class PathSecurityError(IdentityError):
    """A path input attempted traversal, symlink escape, or duplication."""


# ---------------------------------------------------------------------------
# Streaming file hashing
# ---------------------------------------------------------------------------


def sha256_stream(
    path: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    reader: Optional[Reader] = None,
) -> str:
    """Stream a file through SHA-256 without loading it into memory at once."""
    if chunk_size <= 0:
        raise IdentityError(f"chunk_size must be positive, got {chunk_size}")
    opener = reader or (lambda p: open(p, "rb"))
    digest = hashlib.sha256()
    with opener(path) as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Path safety: no traversal, no symlink escape, no duplicates, no silent gaps
# ---------------------------------------------------------------------------


def _normalize_relative(relative_path: str) -> str:
    if not isinstance(relative_path, str) or not relative_path:
        raise PathSecurityError(f"empty or non-string relative path: {relative_path!r}")
    if relative_path.startswith("/") or relative_path.startswith("~"):
        raise PathSecurityError(
            f"absolute or home-relative path not allowed: {relative_path!r}"
        )
    pure = PurePosixPath(relative_path)
    if not pure.parts or ".." in pure.parts:
        raise PathSecurityError(f"path traversal or empty path: {relative_path!r}")
    return str(pure)


def _resolve_within_root(root: Path, relative_path: str) -> Path:
    normalized = _normalize_relative(relative_path)
    root_resolved = root.resolve(strict=True)
    candidate = root_resolved.joinpath(*PurePosixPath(normalized).parts)

    cursor = candidate
    while cursor != root_resolved:
        if cursor.is_symlink():
            raise PathSecurityError(f"symlink present in path: {relative_path!r}")
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent

    if not candidate.is_file():
        raise IdentityError(f"missing file: {relative_path!r}")

    resolved = candidate.resolve(strict=True)
    if resolved != candidate:
        raise PathSecurityError(
            f"path resolves outside its declared location: {relative_path!r}"
        )
    if root_resolved != resolved and root_resolved not in resolved.parents:
        raise PathSecurityError(f"path escapes root via traversal: {relative_path!r}")
    return candidate


# ---------------------------------------------------------------------------
# Generic content-addressed manifests (source tree, native binaries, modules)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileEntry:
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    entries: tuple  # tuple[FileEntry, ...]
    root_sha256: str


def _manifest_root_hash(entries: Sequence[FileEntry]) -> str:
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(f"{entry.sha256}  {entry.relative_path}\n".encode("utf-8"))
    return digest.hexdigest()


def build_source_manifest(
    root: Path,
    relative_paths: Sequence[str],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    reader: Optional[Reader] = None,
) -> Manifest:
    """Hash an explicit, caller-supplied list of files rooted at ``root``.

    Ordering of ``relative_paths`` never affects the result: entries are
    sorted before the root digest is computed. Duplicates, symlinks, path
    traversal, and missing files are rejected rather than silently skipped.
    """
    root = Path(root)
    seen = set()
    entries = []
    for relative_path in relative_paths:
        normalized = _normalize_relative(relative_path)
        if normalized in seen:
            raise PathSecurityError(f"duplicate path in manifest input: {relative_path!r}")
        seen.add(normalized)
        resolved = _resolve_within_root(root, relative_path)
        digest = sha256_stream(resolved, chunk_size=chunk_size, reader=reader)
        entries.append(FileEntry(normalized, resolved.stat().st_size, digest))
    entries = tuple(sorted(entries, key=lambda e: e.relative_path))
    return Manifest(entries=entries, root_sha256=_manifest_root_hash(entries))


def _hash_absolute_paths(
    paths: Iterable[str],
    *,
    kind: str,
    chunk_size: int,
    reader: Optional[Reader],
) -> Manifest:
    seen = set()
    entries = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            raise PathSecurityError(f"{kind} path must be absolute: {raw_path!r}")
        key = str(path)
        if key in seen:
            raise PathSecurityError(f"duplicate {kind} path: {raw_path!r}")
        seen.add(key)
        if path.is_symlink():
            raise PathSecurityError(f"{kind} path is a symlink: {raw_path!r}")
        if not path.is_file():
            raise IdentityError(f"missing {kind} file: {raw_path!r}")
        resolved = path.resolve(strict=True)
        if resolved != path:
            raise PathSecurityError(
                f"{kind} path resolves elsewhere (symlinked ancestor?): {raw_path!r}"
            )
        digest = sha256_stream(path, chunk_size=chunk_size, reader=reader)
        entries.append(FileEntry(key, path.stat().st_size, digest))
    entries = tuple(sorted(entries, key=lambda e: e.relative_path))
    return Manifest(entries=entries, root_sha256=_manifest_root_hash(entries))


def hash_loaded_modules(
    module_paths: Iterable[str],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    reader: Optional[Reader] = None,
) -> Manifest:
    """Hash the actual file paths a worker reports as loaded, not a hand-kept allowlist.

    ``module_paths`` should come from the worker's own resolved module
    inspection (e.g. ``module.__file__`` for every project module actually
    imported), so a new production module cannot stay unhashed.
    """
    return _hash_absolute_paths(
        module_paths, kind="module", chunk_size=chunk_size, reader=reader
    )


def hash_native_binaries(
    binary_paths: Iterable[str],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    reader: Optional[Reader] = None,
) -> Manifest:
    """Hash native extension binaries and dependent project-built dylibs."""
    return _hash_absolute_paths(
        binary_paths, kind="native binary", chunk_size=chunk_size, reader=reader
    )


# ---------------------------------------------------------------------------
# Git identity: HEAD + dirty diff + untracked files, independently computed
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GitIdentity:
    head_commit: str
    dirty: bool
    diff_sha256: str
    untracked_files: tuple  # tuple[str, ...]
    untracked_sha256: str
    combined_sha256: str


def _run_git(runner, repo_root: Path, args: Sequence[str]) -> bytes:
    result = runner(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=False,
        check=False,
    )
    if result.returncode != 0:
        stderr = (
            result.stderr.decode("utf-8", "replace") if result.stderr else "<no stderr>"
        )
        raise IdentityError(f"git {' '.join(args)} failed: {stderr.strip()}")
    return result.stdout


def hash_git_identity(
    repo_root: Path,
    *,
    run: Optional[Callable[..., "subprocess.CompletedProcess"]] = None,
) -> GitIdentity:
    """Independently hash the Git HEAD, dirty diff, and untracked files.

    This never reads any pre-declared fingerprint (e.g. CURRENT_STATE.json);
    it shells out to `git` itself and hashes what git and the filesystem
    actually report.
    """
    runner = run or subprocess.run
    repo_root = Path(repo_root).resolve(strict=True)

    head_commit = _run_git(runner, repo_root, ["rev-parse", "HEAD"]).decode("ascii").strip()
    if len(head_commit) != 40 or any(c not in "0123456789abcdef" for c in head_commit):
        raise IdentityError(f"unexpected git HEAD format: {head_commit!r}")

    diff_bytes = _run_git(runner, repo_root, ["diff", "HEAD", "--binary"])
    diff_sha256 = hashlib.sha256(diff_bytes).hexdigest()

    untracked_raw = _run_git(
        runner, repo_root, ["ls-files", "--others", "--exclude-standard", "-z"]
    )
    untracked_files = tuple(
        sorted(
            p
            for p in untracked_raw.decode("utf-8", "surrogateescape").split("\x00")
            if p
        )
    )

    seen = set()
    untracked_digest = hashlib.sha256()
    for relative_path in untracked_files:
        if relative_path in seen:
            raise PathSecurityError(
                f"duplicate untracked path reported by git: {relative_path!r}"
            )
        seen.add(relative_path)
        resolved = _resolve_within_root(repo_root, relative_path)
        file_sha256 = sha256_stream(resolved)
        untracked_digest.update(f"{file_sha256}  {relative_path}\n".encode("utf-8"))
    untracked_sha256 = untracked_digest.hexdigest()

    dirty = bool(diff_bytes) or bool(untracked_files)

    combined = hashlib.sha256()
    combined.update(head_commit.encode("ascii"))
    combined.update(diff_sha256.encode("ascii"))
    combined.update(untracked_sha256.encode("ascii"))

    return GitIdentity(
        head_commit=head_commit,
        dirty=dirty,
        diff_sha256=diff_sha256,
        untracked_files=untracked_files,
        untracked_sha256=untracked_sha256,
        combined_sha256=combined.hexdigest(),
    )


# ---------------------------------------------------------------------------
# Checkpoint identity: strong full-content vs provisional sampled
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointShardEntry:
    relative_path: str
    size_bytes: int
    header_sha256: str
    content_sha256: Optional[str]
    sample_sha256: Optional[str]
    mode: str


@dataclass(frozen=True)
class CheckpointManifest:
    entries: tuple  # tuple[CheckpointShardEntry, ...]
    mode: str
    root_sha256: str


def _read_safetensors_header_bytes(path: Path, *, reader: Optional[Reader] = None) -> bytes:
    opener = reader or (lambda p: open(p, "rb"))
    with opener(path) as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise IdentityError(f"missing safetensors header length: {path}")
        header_size = struct.unpack("<Q", raw_len)[0]
        raw_header = stream.read(header_size)
        if len(raw_header) != header_size:
            raise IdentityError(f"truncated safetensors header: {path}")
    return raw_header


def _sample_offsets(size: int, *, sample_size: int, num_samples: int) -> list:
    if size <= 0:
        return [0]
    if size <= sample_size:
        return [0]
    if num_samples <= 1:
        return [0]
    span = size - sample_size
    step = span / (num_samples - 1)
    offsets = sorted({min(int(round(i * step)), span) for i in range(num_samples)})
    return offsets


def _sample_digest(
    path: Path,
    size: int,
    *,
    sample_size: int,
    num_samples: int,
    reader: Optional[Reader] = None,
) -> str:
    if sample_size <= 0:
        raise IdentityError(f"sample_size must be positive, got {sample_size}")
    if num_samples <= 0:
        raise IdentityError(f"num_samples must be positive, got {num_samples}")
    opener = reader or (lambda p: open(p, "rb"))
    digest = hashlib.sha256()
    with opener(path) as stream:
        for offset in _sample_offsets(size, sample_size=sample_size, num_samples=num_samples):
            length = min(sample_size, size - offset)
            stream.seek(offset)
            chunk = stream.read(length)
            if len(chunk) != length:
                raise IdentityError(
                    f"short read while sampling {path} at offset {offset}: "
                    f"expected {length} bytes, got {len(chunk)}"
                )
            digest.update(offset.to_bytes(8, "little"))
            digest.update(length.to_bytes(8, "little"))
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_root_hash(entries: Sequence[CheckpointShardEntry]) -> str:
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(
            (
                f"{entry.relative_path}\t{entry.size_bytes}\t{entry.header_sha256}\t"
                f"{entry.content_sha256 or ''}\t{entry.sample_sha256 or ''}\t{entry.mode}\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def build_checkpoint_manifest(
    root: Path,
    relative_paths: Sequence[str],
    *,
    mode: str = STRONG,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    reader: Optional[Reader] = None,
) -> CheckpointManifest:
    """Build a content-addressed checkpoint shard manifest.

    ``mode="strong"`` reads every shard byte once (the only mode allowed for
    unattended promotion). ``mode="sampled"`` reads only a deterministic set
    of byte windows plus the safetensors header, which is cheaper but must
    never be treated as sufficient for promotion — see
    :func:`require_strong_checkpoint_manifest`.
    """
    if mode not in (STRONG, SAMPLED):
        raise IdentityError(f"unknown checkpoint manifest mode: {mode!r}")
    root = Path(root)
    seen = set()
    entries = []
    for relative_path in relative_paths:
        normalized = _normalize_relative(relative_path)
        if normalized in seen:
            raise PathSecurityError(f"duplicate shard path: {relative_path!r}")
        seen.add(normalized)
        resolved = _resolve_within_root(root, relative_path)
        size = resolved.stat().st_size
        header_bytes = _read_safetensors_header_bytes(resolved, reader=reader)
        header_sha256 = hashlib.sha256(header_bytes).hexdigest()
        if mode == STRONG:
            content_sha256 = sha256_stream(resolved, chunk_size=chunk_size, reader=reader)
            sample_sha256 = None
        else:
            content_sha256 = None
            sample_sha256 = _sample_digest(
                resolved,
                size,
                sample_size=sample_size,
                num_samples=num_samples,
                reader=reader,
            )
        entries.append(
            CheckpointShardEntry(
                relative_path=normalized,
                size_bytes=size,
                header_sha256=header_sha256,
                content_sha256=content_sha256,
                sample_sha256=sample_sha256,
                mode=mode,
            )
        )
    entries = tuple(sorted(entries, key=lambda e: e.relative_path))
    return CheckpointManifest(
        entries=entries, mode=mode, root_sha256=_checkpoint_root_hash(entries)
    )


def require_strong_checkpoint_manifest(manifest: CheckpointManifest) -> CheckpointManifest:
    """Fail closed unless every entry carries a full-content digest.

    Promotion callers must call this (or otherwise check ``mode``) before
    accepting a checkpoint identity: a sampled manifest is provisional and
    must never gate unattended promotion.
    """
    if manifest.mode != STRONG:
        raise IdentityError(
            f"promotion requires a strong checkpoint manifest, got mode={manifest.mode!r}"
        )
    for entry in manifest.entries:
        if entry.mode != STRONG or entry.content_sha256 is None:
            raise IdentityError(
                f"promotion requires full-content digests for every shard; "
                f"{entry.relative_path!r} is not strong"
            )
    return manifest


# ---------------------------------------------------------------------------
# Runtime identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeIdentity:
    python_version: str
    platform_platform: str
    mlx_version: Optional[str]


def hash_runtime_identity(*, mlx_module: object = None) -> RuntimeIdentity:
    """Capture the actual running interpreter/platform/mlx identity.

    ``mlx_module`` is injectable so tests and workers that have not imported
    mlx can supply a stand-in rather than requiring the real package.
    """
    if mlx_module is None:
        try:
            import mlx.core as mlx_module  # type: ignore
        except ImportError:
            mlx_module = None
    mlx_version = getattr(mlx_module, "__version__", None) if mlx_module is not None else None
    return RuntimeIdentity(
        python_version=sys.version,
        platform_platform=platform.platform(),
        mlx_version=mlx_version,
    )
