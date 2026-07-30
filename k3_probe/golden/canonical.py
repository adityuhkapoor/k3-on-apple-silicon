"""Canonical byte encoding and SHA-256 hashing for golden-trace arrays and records.

This module is the trusted hashing primitive used by the golden-trace
verifier. It intentionally has no dependency on MLX: the trusted worker that
talks to the model is responsible for calling `mx.eval`, materializing an
explicit contiguous host copy, and handing this module a plain
`numpy.ndarray`. This module never guesses, converts, or repairs its input --
it either hashes exactly what was given, or it rejects the input outright.

Every digest binds field name, layer/token index, dtype, rank, shape, and the
raw contiguous bytes into one length-prefixed preimage so that no combination
of field name / dtype / shape strings can collide by naive concatenation.
Callers that need to independently reconstruct a preimage (e.g. tests) should
use the `*_preimage` functions directly; `*_digest` functions are simply
`sha256(preimage).hexdigest()`.

Do not import MLX at module import time.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Sequence, Tuple, Union

import numpy as np

Index = Union[int, Sequence[int]]

_MAGIC = b"K3GT1"

# Only plain boolean/integer/float numeric arrays are hashable. Object,
# structured/void, complex, and string dtypes are explicitly out of scope for
# this verifier and are rejected rather than silently coerced.
_ALLOWED_DTYPE_KINDS = frozenset("biuf")

_MERKLE_LEAF_PREFIX = b"\x00"
_MERKLE_NODE_PREFIX = b"\x01"

_HEX64_LENGTH = 64


class CanonicalizationError(ValueError):
    """Raised when data cannot be canonically encoded or hashed.

    This is a fail-closed boundary: anything that is ambiguous, malformed, or
    not explicitly supported raises rather than being coerced into a "best
    effort" canonical form.
    """


def sha256_hex(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def _encode_bytes(value: bytes) -> bytes:
    return struct.pack("<Q", len(value)) + value


def _encode_str(value: str) -> bytes:
    return _encode_bytes(value.encode("utf-8"))


def _encode_int(value: int) -> bytes:
    return struct.pack("<q", value)


def _encode_int_tuple(values: Tuple[int, ...]) -> bytes:
    encoded = struct.pack("<Q", len(values))
    for value in values:
        encoded += struct.pack("<q", value)
    return encoded


def _normalize_index(index: Index) -> Tuple[int, ...]:
    if isinstance(index, bool):
        raise CanonicalizationError(f"index must not be a bool: {index!r}")
    if isinstance(index, int):
        candidates: Sequence[int] = (index,)
    elif isinstance(index, (tuple, list)):
        candidates = index
    else:
        raise CanonicalizationError(
            f"index must be an int or an explicit ordered tuple/list of ints, got {index!r}"
        )
    normalized = []
    for value in candidates:
        if isinstance(value, bool) or not isinstance(value, int):
            raise CanonicalizationError(f"index component must be an int, got {value!r}")
        if value < 0:
            raise CanonicalizationError(f"index component must be non-negative, got {value!r}")
        normalized.append(value)
    return tuple(normalized)


def validate_dtype(dtype: np.dtype) -> None:
    """Reject any dtype this verifier cannot canonically hash.

    `dtype.str` (e.g. "<f4", "|i1") is used everywhere in this module instead
    of `dtype.name`/`str(dtype)` because `.str` is the only numpy
    representation that always resolves to a concrete, explicit byte-order
    marker. Native ("=") byte order is never round-tripped as a string, so
    checking `.str` is what actually prevents an ambiguous-byte-order dtype
    from being hashed.
    """
    if not isinstance(dtype, np.dtype):
        raise CanonicalizationError(f"expected numpy.dtype, got {type(dtype)!r}")
    if dtype.kind not in _ALLOWED_DTYPE_KINDS:
        raise CanonicalizationError(
            f"unsupported dtype kind {dtype.kind!r} for {dtype!r}; object, "
            "structured, string, and complex dtypes are rejected"
        )
    if dtype.fields is not None:
        raise CanonicalizationError(f"structured/void dtype is not supported: {dtype!r}")
    resolved = dtype.str
    if dtype.itemsize > 1 and not resolved.startswith("<"):
        raise CanonicalizationError(
            f"non-little-endian or ambiguous byte order for {dtype!r} (resolved "
            f"{resolved!r}); arrays must be explicitly canonicalized to "
            "little-endian before hashing"
        )


def validate_array(array: np.ndarray) -> None:
    """Reject any array this verifier cannot canonically hash.

    Non-contiguous arrays are rejected rather than silently copied: a silent
    `np.ascontiguousarray()` inside the hasher would hide caller bugs such as
    hashing a transposed/broadcast view that does not represent an evaluated,
    materialized tensor.
    """
    if not isinstance(array, np.ndarray):
        raise CanonicalizationError(f"expected numpy.ndarray, got {type(array)!r}")
    validate_dtype(array.dtype)
    if not array.flags["C_CONTIGUOUS"]:
        raise CanonicalizationError(
            "array must be an explicit C-contiguous host copy; caller must "
            "materialize a contiguous copy before canonical hashing"
        )
    for axis, dim in enumerate(array.shape):
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 0:
            raise CanonicalizationError(f"malformed shape dimension at axis {axis}: {dim!r}")


def canonical_array_preimage(field_name: str, index: Index, array: np.ndarray) -> bytes:
    """Build the exact byte preimage hashed for one array observable.

    Binds, in this order: field name, layer/token index, dtype (`.str`),
    rank, shape, and the raw contiguous bytes of `array`. NaN payloads and
    exact floating-point bit patterns are preserved verbatim because the
    trailing segment is `array.tobytes()` with no numeric operation applied.
    """
    if not isinstance(field_name, str) or not field_name:
        raise CanonicalizationError(f"field_name must be a non-empty string, got {field_name!r}")
    normalized_index = _normalize_index(index)
    validate_array(array)
    dtype_str = array.dtype.str
    shape = tuple(int(dim) for dim in array.shape)
    parts = (
        _MAGIC,
        _encode_str(field_name),
        _encode_int_tuple(normalized_index),
        _encode_str(dtype_str),
        _encode_int(len(shape)),
        _encode_int_tuple(shape),
        array.tobytes(),
    )
    return b"".join(parts)


def canonical_array_digest(field_name: str, index: Index, array: np.ndarray) -> str:
    """`sha256_hex(canonical_array_preimage(field_name, index, array))`."""
    return sha256_hex(canonical_array_preimage(field_name, index, array))


def canonical_int_sequence_preimage(field_name: str, values: Sequence[int]) -> bytes:
    """Preimage for an ordered sequence of non-negative integers (e.g. token IDs).

    `values` must already be an explicit list/tuple in the declared order --
    a mapping is rejected outright so dictionary iteration order can never
    silently define this order.
    """
    if not isinstance(field_name, str) or not field_name:
        raise CanonicalizationError(f"field_name must be a non-empty string, got {field_name!r}")
    if not isinstance(values, (list, tuple)):
        raise CanonicalizationError(
            f"values must be an explicit ordered list/tuple, got {type(values)!r}"
        )
    normalized = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise CanonicalizationError(
                f"non-integer or boolean entry in {field_name!r}: {value!r}"
            )
        if value < 0:
            raise CanonicalizationError(f"negative id in {field_name!r}: {value!r}")
        normalized.append(value)
    parts = (
        _MAGIC,
        _encode_str(field_name),
        _encode_int_tuple(tuple(normalized)),
    )
    return b"".join(parts)


def canonical_int_sequence_digest(field_name: str, values: Sequence[int]) -> str:
    """`sha256_hex(canonical_int_sequence_preimage(field_name, values))`."""
    return sha256_hex(canonical_int_sequence_preimage(field_name, values))


def _decode_hex_digest(digest_hex: str, *, label: str) -> bytes:
    if not isinstance(digest_hex, str) or len(digest_hex) != _HEX64_LENGTH:
        raise CanonicalizationError(
            f"{label} must be a 64-character lowercase hex sha256 digest, got {digest_hex!r}"
        )
    try:
        raw = bytes.fromhex(digest_hex)
    except ValueError as exc:
        raise CanonicalizationError(f"{label} is not valid hex: {digest_hex!r}") from exc
    if digest_hex != digest_hex.lower():
        raise CanonicalizationError(f"{label} must be lowercase hex: {digest_hex!r}")
    return raw


def component_leaf_preimage(
    *,
    layer_index: int,
    state_type: str,
    component_name: str,
    dtype: str,
    shape: Sequence[int],
    digest_hex: str,
) -> bytes:
    """Preimage for one ordered KDA/MLA/route state-component leaf.

    Each leaf binds the layer number, state type (e.g. "kda", "mla",
    "routes"), component name, dtype string, shape, and the component's own
    digest, matching the spec's requirement that these collections cannot be
    identified by digest alone.
    """
    if isinstance(layer_index, bool) or not isinstance(layer_index, int) or layer_index < 0:
        raise CanonicalizationError(f"layer_index must be a non-negative int, got {layer_index!r}")
    for label, value in (
        ("state_type", state_type),
        ("component_name", component_name),
        ("dtype", dtype),
    ):
        if not isinstance(value, str) or not value:
            raise CanonicalizationError(f"{label} must be a non-empty string, got {value!r}")
    if not isinstance(shape, (list, tuple)):
        raise CanonicalizationError(f"shape must be an explicit ordered list/tuple, got {shape!r}")
    normalized_shape = []
    for axis, dim in enumerate(shape):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise CanonicalizationError(f"malformed shape dimension at axis {axis}: {dim!r}")
        normalized_shape.append(dim)
    digest_bytes = _decode_hex_digest(digest_hex, label="digest_hex")
    parts = (
        _MAGIC,
        _encode_str("component"),
        _encode_int(layer_index),
        _encode_str(state_type),
        _encode_str(component_name),
        _encode_str(dtype),
        _encode_int_tuple(tuple(normalized_shape)),
        digest_bytes,
    )
    return b"".join(parts)


def component_leaf_digest(**kwargs) -> str:
    """`sha256_hex(component_leaf_preimage(**kwargs))`."""
    return sha256_hex(component_leaf_preimage(**kwargs))


def _merkle_leaf_hash(preimage: bytes) -> bytes:
    return hashlib.sha256(_MERKLE_LEAF_PREFIX + preimage).digest()


def _merkle_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_MERKLE_NODE_PREFIX + left + right).digest()


def _merkle_tree_hash(leaf_hashes: Sequence[bytes]) -> bytes:
    count = len(leaf_hashes)
    if count == 1:
        return leaf_hashes[0]
    split = 1
    while split * 2 < count:
        split *= 2
    return _merkle_node_hash(
        _merkle_tree_hash(leaf_hashes[:split]), _merkle_tree_hash(leaf_hashes[split:])
    )


def merkle_root(leaf_preimages: Sequence[bytes]) -> str:
    """RFC 6962-style Merkle tree hash over an explicit ordered leaf list.

    Domain-separated leaf (0x00 prefix) and internal-node (0x01 prefix)
    hashing prevents a leaf from being mistaken for an internal node.
    `leaf_preimages` must be an explicit list/tuple already in the declared
    per-layer/per-component order -- dictionary iteration order must never
    define this order, so a mapping is rejected outright. An empty collection
    is rejected rather than hashed to a fixed "empty" sentinel, since an
    empty route/state collection for a real layer indicates missing data,
    not a legitimate zero-element record.
    """
    if not isinstance(leaf_preimages, (list, tuple)):
        raise CanonicalizationError(
            f"leaf_preimages must be an explicit ordered list/tuple, got {type(leaf_preimages)!r}"
        )
    if len(leaf_preimages) == 0:
        raise CanonicalizationError("merkle_root requires at least one leaf; refusing empty input")
    leaf_hashes = []
    for leaf in leaf_preimages:
        if not isinstance(leaf, (bytes, bytearray)):
            raise CanonicalizationError(f"each leaf preimage must be raw bytes, got {type(leaf)!r}")
        leaf_hashes.append(_merkle_leaf_hash(bytes(leaf)))
    return _merkle_tree_hash(leaf_hashes).hex()
