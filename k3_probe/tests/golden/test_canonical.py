"""Unit tests for golden.canonical: canonical byte encoding and SHA-256 hashing.

Run with: pytest k3_probe/tests/golden/test_canonical.py -q  (from the repo root)
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np
import pytest

from k3_probe.golden import canonical


# ---------------------------------------------------------------------------
# Independently reconstructed preimages/digests (no reliance on the code under
# test to build its own expectation).
# ---------------------------------------------------------------------------


def _reference_array_preimage(field_name, index_tuple, dtype_str, shape, raw_bytes):
    """Hand-rolled re-implementation of the array preimage layout."""
    parts = [b"K3GT1"]
    encoded_name = field_name.encode("utf-8")
    parts.append(struct.pack("<Q", len(encoded_name)) + encoded_name)
    parts.append(struct.pack("<Q", len(index_tuple)))
    for value in index_tuple:
        parts.append(struct.pack("<q", value))
    encoded_dtype = dtype_str.encode("utf-8")
    parts.append(struct.pack("<Q", len(encoded_dtype)) + encoded_dtype)
    parts.append(struct.pack("<q", len(shape)))
    parts.append(struct.pack("<Q", len(shape)))
    for dim in shape:
        parts.append(struct.pack("<q", dim))
    parts.append(raw_bytes)
    return b"".join(parts)


def test_array_preimage_matches_independent_reconstruction():
    array = np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4")
    preimage = canonical.canonical_array_preimage("logits", 5, array)
    expected = _reference_array_preimage("logits", (5,), "<f4", (4,), array.tobytes())
    assert preimage == expected
    assert canonical.canonical_array_digest("logits", 5, array) == hashlib.sha256(expected).hexdigest()


def test_array_preimage_with_tuple_index_matches_independent_reconstruction():
    array = np.array([[1, 2], [3, 4]], dtype="<i8")
    preimage = canonical.canonical_array_preimage("final_hidden", (3, 7), array)
    expected = _reference_array_preimage(
        "final_hidden", (3, 7), "<i8", (2, 2), array.tobytes()
    )
    assert preimage == expected


def test_int_sequence_preimage_matches_independent_reconstruction():
    values = (10, 20, 30)
    preimage = canonical.canonical_int_sequence_preimage("input_token_ids", values)
    parts = [b"K3GT1"]
    name = b"input_token_ids"
    parts.append(struct.pack("<Q", len(name)) + name)
    parts.append(struct.pack("<Q", len(values)))
    for v in values:
        parts.append(struct.pack("<q", v))
    expected = b"".join(parts)
    assert preimage == expected
    assert canonical.canonical_int_sequence_digest("input_token_ids", values) == hashlib.sha256(
        expected
    ).hexdigest()


def test_component_leaf_preimage_matches_independent_reconstruction():
    digest_hex = "ab" * 32
    preimage = canonical.component_leaf_preimage(
        layer_index=4,
        state_type="kda",
        component_name="recurrent",
        dtype="<f4",
        shape=(8, 16, 16),
        digest_hex=digest_hex,
    )
    parts = [b"K3GT1"]
    for s in ("component",):
        encoded = s.encode("utf-8")
        parts.append(struct.pack("<Q", len(encoded)) + encoded)
    parts.append(struct.pack("<q", 4))
    for s in ("kda", "recurrent", "<f4"):
        encoded = s.encode("utf-8")
        parts.append(struct.pack("<Q", len(encoded)) + encoded)
    shape = (8, 16, 16)
    parts.append(struct.pack("<Q", len(shape)))
    for dim in shape:
        parts.append(struct.pack("<q", dim))
    parts.append(bytes.fromhex(digest_hex))
    expected = b"".join(parts)
    assert preimage == expected


def test_merkle_root_of_two_leaves_matches_rfc6962_construction():
    leaf_a = b"leaf-a-preimage"
    leaf_b = b"leaf-b-preimage"
    root = canonical.merkle_root([leaf_a, leaf_b])
    hash_a = hashlib.sha256(b"\x00" + leaf_a).digest()
    hash_b = hashlib.sha256(b"\x00" + leaf_b).digest()
    expected_root = hashlib.sha256(b"\x01" + hash_a + hash_b).digest().hex()
    assert root == expected_root


def test_merkle_root_of_three_leaves_matches_rfc6962_construction():
    leaves = [b"one", b"two", b"three"]
    root = canonical.merkle_root(leaves)
    h0 = hashlib.sha256(b"\x00" + leaves[0]).digest()
    h1 = hashlib.sha256(b"\x00" + leaves[1]).digest()
    h2 = hashlib.sha256(b"\x00" + leaves[2]).digest()
    # RFC 6962 split point for n=3 is k=2 (largest power of two < n).
    left = hashlib.sha256(b"\x01" + h0 + h1).digest()
    expected_root = hashlib.sha256(b"\x01" + left + h2).digest().hex()
    assert root == expected_root


def test_single_leaf_merkle_root_is_the_leaf_hash():
    leaf = b"only-leaf"
    root = canonical.merkle_root([leaf])
    assert root == hashlib.sha256(b"\x00" + leaf).digest().hex()


# ---------------------------------------------------------------------------
# One-byte / dtype / shape / ordering / identity / NaN-payload mutations.
# ---------------------------------------------------------------------------


def test_one_byte_mutation_changes_array_digest():
    original = np.array([1.0, 2.0, 3.0], dtype="<f4")
    mutated = original.copy()
    raw = bytearray(mutated.tobytes())
    raw[0] ^= 0x01
    mutated = np.frombuffer(bytes(raw), dtype="<f4").copy()

    digest_original = canonical.canonical_array_digest("logits", 0, original)
    digest_mutated = canonical.canonical_array_digest("logits", 0, mutated)
    assert digest_original != digest_mutated


def test_dtype_mutation_changes_array_digest_even_with_same_bytes():
    as_f4 = np.array([1, 2, 3, 4], dtype="<i4").view("<f4")
    as_i4 = np.array([1, 2, 3, 4], dtype="<i4")
    assert as_f4.tobytes() == as_i4.tobytes()
    digest_f4 = canonical.canonical_array_digest("logits", 0, as_f4)
    digest_i4 = canonical.canonical_array_digest("logits", 0, as_i4)
    assert digest_f4 != digest_i4


def test_shape_mutation_changes_array_digest_even_with_same_bytes():
    flat = np.arange(12, dtype="<f4")
    reshaped = flat.reshape(3, 4).copy()
    digest_flat = canonical.canonical_array_digest("hidden", 0, flat)
    digest_reshaped = canonical.canonical_array_digest("hidden", 0, reshaped)
    assert digest_flat != digest_reshaped


def test_index_ordering_mutation_changes_array_digest():
    array = np.array([1.0, 2.0], dtype="<f4")
    digest_step_0 = canonical.canonical_array_digest("logits", 0, array)
    digest_step_1 = canonical.canonical_array_digest("logits", 1, array)
    assert digest_step_0 != digest_step_1


def test_field_name_mutation_changes_array_digest():
    array = np.array([1.0, 2.0], dtype="<f4")
    digest_logits = canonical.canonical_array_digest("logits", 0, array)
    digest_hidden = canonical.canonical_array_digest("final_hidden", 0, array)
    assert digest_logits != digest_hidden


def test_identity_same_input_produces_same_digest_repeatedly():
    array = np.array([1.0, 2.0, 3.0], dtype="<f4")
    digests = {canonical.canonical_array_digest("logits", 2, array) for _ in range(5)}
    assert len(digests) == 1


def test_nan_payload_mutation_changes_array_digest():
    quiet_nan = np.array([np.nan], dtype="<f4")
    alternate_nan = np.frombuffer(struct.pack("<I", 0x7FC00001), dtype="<f4")
    assert np.isnan(quiet_nan[0]) and np.isnan(alternate_nan[0])
    digest_quiet = canonical.canonical_array_digest("logits", 0, quiet_nan)
    digest_alternate = canonical.canonical_array_digest("logits", 0, alternate_nan)
    assert digest_quiet != digest_alternate


def test_nan_sign_bit_mutation_changes_array_digest():
    positive_nan = np.frombuffer(struct.pack("<I", 0x7FC00000), dtype="<f4")
    negative_nan = np.frombuffer(struct.pack("<I", 0xFFC00000), dtype="<f4")
    assert np.isnan(positive_nan[0]) and np.isnan(negative_nan[0])
    digest_pos = canonical.canonical_array_digest("logits", 0, positive_nan)
    digest_neg = canonical.canonical_array_digest("logits", 0, negative_nan)
    assert digest_pos != digest_neg


def test_int_sequence_ordering_mutation_changes_digest():
    original = canonical.canonical_int_sequence_digest("input_token_ids", (1, 2, 3))
    reordered = canonical.canonical_int_sequence_digest("input_token_ids", (1, 3, 2))
    assert original != reordered


def test_merkle_root_ordering_mutation_changes_root():
    leaves = [b"alpha", b"beta", b"gamma"]
    root_forward = canonical.merkle_root(leaves)
    root_reversed = canonical.merkle_root(list(reversed(leaves)))
    assert root_forward != root_reversed


def test_component_leaf_digest_changes_with_each_bound_field():
    base = dict(
        layer_index=1,
        state_type="kda",
        component_name="recurrent",
        dtype="<f4",
        shape=(2, 2),
        digest_hex="aa" * 32,
    )
    base_digest = canonical.component_leaf_digest(**base)

    for key, replacement in (
        ("layer_index", 2),
        ("state_type", "mla"),
        ("component_name", "q_conv"),
        ("dtype", "<f8"),
        ("shape", (2, 3)),
        ("digest_hex", "bb" * 32),
    ):
        mutated = dict(base)
        mutated[key] = replacement
        assert canonical.component_leaf_digest(**mutated) != base_digest, key


# ---------------------------------------------------------------------------
# Fail-closed rejections.
# ---------------------------------------------------------------------------


def test_rejects_object_dtype():
    array = np.array([1, 2, 3], dtype=object)
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("logits", 0, array)


def test_rejects_structured_dtype():
    array = np.zeros(2, dtype=[("a", "<f4"), ("b", "<f4")])
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("logits", 0, array)


def test_rejects_big_endian_byte_order():
    array = np.array([1.0, 2.0], dtype="<f4").astype(">f4")
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("logits", 0, array)


def test_rejects_non_contiguous_array():
    array = np.arange(10, dtype="<f4")[::2]
    assert not array.flags["C_CONTIGUOUS"]
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("logits", 0, array)


def test_rejects_non_ndarray_input():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("logits", 0, [1.0, 2.0, 3.0])


def test_rejects_bool_index():
    array = np.array([1.0], dtype="<f4")
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("logits", True, array)


def test_rejects_negative_index():
    array = np.array([1.0], dtype="<f4")
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("logits", -1, array)


def test_rejects_empty_field_name():
    array = np.array([1.0], dtype="<f4")
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_array_digest("", 0, array)


def test_int_sequence_rejects_bool_entries():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_int_sequence_digest("input_token_ids", (1, True, 3))


def test_int_sequence_rejects_negative_entries():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_int_sequence_digest("input_token_ids", (1, -2, 3))


def test_int_sequence_rejects_mapping_instead_of_ordered_list():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.canonical_int_sequence_digest("input_token_ids", {0: 1, 1: 2})


def test_merkle_root_rejects_empty_input():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.merkle_root([])


def test_merkle_root_rejects_mapping_instead_of_ordered_list():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.merkle_root({0: b"a", 1: b"b"})


def test_merkle_root_rejects_non_bytes_leaf():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.merkle_root([b"a", "not-bytes"])


def test_component_leaf_rejects_malformed_digest_hex():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.component_leaf_preimage(
            layer_index=0,
            state_type="mla",
            component_name="cache",
            dtype="<f4",
            shape=(1,),
            digest_hex="not-a-hex-digest",
        )


def test_component_leaf_rejects_uppercase_digest_hex():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.component_leaf_preimage(
            layer_index=0,
            state_type="mla",
            component_name="cache",
            dtype="<f4",
            shape=(1,),
            digest_hex=("AB" * 32),
        )


def test_component_leaf_rejects_negative_layer_index():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.component_leaf_preimage(
            layer_index=-1,
            state_type="mla",
            component_name="cache",
            dtype="<f4",
            shape=(1,),
            digest_hex=("ab" * 32),
        )


def test_validate_dtype_rejects_non_dtype_input():
    with pytest.raises(canonical.CanonicalizationError):
        canonical.validate_dtype("float32")


def test_validate_array_accepts_a_well_formed_array():
    array = np.array([1.0], dtype="<f4")
    canonical.validate_array(array)  # does not raise
