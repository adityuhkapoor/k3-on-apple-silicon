import os

import mlx.core as mx
import pytest

from virtual_expert_bank import EXPERT_BYTES, projection_views


def test_projection_views_use_expected_metadata_only_strides():
    base = mx.zeros((2 * 16 * EXPERT_BYTES,), dtype=mx.uint8)
    views = projection_views(base, 2)
    assert views["w1_packed"].shape == (2, 16, 3072, 1792)
    assert views["w2_scale"].shape == (2, 16, 3584, 96)


def test_projection_views_reject_invalid_arena():
    with pytest.raises(ValueError):
        projection_views(mx.zeros((1,), dtype=mx.uint8), 1)
    with pytest.raises(ValueError):
        projection_views(mx.zeros((16 * EXPERT_BYTES,), dtype=mx.uint8), 0)


@pytest.mark.skipif(os.environ.get("K3_NATIVE_VIRTUAL_BANK") != "1", reason="native hardware gate")
def test_native_virtual_bank_smoke():
    import external_expert_reader as native
    assert native.VirtualExpertBank is not None


def test_native_virtual_bank_disabled_path_is_explicit():
    native = pytest.importorskip("external_expert_reader")
    if native.VirtualExpertBank is None:
        pytest.skip("native extension unavailable")
    with pytest.raises(RuntimeError, match="disabled"):
        native.VirtualExpertBank().fill(1, [0] * 16, [0] * 16)
