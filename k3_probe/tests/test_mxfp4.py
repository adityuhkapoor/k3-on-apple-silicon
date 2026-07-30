import numpy as np

from mxfp4 import decode_mxfp4


def test_two_nibbles_and_scale():
    packed = np.array([[0x21] * 16], dtype=np.uint8)
    scales = np.array([[127]], dtype=np.uint8)
    result = decode_mxfp4(packed, scales)
    assert result.shape == (1, 32)
    np.testing.assert_array_equal(result[0, 0::2], 0.5)
    np.testing.assert_array_equal(result[0, 1::2], 1.0)


def test_power_of_two_scale():
    packed = np.array([[0x77] * 16], dtype=np.uint8)
    scales = np.array([[125]], dtype=np.uint8)
    result = decode_mxfp4(packed, scales)
    np.testing.assert_array_equal(result, 1.5)


def test_official_low_nibble_first_and_sign_bit():
    packed = np.array([[0x9E] * 16], dtype=np.uint8)
    scales = np.array([[127]], dtype=np.uint8)
    result = decode_mxfp4(packed, scales)
    np.testing.assert_array_equal(result[0, 0::2], -4.0)
    np.testing.assert_array_equal(result[0, 1::2], -0.5)
