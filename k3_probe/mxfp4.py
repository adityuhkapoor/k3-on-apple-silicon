"""Reference MXFP4 decoder used to validate the future Metal kernel."""

from __future__ import annotations

import numpy as np


# E2M1 values indexed by their raw four-bit representation.
E2M1 = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)


def decode_mxfp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode group-size-32 MXFP4 into float32.

    Two E2M1 values occupy each byte. One E8M0 scale byte covers 32 unpacked
    values. This slow implementation is for correctness, not inference.
    """
    if packed.dtype != np.uint8 or scales.dtype != np.uint8:
        raise TypeError("packed weights and scales must both be uint8")
    low = E2M1[packed & 0x0F]
    high = E2M1[packed >> 4]
    unpacked = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), np.float32)
    unpacked[..., 0::2] = low
    unpacked[..., 1::2] = high

    if unpacked.shape[-1] != scales.shape[-1] * 32:
        raise ValueError(
            f"{unpacked.shape[-1]} values do not match {scales.shape[-1]} scales"
        )
    powers = np.ldexp(np.ones(scales.shape, np.float32), scales.astype(np.int16) - 127)
    return (unpacked.reshape(*scales.shape, 32) * powers[..., None]).reshape(
        unpacked.shape
    )

