"""Direct MXFP4 matrix-vector multiplication using a custom Metal kernel."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


HEADER = r"""
METAL_FUNC float k3_fp4_value(uchar nibble) {
    uchar magnitude = nibble & 7;
    float value;
    switch (magnitude) {
        case 0: value = 0.0f; break;
        case 1: value = 0.5f; break;
        case 2: value = 1.0f; break;
        case 3: value = 1.5f; break;
        case 4: value = 2.0f; break;
        case 5: value = 3.0f; break;
        case 6: value = 4.0f; break;
        default: value = 6.0f; break;
    }
    return (nibble & 8) ? -value : value;
}
"""


@lru_cache(maxsize=None)
def _kernel(rows: int, packed_columns: int):
    groups = packed_columns // 16
    source = f"""
        uint row = thread_position_in_grid.x;
        if (row >= {rows}) return;
        float sum = 0.0f;
        uint packed_base = row * {packed_columns};
        uint scale_base = row * {groups};
        for (uint byte_column = 0; byte_column < {packed_columns}; ++byte_column) {{
            uchar byte_value = packed[packed_base + byte_column];
            float scale = metal::exp2(float(scales[scale_base + byte_column / 16]) - 127.0f);
            uint input_column = byte_column * 2;
            sum += float(x[input_column]) * k3_fp4_value(byte_value & 15) * scale;
            sum += float(x[input_column + 1]) * k3_fp4_value(byte_value >> 4) * scale;
        }}
        output[row] = sum;
    """
    return mx.fast.metal_kernel(
        name=f"k3_mxfp4_matvec_{rows}_{packed_columns}",
        input_names=["x", "packed", "scales"],
        output_names=["output"],
        source=source,
        header=HEADER,
    )


def mxfp4_matvec(
    x: mx.array, packed: mx.array, scales: mx.array
) -> mx.array:
    """Calculate ``x @ decoded_weight.T`` without expanding the weights."""
    if x.ndim != 1:
        raise ValueError("The first probe kernel accepts one vector")
    if packed.ndim != 2 or scales.ndim != 2:
        raise ValueError("Packed values and scales must be matrices")
    rows, packed_columns = packed.shape
    if x.shape[0] != packed_columns * 2:
        raise ValueError("Input length does not match packed weight")
    if scales.shape != (rows, packed_columns // 16):
        raise ValueError("Scale matrix does not match 32-value groups")

    kernel = _kernel(rows, packed_columns)
    return kernel(
        inputs=[x, packed, scales],
        grid=(rows, 1, 1),
        threadgroup=(min(rows, 256), 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=None)
def _parallel_kernel(rows: int, packed_columns: int, threads: int):
    groups = packed_columns // 16
    source = f"""
        uint row = threadgroup_position_in_grid.x;
        uint lane = thread_position_in_threadgroup.x;
        threadgroup float partial[{threads}];
        float sum = 0.0f;
        uint packed_base = row * {packed_columns};
        uint scale_base = row * {groups};
        // A scale applies to 16 packed bytes (32 values). Computing exp2 once
        // per group avoids repeating the same scale conversion 16 times.
        for (uint group = lane; group < {groups}; group += {threads}) {{
            float scale = metal::exp2(float(scales[scale_base + group]) - 127.0f);
            uint first_byte = group * 16;
            for (uint in_group = 0; in_group < 16; ++in_group) {{
                uint byte_column = first_byte + in_group;
                uchar byte_value = packed[packed_base + byte_column];
                uint input_column = byte_column * 2;
                sum += float(x[input_column]) * k3_fp4_value(byte_value & 15) * scale;
                sum += float(x[input_column + 1]) * k3_fp4_value(byte_value >> 4) * scale;
            }}
        }}
        partial[lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = {threads // 2}; stride > 0; stride >>= 1) {{
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (lane == 0) output[row] = partial[0];
    """
    return mx.fast.metal_kernel(
        name=f"k3_mxfp4_parallel_{rows}_{packed_columns}_{threads}",
        input_names=["x", "packed", "scales"],
        output_names=["output"],
        source=source,
        header=HEADER,
    )


def mxfp4_matvec_parallel(
    x: mx.array, packed: mx.array, scales: mx.array, *, threads: int = 64
) -> mx.array:
    """Threadgroup-parallel packed matvec; one threadgroup produces one row."""
    if threads not in (32, 64, 128, 256):
        raise ValueError("threads must be a supported power of two")
    if x.ndim != 1 or packed.ndim != 2 or scales.ndim != 2:
        raise ValueError("Expected a vector and two matrices")
    rows, packed_columns = packed.shape
    if x.shape[0] != packed_columns * 2:
        raise ValueError("Input length does not match packed weight")
    if scales.shape != (rows, packed_columns // 16):
        raise ValueError("Scale matrix does not match 32-value groups")
    kernel = _parallel_kernel(rows, packed_columns, threads)
    return kernel(
        inputs=[x, packed, scales],
        grid=(rows * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.float32],
    )[0]
