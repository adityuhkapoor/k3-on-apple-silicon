"""Native fixed-record K3 expert reader.

Importing :mod:`mlx.core` first registers MLX's nanobind-domain type casters.
"""

import mlx.core as _mx  # noqa: F401

from ._external_expert_reader import pread_expert, reset_stats, stats

try:
    from ._external_expert_reader import (
        GroupedExpertBatch,
        IndexedExpertBank,
        UnionGroupedExpertBatch,
        VirtualExpertBank,
        mmap_expert_record,
        mmap_shard_u8,
        u8_data_address,
    )
except ImportError:
    # Keep source-tree imports compatible with an older optional native build.
    mmap_shard_u8 = None
    mmap_expert_record = None
    u8_data_address = None
    GroupedExpertBatch = None
    IndexedExpertBank = None
    UnionGroupedExpertBatch = None
    VirtualExpertBank = None

__all__ = [
    "GroupedExpertBatch",
    "IndexedExpertBank",
    "UnionGroupedExpertBatch",
    "VirtualExpertBank",
    "mmap_shard_u8",
    "mmap_expert_record",
    "pread_expert",
    "reset_stats",
    "stats",
    "u8_data_address",
]
