#pragma once

#include <cstdint>
#include <string>
#include <tuple>

#include <mlx/array.h>

std::tuple<mlx::core::array, std::uintptr_t, std::uintptr_t, std::int64_t>
mmap_shard_u8(const std::string& path);

using MmapExpertResult = std::tuple<
    mlx::core::array,
    mlx::core::array,
    mlx::core::array,
    mlx::core::array,
    mlx::core::array,
    mlx::core::array,
    std::uintptr_t,
    std::uintptr_t,
    std::int64_t>;

MmapExpertResult mmap_expert_record(
    const std::string& path, std::int64_t absolute_offset);
