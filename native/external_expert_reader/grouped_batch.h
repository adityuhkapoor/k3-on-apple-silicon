#pragma once

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include <mlx/array.h>

class GroupedExpertBatch {
 public:
  using Arrays = std::tuple<
      mlx::core::array,
      mlx::core::array,
      mlx::core::array,
      mlx::core::array,
      mlx::core::array,
      mlx::core::array>;

  struct Stats {
    std::uint64_t generation;
    std::uint64_t fill_calls;
    std::uint64_t successful_fills;
    std::uint64_t failed_fills;
    std::uint64_t bytes_read;
    std::uint64_t read_calls;
    std::uint64_t short_reads;
    std::uint64_t allocated_bytes;
    bool persistent_workers;
    std::uint64_t worker_jobs;
  };

  explicit GroupedExpertBatch(bool persistent_workers = false);
  ~GroupedExpertBatch();
  GroupedExpertBatch(const GroupedExpertBatch&) = delete;
  GroupedExpertBatch& operator=(const GroupedExpertBatch&) = delete;

  Arrays arrays() const;
  std::uint64_t fill(
      const std::vector<int>& fds,
      const std::vector<std::int64_t>& absolute_offsets);
  Stats stats() const;
  std::vector<std::uintptr_t> pointers() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
