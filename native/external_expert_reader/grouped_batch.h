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

// Default-off experimental loader for a fixed, small window of consecutive
// routed-expert positions.  ``fill`` takes one source record per final slot
// (position-major: position 0's 16 selected experts, then position 1's,
// etc.).  Equal (fd, absolute_offset) sources are read once into a bounded
// native scratch pool and copied into every final occurrence.  The returned
// arrays retain the original per-position expert ordering and have shape
// [positions, 16, rows, columns].
class UnionGroupedExpertBatch {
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
    std::uint64_t bytes_copied;
    std::uint64_t read_calls;
    std::uint64_t short_reads;
    std::uint64_t source_records;
    std::uint64_t unique_source_records;
    std::uint64_t allocated_bytes;
    std::uint64_t scratch_bytes;
    std::uint64_t worker_jobs;
  };

  explicit UnionGroupedExpertBatch(int positions);
  ~UnionGroupedExpertBatch();
  UnionGroupedExpertBatch(const UnionGroupedExpertBatch&) = delete;
  UnionGroupedExpertBatch& operator=(const UnionGroupedExpertBatch&) = delete;

  Arrays arrays() const;
  std::uint64_t fill(
      const std::vector<int>& fds,
      const std::vector<std::int64_t>& absolute_offsets);
  Stats stats() const;
  std::vector<std::uintptr_t> pointers() const;
  int positions() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Default-off zero-copy prototype for multi-position routed-expert ingestion.
// Each unique (fd, offset) source is mmap'd once and exposed through six MLX
// views. Position-major slots are represented by indices; no scratch arena,
// gather, or CPU copy is performed.
class IndexedExpertBank {
 public:
  using FlatArrays = std::vector<mlx::core::array>;

  struct Stats {
    std::uint64_t generation;
    std::uint64_t fill_calls;
    std::uint64_t successful_fills;
    std::uint64_t failed_fills;
    std::uint64_t source_records;
    std::uint64_t unique_source_records;
    std::uint64_t mapped_bytes;
    std::uint64_t bytes_copied;
    std::uint64_t map_calls;
  };

  IndexedExpertBank();
  ~IndexedExpertBank();
  IndexedExpertBank(const IndexedExpertBank&) = delete;
  IndexedExpertBank& operator=(const IndexedExpertBank&) = delete;

  std::uint64_t fill(
      const std::vector<int>& fds,
      const std::vector<std::int64_t>& absolute_offsets);
  FlatArrays arrays() const;
  std::vector<std::size_t> indices() const;
  Stats stats() const;
  std::vector<std::uintptr_t> pointers() const;
  std::size_t unique_records() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Reserved prototype seam for a zero-copy virtual-slot bank. It is currently
// fail-closed because this MLX/host combination cannot safely adopt the mmap
// arena as an external array. Callers must handle the explicit rejection.
class VirtualExpertBank {
 public:
  VirtualExpertBank();
  ~VirtualExpertBank();
  VirtualExpertBank(const VirtualExpertBank&) = delete;
  VirtualExpertBank& operator=(const VirtualExpertBank&) = delete;
  std::uint64_t fill(int positions, const std::vector<int>& fds,
                     const std::vector<std::int64_t>& absolute_offsets);
  mlx::core::array base() const;
  std::vector<std::uintptr_t> pointers() const;
  struct Stats {
    std::uint64_t generation, source_requests, unique_sources, mapped_slots,
        bytes_copied, arena_bytes;
  };
  Stats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
