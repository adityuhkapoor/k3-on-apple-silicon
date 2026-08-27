#include "grouped_batch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

using mlx::core::Shape;
using mlx::core::array;

namespace {

constexpr std::size_t kPageSize = 16 * 1024;
constexpr std::size_t kExpertCount = 16;
constexpr std::size_t kExpertBytes = 17'547'264;

struct TensorSpec {
  std::size_t record_offset;
  std::size_t bytes_per_expert;
  int rows;
  int columns;
};

constexpr std::array<TensorSpec, 6> kSpecs{{
    {0, 5'505'024, 3072, 1792},
    {5'505'024, 344'064, 3072, 112},
    {5'849'088, 5'505'024, 3584, 1536},
    {11'354'112, 344'064, 3584, 96},
    {11'698'176, 5'505'024, 3072, 1792},
    {17'203'200, 344'064, 3072, 112},
}};

static_assert(
    kSpecs.back().record_offset + kSpecs.back().bytes_per_expert ==
    kExpertBytes);

struct GroupedStorage {
  std::array<void*, kSpecs.size()> buffers{};

  GroupedStorage() {
    std::size_t allocated = 0;
    try {
      for (std::size_t index = 0; index < kSpecs.size(); ++index) {
        const auto bytes = kExpertCount * kSpecs[index].bytes_per_expert;
        const int status =
            ::posix_memalign(&buffers[index], kPageSize, bytes);
        if (status != 0) {
          throw std::system_error(
              status, std::generic_category(), "posix_memalign grouped batch");
        }
        ++allocated;
      }
    } catch (...) {
      for (std::size_t index = 0; index < allocated; ++index) {
        std::free(buffers[index]);
        buffers[index] = nullptr;
      }
      throw;
    }
  }

  GroupedStorage(const GroupedStorage&) = delete;
  GroupedStorage& operator=(const GroupedStorage&) = delete;

  ~GroupedStorage() {
    for (void* buffer : buffers) {
      std::free(buffer);
    }
  }
};

constexpr std::uint64_t allocated_bytes() {
  std::uint64_t total = 0;
  for (const auto& spec : kSpecs) {
    total += kExpertCount * spec.bytes_per_expert;
  }
  return total;
}

void validate_source(int fd, std::int64_t offset) {
  if (fd < 0) {
    throw std::invalid_argument("all fds must be non-negative");
  }
  if (offset < 0) {
    throw std::invalid_argument("all absolute_offsets must be non-negative");
  }
  struct stat metadata {};
  if (::fstat(fd, &metadata) != 0) {
    throw std::system_error(
        errno, std::generic_category(), "fstat grouped expert source");
  }
  if (!S_ISREG(metadata.st_mode)) {
    throw std::invalid_argument("all grouped expert sources must be regular files");
  }
  const auto file_size = static_cast<std::uint64_t>(metadata.st_size);
  const auto start = static_cast<std::uint64_t>(offset);
  if (start > file_size || kExpertBytes > file_size - start) {
    throw std::invalid_argument(
        "grouped expert record extends beyond its source file");
  }
}

void preadv_exact(
    int fd,
    std::int64_t absolute_offset,
    std::array<iovec, kSpecs.size()> vectors,
    std::atomic<std::uint64_t>& bytes_read,
    std::atomic<std::uint64_t>& read_calls,
    std::atomic<std::uint64_t>& short_reads) {
  std::size_t first = 0;
  std::int64_t position = absolute_offset;
  while (first < vectors.size()) {
    errno = 0;
    const auto count = static_cast<int>(vectors.size() - first);
    const auto got = ::preadv(fd, vectors.data() + first, count, position);
    read_calls.fetch_add(1, std::memory_order_relaxed);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::system_error(
          errno, std::generic_category(), "preadv grouped expert");
    }
    if (got == 0) {
      short_reads.fetch_add(1, std::memory_order_relaxed);
      throw std::runtime_error("short preadv while filling grouped expert");
    }

    auto consumed = static_cast<std::size_t>(got);
    position += got;
    bytes_read.fetch_add(
        static_cast<std::uint64_t>(got), std::memory_order_relaxed);
    while (consumed != 0 && first < vectors.size()) {
      if (consumed >= vectors[first].iov_len) {
        consumed -= vectors[first].iov_len;
        ++first;
      } else {
        vectors[first].iov_base =
            static_cast<std::byte*>(vectors[first].iov_base) + consumed;
        vectors[first].iov_len -= consumed;
        consumed = 0;
      }
    }
  }
}

}  // namespace

struct GroupedExpertBatch::Impl {
  std::shared_ptr<GroupedStorage> storage{std::make_shared<GroupedStorage>()};
  Arrays external_arrays;
  mutable std::mutex fill_mutex;
  std::atomic<std::uint64_t> generation{0};
  std::atomic<std::uint64_t> fill_calls{0};
  std::atomic<std::uint64_t> successful_fills{0};
  std::atomic<std::uint64_t> failed_fills{0};
  std::atomic<std::uint64_t> bytes_read{0};
  std::atomic<std::uint64_t> read_calls{0};
  std::atomic<std::uint64_t> short_reads{0};
  const bool persistent_workers;
  std::atomic<std::uint64_t> worker_jobs{0};
  std::mutex job_mutex;
  std::condition_variable job_ready;
  std::condition_variable job_complete;
  bool stopping{false};
  std::uint64_t published_job{0};
  std::size_t completed_workers{0};
  std::array<int, kExpertCount> job_fds{};
  std::array<std::int64_t, kExpertCount> job_offsets{};
  std::array<std::exception_ptr, kExpertCount> job_errors{};
  std::vector<std::jthread> workers;

  explicit Impl(bool use_persistent_workers)
      : external_arrays(make_array(0),
                        make_array(1),
                        make_array(2),
                        make_array(3),
                        make_array(4),
                        make_array(5)),
        persistent_workers(use_persistent_workers) {
    if (!persistent_workers) {
      return;
    }
    workers.reserve(kExpertCount);
    try {
      for (std::size_t slot = 0; slot < kExpertCount; ++slot) {
        workers.emplace_back([this, slot] {
          std::uint64_t observed_job = 0;
          while (true) {
            int fd = -1;
            std::int64_t offset = 0;
            {
              std::unique_lock<std::mutex> lock(job_mutex);
              job_ready.wait(lock, [&] {
                return stopping || published_job > observed_job;
              });
              if (stopping) {
                return;
              }
              observed_job = published_job;
              fd = job_fds[slot];
              offset = job_offsets[slot];
            }

            std::exception_ptr error;
            try {
              read_slot(slot, fd, offset);
            } catch (...) {
              error = std::current_exception();
            }
            worker_jobs.fetch_add(1, std::memory_order_relaxed);

            {
              std::lock_guard<std::mutex> lock(job_mutex);
              job_errors[slot] = error;
              ++completed_workers;
              if (completed_workers == kExpertCount) {
                job_complete.notify_one();
              }
            }
          }
        });
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(job_mutex);
        stopping = true;
      }
      job_ready.notify_all();
      workers.clear();
      throw;
    }
  }

  ~Impl() {
    if (persistent_workers) {
      {
        std::lock_guard<std::mutex> lock(job_mutex);
        stopping = true;
      }
      job_ready.notify_all();
      // Join while the job synchronization members are still alive.
      workers.clear();
    }
  }

  array make_array(std::size_t index) {
    const auto& spec = kSpecs[index];
    auto owner = storage;
    return array(
        storage->buffers[index],
        Shape{
            static_cast<int>(kExpertCount), spec.rows, spec.columns},
        mlx::core::uint8,
        [owner](void*) mutable { owner.reset(); });
  }

  void read_slot(std::size_t slot, int fd, std::int64_t offset) {
    std::array<iovec, kSpecs.size()> vectors{};
    for (std::size_t tensor = 0; tensor < kSpecs.size(); ++tensor) {
      const auto& spec = kSpecs[tensor];
      vectors[tensor].iov_base =
          static_cast<std::byte*>(storage->buffers[tensor]) +
          slot * spec.bytes_per_expert;
      vectors[tensor].iov_len = spec.bytes_per_expert;
    }
    preadv_exact(
        fd,
        offset,
        vectors,
        bytes_read,
        read_calls,
        short_reads);
  }

  void run_persistent_fill(
      const std::vector<int>& fds,
      const std::vector<std::int64_t>& offsets) {
    std::unique_lock<std::mutex> lock(job_mutex);
    std::copy(fds.begin(), fds.end(), job_fds.begin());
    std::copy(offsets.begin(), offsets.end(), job_offsets.begin());
    job_errors.fill(nullptr);
    completed_workers = 0;
    ++published_job;
    job_ready.notify_all();
    job_complete.wait(lock, [&] {
      return completed_workers == kExpertCount;
    });
    for (const auto& error : job_errors) {
      if (error) {
        std::rethrow_exception(error);
      }
    }
  }
};

GroupedExpertBatch::GroupedExpertBatch(bool persistent_workers)
    : impl_(std::make_unique<Impl>(persistent_workers)) {}
GroupedExpertBatch::~GroupedExpertBatch() = default;

GroupedExpertBatch::Arrays GroupedExpertBatch::arrays() const {
  return impl_->external_arrays;
}

std::uint64_t GroupedExpertBatch::fill(
    const std::vector<int>& fds,
    const std::vector<std::int64_t>& absolute_offsets) {
  std::lock_guard<std::mutex> lock(impl_->fill_mutex);
  impl_->fill_calls.fetch_add(1, std::memory_order_relaxed);
  try {
    if (fds.size() != kExpertCount ||
        absolute_offsets.size() != kExpertCount) {
      throw std::invalid_argument(
          "fill requires exactly 16 fds and 16 absolute_offsets");
    }

    // Complete every fallible source/extent check before touching a buffer.
    for (std::size_t slot = 0; slot < kExpertCount; ++slot) {
      validate_source(fds[slot], absolute_offsets[slot]);
    }

    if (impl_->persistent_workers) {
      impl_->run_persistent_fill(fds, absolute_offsets);
    } else {
      std::array<std::exception_ptr, kExpertCount> errors{};
      // jthread joins already-created workers if a later constructor throws.
      std::vector<std::jthread> workers;
      workers.reserve(kExpertCount);
      for (std::size_t slot = 0; slot < kExpertCount; ++slot) {
        workers.emplace_back([&, slot] {
          try {
            impl_->read_slot(slot, fds[slot], absolute_offsets[slot]);
          } catch (...) {
            errors[slot] = std::current_exception();
          }
          impl_->worker_jobs.fetch_add(1, std::memory_order_relaxed);
        });
      }
      for (auto& worker : workers) {
        worker.join();
      }
      for (const auto& error : errors) {
        if (error) {
          std::rethrow_exception(error);
        }
      }
    }

    impl_->successful_fills.fetch_add(1, std::memory_order_relaxed);
    return impl_->generation.fetch_add(1, std::memory_order_release) + 1;
  } catch (...) {
    impl_->failed_fills.fetch_add(1, std::memory_order_relaxed);
    throw;
  }
}

GroupedExpertBatch::Stats GroupedExpertBatch::stats() const {
  return {
      impl_->generation.load(std::memory_order_acquire),
      impl_->fill_calls.load(std::memory_order_relaxed),
      impl_->successful_fills.load(std::memory_order_relaxed),
      impl_->failed_fills.load(std::memory_order_relaxed),
      impl_->bytes_read.load(std::memory_order_relaxed),
      impl_->read_calls.load(std::memory_order_relaxed),
      impl_->short_reads.load(std::memory_order_relaxed),
      allocated_bytes(),
      impl_->persistent_workers,
      impl_->worker_jobs.load(std::memory_order_relaxed),
  };
}

std::vector<std::uintptr_t> GroupedExpertBatch::pointers() const {
  std::vector<std::uintptr_t> result;
  result.reserve(kSpecs.size());
  for (void* buffer : impl_->storage->buffers) {
    result.push_back(reinterpret_cast<std::uintptr_t>(buffer));
  }
  return result;
}

namespace {

// A width-eight window holds 128 final records (about 2.09 GiB).  This cap is
// intentional: it keeps the experimental API from silently allocating an
// unbounded amount of unified memory while covering the captured widths used
// by the verifier.
constexpr std::size_t kMaxUnionPositions = 8;
constexpr std::size_t kUnionWorkerCount = 16;

struct UnionGroupedStorage {
  explicit UnionGroupedStorage(std::size_t positions) : positions(positions) {
    std::size_t allocated = 0;
    try {
      for (std::size_t index = 0; index < kSpecs.size(); ++index) {
        const auto bytes = positions * kExpertCount * kSpecs[index].bytes_per_expert;
        const int status = ::posix_memalign(&buffers[index], kPageSize, bytes);
        if (status != 0) {
          throw std::system_error(
              status, std::generic_category(), "posix_memalign union grouped batch");
        }
        ++allocated;
      }
    } catch (...) {
      for (std::size_t index = 0; index < allocated; ++index) {
        std::free(buffers[index]);
        buffers[index] = nullptr;
      }
      throw;
    }
  }

  UnionGroupedStorage(const UnionGroupedStorage&) = delete;
  UnionGroupedStorage& operator=(const UnionGroupedStorage&) = delete;

  ~UnionGroupedStorage() {
    for (void* buffer : buffers) {
      std::free(buffer);
    }
  }

  std::size_t positions;
  std::array<void*, kSpecs.size()> buffers{};
};

struct UnionScratchStorage {
  UnionScratchStorage() {
    std::size_t allocated = 0;
    try {
      for (void*& buffer : buffers) {
        const int status = ::posix_memalign(&buffer, kPageSize, kExpertBytes);
        if (status != 0) {
          throw std::system_error(
              status, std::generic_category(), "posix_memalign union scratch");
        }
        ++allocated;
      }
    } catch (...) {
      for (std::size_t index = 0; index < allocated; ++index) {
        std::free(buffers[index]);
        buffers[index] = nullptr;
      }
      throw;
    }
  }

  UnionScratchStorage(const UnionScratchStorage&) = delete;
  UnionScratchStorage& operator=(const UnionScratchStorage&) = delete;

  ~UnionScratchStorage() {
    for (void* buffer : buffers) {
      std::free(buffer);
    }
  }

  std::array<void*, kUnionWorkerCount> buffers{};
};

constexpr std::uint64_t union_allocated_bytes(std::size_t positions) {
  return allocated_bytes() * positions;
}

void pread_record_exact(
    int fd,
    std::int64_t absolute_offset,
    void* destination,
    std::atomic<std::uint64_t>& bytes_read,
    std::atomic<std::uint64_t>& read_calls,
    std::atomic<std::uint64_t>& short_reads) {
  auto* output = static_cast<std::byte*>(destination);
  std::size_t remaining = kExpertBytes;
  std::int64_t position = absolute_offset;
  while (remaining != 0) {
    errno = 0;
    const auto got = ::pread(fd, output, remaining, position);
    read_calls.fetch_add(1, std::memory_order_relaxed);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::system_error(
          errno, std::generic_category(), "pread union grouped expert");
    }
    if (got == 0) {
      short_reads.fetch_add(1, std::memory_order_relaxed);
      throw std::runtime_error("short pread while filling union grouped expert");
    }
    output += got;
    remaining -= static_cast<std::size_t>(got);
    position += got;
    bytes_read.fetch_add(static_cast<std::uint64_t>(got), std::memory_order_relaxed);
  }
}

}  // namespace

struct UnionGroupedExpertBatch::Impl {
  struct Task {
    int fd;
    std::int64_t offset;
    std::vector<std::size_t> final_slots;
  };

  explicit Impl(std::size_t positions)
      : positions(positions),
        storage(std::make_shared<UnionGroupedStorage>(positions)),
        scratch(std::make_unique<UnionScratchStorage>()),
        external_arrays(make_array(0), make_array(1), make_array(2),
                        make_array(3), make_array(4), make_array(5)) {}

  array make_array(std::size_t index) {
    const auto& spec = kSpecs[index];
    auto owner = storage;
    return array(
        storage->buffers[index],
        Shape{static_cast<int>(positions), static_cast<int>(kExpertCount),
              spec.rows, spec.columns},
        mlx::core::uint8,
        [owner](void*) mutable { owner.reset(); });
  }

  void copy_scratch_to_slot(void* scratch_record, std::size_t final_slot) {
    auto* source = static_cast<const std::byte*>(scratch_record);
    for (std::size_t tensor = 0; tensor < kSpecs.size(); ++tensor) {
      const auto& spec = kSpecs[tensor];
      auto* destination = static_cast<std::byte*>(storage->buffers[tensor]) +
          final_slot * spec.bytes_per_expert;
      std::memcpy(destination, source + spec.record_offset, spec.bytes_per_expert);
    }
    bytes_copied.fetch_add(kExpertBytes, std::memory_order_relaxed);
  }

  void execute_task(const Task& task, std::size_t worker_index) {
    void* scratch_record = scratch->buffers[worker_index];
    pread_record_exact(
        task.fd, task.offset, scratch_record, bytes_read, read_calls, short_reads);
    for (const auto final_slot : task.final_slots) {
      copy_scratch_to_slot(scratch_record, final_slot);
    }
  }

  const std::size_t positions;
  std::shared_ptr<UnionGroupedStorage> storage;
  std::unique_ptr<UnionScratchStorage> scratch;
  Arrays external_arrays;
  mutable std::mutex fill_mutex;
  std::atomic<std::uint64_t> generation{0};
  std::atomic<std::uint64_t> fill_calls{0};
  std::atomic<std::uint64_t> successful_fills{0};
  std::atomic<std::uint64_t> failed_fills{0};
  std::atomic<std::uint64_t> bytes_read{0};
  std::atomic<std::uint64_t> bytes_copied{0};
  std::atomic<std::uint64_t> read_calls{0};
  std::atomic<std::uint64_t> short_reads{0};
  std::atomic<std::uint64_t> source_records{0};
  std::atomic<std::uint64_t> unique_source_records{0};
  std::atomic<std::uint64_t> worker_jobs{0};
};

UnionGroupedExpertBatch::UnionGroupedExpertBatch(int positions) {
  if (positions <= 0 || static_cast<std::size_t>(positions) > kMaxUnionPositions) {
    throw std::invalid_argument("positions must be in [1, 8]");
  }
  impl_ = std::make_unique<Impl>(static_cast<std::size_t>(positions));
}

UnionGroupedExpertBatch::~UnionGroupedExpertBatch() = default;

UnionGroupedExpertBatch::Arrays UnionGroupedExpertBatch::arrays() const {
  return impl_->external_arrays;
}

std::uint64_t UnionGroupedExpertBatch::fill(
    const std::vector<int>& fds,
    const std::vector<std::int64_t>& absolute_offsets) {
  std::lock_guard<std::mutex> lock(impl_->fill_mutex);
  impl_->fill_calls.fetch_add(1, std::memory_order_relaxed);
  try {
    const auto expected = impl_->positions * kExpertCount;
    if (fds.size() != expected || absolute_offsets.size() != expected) {
      throw std::invalid_argument(
          "fill requires exactly positions * 16 fds and absolute_offsets");
    }

    // Ordered map gives a deterministic task order and treats two equal
    // (fd, offset) records as one physical source, while final_slots remains
    // position-major in the exact original request order.
    std::map<std::pair<int, std::int64_t>, std::size_t> task_by_source;
    std::vector<Impl::Task> tasks;
    tasks.reserve(expected);
    for (std::size_t final_slot = 0; final_slot < expected; ++final_slot) {
      const auto source = std::make_pair(fds[final_slot], absolute_offsets[final_slot]);
      const auto [iterator, inserted] = task_by_source.emplace(source, tasks.size());
      if (inserted) {
        validate_source(source.first, source.second);
        tasks.push_back({source.first, source.second, {}});
      }
      tasks[iterator->second].final_slots.push_back(final_slot);
    }

    std::atomic<std::size_t> next_task{0};
    std::vector<std::exception_ptr> errors(tasks.size());
    const auto worker_count = std::min(kUnionWorkerCount, tasks.size());
    std::vector<std::jthread> workers;
    workers.reserve(worker_count);
    for (std::size_t worker_index = 0; worker_index < worker_count; ++worker_index) {
      workers.emplace_back([&, worker_index] {
        while (true) {
          const auto task_index = next_task.fetch_add(1, std::memory_order_relaxed);
          if (task_index >= tasks.size()) {
            return;
          }
          try {
            impl_->execute_task(tasks[task_index], worker_index);
          } catch (...) {
            errors[task_index] = std::current_exception();
          }
          impl_->worker_jobs.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (auto& worker : workers) {
      worker.join();
    }
    for (const auto& error : errors) {
      if (error) {
        std::rethrow_exception(error);
      }
    }

    impl_->source_records.fetch_add(expected, std::memory_order_relaxed);
    impl_->unique_source_records.fetch_add(tasks.size(), std::memory_order_relaxed);
    impl_->successful_fills.fetch_add(1, std::memory_order_relaxed);
    return impl_->generation.fetch_add(1, std::memory_order_release) + 1;
  } catch (...) {
    impl_->failed_fills.fetch_add(1, std::memory_order_relaxed);
    throw;
  }
}

UnionGroupedExpertBatch::Stats UnionGroupedExpertBatch::stats() const {
  return {
      impl_->generation.load(std::memory_order_acquire),
      impl_->fill_calls.load(std::memory_order_relaxed),
      impl_->successful_fills.load(std::memory_order_relaxed),
      impl_->failed_fills.load(std::memory_order_relaxed),
      impl_->bytes_read.load(std::memory_order_relaxed),
      impl_->bytes_copied.load(std::memory_order_relaxed),
      impl_->read_calls.load(std::memory_order_relaxed),
      impl_->short_reads.load(std::memory_order_relaxed),
      impl_->source_records.load(std::memory_order_relaxed),
      impl_->unique_source_records.load(std::memory_order_relaxed),
      union_allocated_bytes(impl_->positions),
      kUnionWorkerCount * kExpertBytes,
      impl_->worker_jobs.load(std::memory_order_relaxed),
  };
}

std::vector<std::uintptr_t> UnionGroupedExpertBatch::pointers() const {
  std::vector<std::uintptr_t> result;
  result.reserve(kSpecs.size());
  for (void* buffer : impl_->storage->buffers) {
    result.push_back(reinterpret_cast<std::uintptr_t>(buffer));
  }
  return result;
}

int UnionGroupedExpertBatch::positions() const {
  return static_cast<int>(impl_->positions);
}
