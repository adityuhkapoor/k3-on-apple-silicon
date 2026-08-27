#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <mlx/array.h>

#include <unistd.h>

#include "grouped_batch.h"
#include "mmap_shard.h"

namespace nb = nanobind;
using namespace nb::literals;
using mlx::core::Shape;
using mlx::core::array;

namespace {

constexpr std::size_t kPageSize = 16 * 1024;
constexpr std::size_t kExpertBytes = 17'547'264;

struct TensorSpec {
  std::size_t offset;
  std::size_t length;
  int rows;
  int columns;
};

constexpr TensorSpec kSpecs[] = {
    {0, 5'505'024, 3072, 1792},
    {5'505'024, 344'064, 3072, 112},
    {5'849'088, 5'505'024, 3584, 1536},
    {11'354'112, 344'064, 3584, 96},
    {11'698'176, 5'505'024, 3072, 1792},
    {17'203'200, 344'064, 3072, 112},
};

static_assert(kSpecs[5].offset + kSpecs[5].length == kExpertBytes);
static_assert(kExpertBytes % kPageSize == 0);

std::atomic<std::uint64_t> g_allocations{0};
std::atomic<std::uint64_t> g_frees{0};
std::atomic<std::uint64_t> g_bytes_read{0};
std::atomic<std::uint64_t> g_read_calls{0};
std::atomic<std::uint64_t> g_short_reads{0};
std::atomic<std::uint64_t> g_live_external_bytes{0};
std::atomic<std::uint64_t> g_peak_live_external_bytes{0};
std::atomic<std::uint64_t> g_zero_copy_arrays{0};
std::atomic<std::uint64_t> g_copied_arrays{0};
std::atomic<std::uint64_t> g_system_allocations{0};
std::atomic<std::uint64_t> g_system_frees{0};
std::atomic<std::uint64_t> g_pool_hits{0};
std::atomic<std::uint64_t> g_pool_misses{0};

class RecordBufferPool {
 public:
  static constexpr std::size_t kCapacity = 16;

  void* acquire() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!buffers_.empty()) {
        void* data = buffers_.back();
        buffers_.pop_back();
        g_pool_hits.fetch_add(1, std::memory_order_relaxed);
        return data;
      }
    }
    void* data = nullptr;
    const int status = posix_memalign(&data, kPageSize, kExpertBytes);
    if (status != 0) {
      throw std::system_error(
          status, std::generic_category(), "posix_memalign expert record");
    }
    g_pool_misses.fetch_add(1, std::memory_order_relaxed);
    g_system_allocations.fetch_add(1, std::memory_order_relaxed);
    return data;
  }

  void release(void* data) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (buffers_.size() < kCapacity) {
        buffers_.push_back(data);
        return;
      }
    }
    std::free(data);
    g_system_frees.fetch_add(1, std::memory_order_relaxed);
  }

  std::size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return buffers_.size();
  }

  ~RecordBufferPool() {
    for (void* data : buffers_) {
      std::free(data);
    }
  }

 private:
  mutable std::mutex mutex_;
  std::vector<void*> buffers_;
};

RecordBufferPool& buffer_pool() {
  static RecordBufferPool pool;
  return pool;
}

void update_peak(std::uint64_t live) {
  auto peak = g_peak_live_external_bytes.load(std::memory_order_relaxed);
  while (live > peak &&
         !g_peak_live_external_bytes.compare_exchange_weak(
             peak, live, std::memory_order_relaxed)) {
  }
}

struct AlignedRecord {
  void* data{nullptr};

  AlignedRecord() {
    data = buffer_pool().acquire();
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    const auto live =
        g_live_external_bytes.fetch_add(kExpertBytes, std::memory_order_relaxed) +
        kExpertBytes;
    update_peak(live);
  }

  AlignedRecord(const AlignedRecord&) = delete;
  AlignedRecord& operator=(const AlignedRecord&) = delete;

  ~AlignedRecord() {
    if (data != nullptr) {
      buffer_pool().release(data);
      g_frees.fetch_add(1, std::memory_order_relaxed);
      g_live_external_bytes.fetch_sub(kExpertBytes, std::memory_order_relaxed);
    }
  }
};

void pread_exact(int fd, void* destination, std::int64_t absolute_offset) {
  if (fd < 0) {
    throw std::invalid_argument("fd must be non-negative");
  }
  if (absolute_offset < 0) {
    throw std::invalid_argument("absolute_offset must be non-negative");
  }

  auto* output = static_cast<std::byte*>(destination);
  std::size_t remaining = kExpertBytes;
  std::int64_t position = absolute_offset;
  while (remaining > 0) {
    errno = 0;
    const auto got = ::pread(fd, output, remaining, position);
    g_read_calls.fetch_add(1, std::memory_order_relaxed);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::system_error(
          errno, std::generic_category(), "pread expert record");
    }
    if (got == 0) {
      g_short_reads.fetch_add(1, std::memory_order_relaxed);
      throw std::runtime_error(
          "short read: expert record ended before 17,547,264 bytes");
    }
    output += got;
    remaining -= static_cast<std::size_t>(got);
    position += got;
    g_bytes_read.fetch_add(
        static_cast<std::uint64_t>(got), std::memory_order_relaxed);
  }
}

using ExpertTuple =
    std::tuple<array, array, array, array, array, array>;

ExpertTuple pread_expert(int fd, std::int64_t absolute_offset) {
  auto owner = std::make_shared<AlignedRecord>();
  pread_exact(fd, owner->data, absolute_offset);

  std::vector<array> arrays;
  arrays.reserve(6);
  auto* base = static_cast<std::byte*>(owner->data);
  for (const auto& spec : kSpecs) {
    auto* region = base + spec.offset;
    array value(
        region,
        Shape{spec.rows, spec.columns},
        mlx::core::uint8,
        [owner](void*) mutable {
          // The shared_ptr capture owns the complete record. MLX invokes or
          // destroys this deleter only after this array no longer needs it.
          owner.reset();
        });
    if (value.data<std::uint8_t>() ==
        reinterpret_cast<std::uint8_t*>(region)) {
      g_zero_copy_arrays.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_copied_arrays.fetch_add(1, std::memory_order_relaxed);
    }
    arrays.emplace_back(std::move(value));
  }

  return {
      std::move(arrays[0]),
      std::move(arrays[1]),
      std::move(arrays[2]),
      std::move(arrays[3]),
      std::move(arrays[4]),
      std::move(arrays[5]),
  };
}

nb::dict stats() {
  nb::dict result;
  result["expert_bytes"] = kExpertBytes;
  result["allocations"] = g_allocations.load(std::memory_order_relaxed);
  result["frees"] = g_frees.load(std::memory_order_relaxed);
  result["bytes_read"] = g_bytes_read.load(std::memory_order_relaxed);
  result["read_calls"] = g_read_calls.load(std::memory_order_relaxed);
  result["short_reads"] = g_short_reads.load(std::memory_order_relaxed);
  result["live_external_bytes"] =
      g_live_external_bytes.load(std::memory_order_relaxed);
  result["peak_live_external_bytes"] =
      g_peak_live_external_bytes.load(std::memory_order_relaxed);
  result["zero_copy_arrays"] =
      g_zero_copy_arrays.load(std::memory_order_relaxed);
  result["copied_arrays"] =
      g_copied_arrays.load(std::memory_order_relaxed);
  result["system_allocations"] =
      g_system_allocations.load(std::memory_order_relaxed);
  result["system_frees"] = g_system_frees.load(std::memory_order_relaxed);
  result["pool_hits"] = g_pool_hits.load(std::memory_order_relaxed);
  result["pool_misses"] = g_pool_misses.load(std::memory_order_relaxed);
  result["pooled_buffers"] = buffer_pool().size();
  result["pooled_bytes"] = buffer_pool().size() * kExpertBytes;
  return result;
}

void reset_stats() {
  if (g_live_external_bytes.load(std::memory_order_relaxed) != 0) {
    throw std::runtime_error(
        "cannot reset stats while external expert buffers are live");
  }
  g_allocations.store(0, std::memory_order_relaxed);
  g_frees.store(0, std::memory_order_relaxed);
  g_bytes_read.store(0, std::memory_order_relaxed);
  g_read_calls.store(0, std::memory_order_relaxed);
  g_short_reads.store(0, std::memory_order_relaxed);
  g_peak_live_external_bytes.store(0, std::memory_order_relaxed);
  g_zero_copy_arrays.store(0, std::memory_order_relaxed);
  g_copied_arrays.store(0, std::memory_order_relaxed);
  g_system_allocations.store(0, std::memory_order_relaxed);
  g_system_frees.store(0, std::memory_order_relaxed);
  g_pool_hits.store(0, std::memory_order_relaxed);
  g_pool_misses.store(0, std::memory_order_relaxed);
}

std::uintptr_t u8_data_address(const array& value) {
  if (value.dtype() != mlx::core::uint8) {
    throw std::invalid_argument("u8_data_address requires a uint8 MLX array");
  }
  return reinterpret_cast<std::uintptr_t>(value.data<std::uint8_t>());
}

}  // namespace

NB_MODULE(_external_expert_reader, module) {
  module.doc() =
      "Exact pread of one fixed-size K3 routed expert into external MLX arrays";
  module.def(
      "pread_expert",
      &pread_expert,
      "fd"_a,
      "absolute_offset"_a,
      nb::call_guard<nb::gil_scoped_release>(),
      "Read one 17,547,264-byte K3 expert and return its six U8 MLX arrays.");
  module.def("stats", &stats);
  module.def("reset_stats", &reset_stats);
  module.def(
      "mmap_shard_u8",
      &mmap_shard_u8,
      "path"_a,
      "Map a complete read-only shard as a no-copy U8 MLX array shaped "
      "(file_size / 8, 8), returning array/base pointer/data pointer/size.");
  module.def(
      "mmap_expert_record",
      &mmap_expert_record,
      "path"_a,
      "absolute_offset"_a,
      nb::call_guard<nb::gil_scoped_release>(),
      "Page-align and map one K3 expert record, returning six no-copy U8 "
      "MLX views plus mapping base, record base, and mapped byte count.");
  module.def(
      "u8_data_address",
      &u8_data_address,
      "value"_a,
      "Return the backing address of a materialized U8 MLX array.");

  nb::class_<GroupedExpertBatch>(module, "GroupedExpertBatch")
      .def(
          nb::init<bool>(),
          "persistent_workers"_a = false,
          "Create one grouped batch. The default creates reader threads per "
          "fill; persistent_workers=True creates 16 fixed native workers.")
      .def(
          "arrays",
          &GroupedExpertBatch::arrays,
          "Return the six persistent projection-major U8 arrays in "
          "w1-packed, w1-scale, w2-packed, w2-scale, w3-packed, w3-scale "
          "order.")
      .def(
          "fill",
          &GroupedExpertBatch::fill,
          "fds"_a,
          "absolute_offsets"_a,
          nb::call_guard<nb::gil_scoped_release>(),
          "Scatter-read exactly 16 expert records into slot order and return "
          "the new generation. Call mx.synchronize() before fill, create new "
          "MLX expressions after fill, and finish evaluating them before the "
          "next fill. The GIL is released while 16 preadv workers run.")
      .def(
          "stats",
          [](const GroupedExpertBatch& self) {
            const auto value = self.stats();
            nb::dict result;
            result["generation"] = value.generation;
            result["fill_calls"] = value.fill_calls;
            result["successful_fills"] = value.successful_fills;
            result["failed_fills"] = value.failed_fills;
            result["bytes_read"] = value.bytes_read;
            result["read_calls"] = value.read_calls;
            result["short_reads"] = value.short_reads;
            result["allocated_bytes"] = value.allocated_bytes;
            result["live_bytes"] = value.allocated_bytes;
            result["persistent_workers"] = value.persistent_workers;
            result["worker_jobs"] = value.worker_jobs;
            return result;
          })
      .def("pointers", &GroupedExpertBatch::pointers)
      .def(
          "pointer_metadata",
          [](const GroupedExpertBatch& self) {
            constexpr const char* names[] = {
                "w1_packed",
                "w1_scale",
                "w2_packed",
                "w2_scale",
                "w3_packed",
                "w3_scale",
            };
            constexpr std::uint64_t bytes[] = {
                16ULL * 5'505'024,
                16ULL * 344'064,
                16ULL * 5'505'024,
                16ULL * 344'064,
                16ULL * 5'505'024,
                16ULL * 344'064,
            };
            const auto pointers = self.pointers();
            nb::list result;
            for (std::size_t index = 0; index < pointers.size(); ++index) {
              nb::dict item;
              item["name"] = names[index];
              item["address"] = pointers[index];
              item["bytes"] = bytes[index];
              item["alignment"] = std::uint64_t{16 * 1024};
              result.append(std::move(item));
            }
            return result;
          });

  nb::class_<UnionGroupedExpertBatch>(module, "UnionGroupedExpertBatch")
      .def(
          nb::init<int>(),
          "positions"_a,
          "Create a default-off position-major expert window (1..8 positions).")
      .def(
          "arrays",
          &UnionGroupedExpertBatch::arrays,
          "Return six persistent U8 arrays shaped "
          "[positions, 16, rows, columns] in w1-packed, w1-scale, "
          "w2-packed, w2-scale, w3-packed, w3-scale order.")
      .def(
          "fill",
          &UnionGroupedExpertBatch::fill,
          "fds"_a,
          "absolute_offsets"_a,
          nb::call_guard<nb::gil_scoped_release>(),
          "Read each unique (fd, offset) source exactly once into bounded "
          "native scratch, then copy it to every requested final position-major "
          "slot. Synchronize before refill and finish evaluating expressions "
          "that consume these arrays before the next fill.")
      .def(
          "stats",
          [](const UnionGroupedExpertBatch& self) {
            const auto value = self.stats();
            nb::dict result;
            result["generation"] = value.generation;
            result["fill_calls"] = value.fill_calls;
            result["successful_fills"] = value.successful_fills;
            result["failed_fills"] = value.failed_fills;
            result["bytes_read"] = value.bytes_read;
            result["bytes_copied"] = value.bytes_copied;
            result["read_calls"] = value.read_calls;
            result["short_reads"] = value.short_reads;
            result["source_records"] = value.source_records;
            result["unique_source_records"] = value.unique_source_records;
            result["allocated_bytes"] = value.allocated_bytes;
            result["live_bytes"] = value.allocated_bytes;
            result["scratch_bytes"] = value.scratch_bytes;
            result["worker_jobs"] = value.worker_jobs;
            result["positions"] = self.positions();
            return result;
          })
      .def("pointers", &UnionGroupedExpertBatch::pointers)
      .def("positions", &UnionGroupedExpertBatch::positions);

  nb::class_<IndexedExpertBank>(module, "IndexedExpertBank")
      .def(nb::init<>())
      .def("fill", &IndexedExpertBank::fill, "fds"_a, "absolute_offsets"_a,
           nb::call_guard<nb::gil_scoped_release>())
      .def("arrays", &IndexedExpertBank::arrays)
      .def("indices", &IndexedExpertBank::indices)
      .def("pointers", &IndexedExpertBank::pointers)
      .def("unique_records", &IndexedExpertBank::unique_records)
      .def("stats", [](const IndexedExpertBank& self) {
        const auto value = self.stats();
        nb::dict result;
        result["generation"] = value.generation;
        result["fill_calls"] = value.fill_calls;
        result["successful_fills"] = value.successful_fills;
        result["failed_fills"] = value.failed_fills;
        result["source_records"] = value.source_records;
        result["unique_source_records"] = value.unique_source_records;
        result["mapped_bytes"] = value.mapped_bytes;
        result["bytes_copied"] = value.bytes_copied;
        result["map_calls"] = value.map_calls;
        return result;
      });

  nb::class_<VirtualExpertBank>(module, "VirtualExpertBank")
      .def(nb::init<>())
      .def("fill", &VirtualExpertBank::fill, "positions"_a, "fds"_a,
           "absolute_offsets"_a, nb::call_guard<nb::gil_scoped_release>())
      .def("base", &VirtualExpertBank::base)
      .def("pointers", &VirtualExpertBank::pointers)
      .def("stats", [](const VirtualExpertBank& self) {
        const auto value = self.stats();
        nb::dict result;
        result["generation"] = value.generation;
        result["source_requests"] = value.source_requests;
        result["unique_sources"] = value.unique_sources;
        result["mapped_slots"] = value.mapped_slots;
        result["bytes_copied"] = value.bytes_copied;
        result["arena_bytes"] = value.arena_bytes;
        return result;
      });
}
