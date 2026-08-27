#include "grouped_batch.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using mlx::core::Shape;
using mlx::core::array;

namespace {
constexpr std::size_t kPageSize = 16 * 1024;
constexpr std::size_t kExpertBytes = 17'547'264;
struct TensorSpec { std::size_t offset, bytes; int rows, columns; };
constexpr std::array<TensorSpec, 6> kSpecs{{
    {0, 5'505'024, 3072, 1792}, {5'505'024, 344'064, 3072, 112},
    {5'849'088, 5'505'024, 3584, 1536}, {11'354'112, 344'064, 3584, 96},
    {11'698'176, 5'505'024, 3072, 1792}, {17'203'200, 344'064, 3072, 112},
}};
struct Mapping {
  void* base = MAP_FAILED;
  std::size_t length = 0;
  ~Mapping() { if (base != MAP_FAILED) ::munmap(base, length); }
};
struct Record {
  std::shared_ptr<Mapping> mapping;
  std::vector<array> arrays;
};

void validate(int fd, std::int64_t offset) {
  if (fd < 0 || offset < 0) throw std::invalid_argument("invalid expert source");
  struct stat st{};
  if (::fstat(fd, &st) != 0)
    throw std::system_error(errno, std::generic_category(), "fstat indexed expert");
  if (!S_ISREG(st.st_mode) || static_cast<std::uint64_t>(offset) > static_cast<std::uint64_t>(st.st_size) ||
      kExpertBytes > static_cast<std::uint64_t>(st.st_size) - static_cast<std::uint64_t>(offset))
    throw std::invalid_argument("expert record extends beyond source");
}

Record map_record(int fd, std::int64_t offset) {
  validate(fd, offset);
  const auto aligned = offset - (offset % static_cast<std::int64_t>(kPageSize));
  const auto prefix = static_cast<std::size_t>(offset - aligned);
  auto owner = std::make_shared<Mapping>();
  owner->length = prefix + kExpertBytes;
  owner->base = ::mmap(nullptr, owner->length, PROT_READ, MAP_PRIVATE, fd, aligned);
  if (owner->base == MAP_FAILED)
    throw std::system_error(errno, std::generic_category(), "mmap indexed expert");
  auto* record = static_cast<std::byte*>(owner->base) + prefix;
  Record result{owner, {}};
  result.arrays.reserve(kSpecs.size());
  for (const auto& spec : kSpecs) {
    auto* data = record + spec.offset;
    result.arrays.emplace_back(data, Shape{spec.rows, spec.columns}, mlx::core::uint8,
                               [owner](void*) mutable { owner.reset(); });
  }
  return result;
}
}  // namespace

struct IndexedExpertBank::Impl {
  mutable std::mutex mutex;
  std::vector<Record> records;
  std::vector<std::size_t> indices;
  std::uint64_t generation = 0, fill_calls = 0, successful_fills = 0, failed_fills = 0;
  std::uint64_t source_records = 0, mapped_bytes = 0, map_calls = 0;
};

IndexedExpertBank::IndexedExpertBank() : impl_(std::make_unique<Impl>()) {}
IndexedExpertBank::~IndexedExpertBank() = default;

std::uint64_t IndexedExpertBank::fill(
    const std::vector<int>& fds, const std::vector<std::int64_t>& offsets) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  ++impl_->fill_calls;
  try {
    if (fds.size() != offsets.size() || fds.empty())
      throw std::invalid_argument("fill requires equal non-empty source vectors");
    std::map<std::pair<int, std::int64_t>, std::size_t> by_source;
    std::vector<Record> next_records;
    std::vector<std::size_t> next_indices;
    next_records.reserve(fds.size());
    next_indices.reserve(fds.size());
    for (std::size_t slot = 0; slot < fds.size(); ++slot) {
      const auto key = std::make_pair(fds[slot], offsets[slot]);
      auto [it, inserted] = by_source.emplace(key, next_records.size());
      if (inserted) {
        next_records.push_back(map_record(fds[slot], offsets[slot]));
        ++impl_->map_calls;
      }
      next_indices.push_back(it->second);
    }
    impl_->records = std::move(next_records);
    impl_->indices = std::move(next_indices);
    impl_->source_records += fds.size();
    impl_->mapped_bytes = impl_->records.size() * kExpertBytes;
    ++impl_->successful_fills;
    return ++impl_->generation;
  } catch (...) {
    ++impl_->failed_fills;
    throw;
  }
}

IndexedExpertBank::FlatArrays IndexedExpertBank::arrays() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  FlatArrays result;
  result.reserve(impl_->records.size() * 6);
  for (const auto& record : impl_->records)
    for (const auto& value : record.arrays) result.push_back(value);
  return result;
}

std::vector<std::size_t> IndexedExpertBank::indices() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->indices;
}

IndexedExpertBank::Stats IndexedExpertBank::stats() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return {impl_->generation, impl_->fill_calls, impl_->successful_fills,
          impl_->failed_fills, impl_->source_records, impl_->records.size(),
          impl_->mapped_bytes, 0, impl_->map_calls};
}

std::vector<std::uintptr_t> IndexedExpertBank::pointers() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  std::vector<std::uintptr_t> result;
  for (const auto& record : impl_->records)
    for (const auto& value : record.arrays)
      result.push_back(reinterpret_cast<std::uintptr_t>(value.data<std::uint8_t>()));
  return result;
}

std::size_t IndexedExpertBank::unique_records() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->records.size();
}
