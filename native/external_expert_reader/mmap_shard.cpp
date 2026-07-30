#include "mmap_shard.h"

#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using mlx::core::Shape;
using mlx::core::array;

namespace {

constexpr std::size_t kExpertBytes = 17'547'264;

struct TensorSpec {
  std::size_t offset;
  int rows;
  int columns;
};

constexpr TensorSpec kSpecs[] = {
    {0, 3072, 1792},
    {5'505'024, 3072, 112},
    {5'849'088, 3584, 1536},
    {11'354'112, 3584, 96},
    {11'698'176, 3072, 1792},
    {17'203'200, 3072, 112},
};

struct ReadOnlyMapping {
  void* base{MAP_FAILED};
  std::size_t length{0};

  ReadOnlyMapping() = default;
  ReadOnlyMapping(const ReadOnlyMapping&) = delete;
  ReadOnlyMapping& operator=(const ReadOnlyMapping&) = delete;

  ~ReadOnlyMapping() {
    if (base != MAP_FAILED) {
      ::munmap(base, length);
    }
  }
};

}  // namespace

std::tuple<array, std::uintptr_t, std::uintptr_t, std::int64_t>
mmap_shard_u8(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(), "open shard");
  }

  struct stat metadata {};
  if (::fstat(fd, &metadata) != 0) {
    const int error = errno;
    ::close(fd);
    throw std::system_error(error, std::generic_category(), "fstat shard");
  }
  if (metadata.st_size <= 0) {
    ::close(fd);
    throw std::invalid_argument("shard must be non-empty");
  }
  if ((metadata.st_size % 8) != 0) {
    ::close(fd);
    throw std::invalid_argument("shard byte length must be divisible by 8");
  }

  const auto file_size = static_cast<std::uint64_t>(metadata.st_size);
  if (file_size > std::numeric_limits<std::size_t>::max()) {
    ::close(fd);
    throw std::overflow_error("shard is too large for this address space");
  }
  const auto rows = file_size / 8;
  if (rows > static_cast<std::uint64_t>(INT_MAX)) {
    ::close(fd);
    throw std::overflow_error("shard row count exceeds MLX int32 shape limit");
  }

  void* base = ::mmap(
      nullptr,
      static_cast<std::size_t>(file_size),
      PROT_READ,
      MAP_PRIVATE,
      fd,
      0);
  const int mmap_error = errno;
  ::close(fd);
  if (base == MAP_FAILED) {
    throw std::system_error(
        mmap_error, std::generic_category(), "mmap read-only shard");
  }
  if ((reinterpret_cast<std::uintptr_t>(base) % alignof(std::uint64_t)) != 0) {
    ::munmap(base, static_cast<std::size_t>(file_size));
    throw std::runtime_error("mmap base is not uint64-aligned");
  }

  auto owner = std::make_shared<ReadOnlyMapping>();
  owner->base = base;
  owner->length = static_cast<std::size_t>(file_size);
  array mapped(
      base,
      Shape{static_cast<int>(rows), 8},
      mlx::core::uint8,
      [owner](void*) mutable { owner.reset(); });
  const auto mapped_data =
      reinterpret_cast<std::uintptr_t>(mapped.data<std::uint8_t>());

  return {
      std::move(mapped),
      reinterpret_cast<std::uintptr_t>(base),
      mapped_data,
      static_cast<std::int64_t>(file_size),
  };
}

MmapExpertResult mmap_expert_record(
    const std::string& path, std::int64_t absolute_offset) {
  if (absolute_offset < 0) {
    throw std::invalid_argument("absolute_offset must be non-negative");
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(), "open shard");
  }
  struct stat metadata {};
  if (::fstat(fd, &metadata) != 0) {
    const int error = errno;
    ::close(fd);
    throw std::system_error(error, std::generic_category(), "fstat shard");
  }
  const auto file_size = static_cast<std::int64_t>(metadata.st_size);
  if (absolute_offset > file_size ||
      file_size - absolute_offset < static_cast<std::int64_t>(kExpertBytes)) {
    ::close(fd);
    throw std::invalid_argument("expert record extends beyond shard");
  }
  const long page_size_long = ::sysconf(_SC_PAGESIZE);
  if (page_size_long <= 0) {
    ::close(fd);
    throw std::runtime_error("could not determine system page size");
  }
  const auto page_size = static_cast<std::int64_t>(page_size_long);
  const auto aligned_offset = absolute_offset - (absolute_offset % page_size);
  const auto prefix = static_cast<std::size_t>(absolute_offset - aligned_offset);
  const auto mapping_length = prefix + kExpertBytes;
  void* mapping_base = ::mmap(
      nullptr,
      mapping_length,
      PROT_READ,
      MAP_PRIVATE,
      fd,
      aligned_offset);
  const int mmap_error = errno;
  ::close(fd);
  if (mapping_base == MAP_FAILED) {
    throw std::system_error(
        mmap_error, std::generic_category(), "mmap expert record");
  }
  auto owner = std::make_shared<ReadOnlyMapping>();
  owner->base = mapping_base;
  owner->length = mapping_length;
  auto* record_base = static_cast<std::byte*>(mapping_base) + prefix;
  if ((reinterpret_cast<std::uintptr_t>(record_base) %
       alignof(std::uint32_t)) != 0) {
    throw std::runtime_error("expert record is not uint32-aligned");
  }

  std::vector<array> arrays;
  arrays.reserve(6);
  for (const auto& spec : kSpecs) {
    auto* region = record_base + spec.offset;
    arrays.emplace_back(
        region,
        Shape{spec.rows, spec.columns},
        mlx::core::uint8,
        [owner](void*) mutable { owner.reset(); });
  }
  return {
      std::move(arrays[0]),
      std::move(arrays[1]),
      std::move(arrays[2]),
      std::move(arrays[3]),
      std::move(arrays[4]),
      std::move(arrays[5]),
      reinterpret_cast<std::uintptr_t>(mapping_base),
      reinterpret_cast<std::uintptr_t>(record_base),
      static_cast<std::int64_t>(mapping_length),
  };
}
