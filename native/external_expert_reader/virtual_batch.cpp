#include "grouped_batch.h"

#include <stdexcept>

using mlx::core::array;

// Deliberately fail closed. MLX 0.32 on this host cannot safely adopt a
// sparse mmap arena as an external array: the raw-pointer constructor may
// materialize it, and the allocator capability probe itself crashes for this
// mapping type. Keeping the symbol allows the benchmark harness to record a
// deterministic rejection instead of silently falling back to mx.take.
struct VirtualExpertBank::Impl {};

VirtualExpertBank::VirtualExpertBank() : impl_(std::make_unique<Impl>()) {}
VirtualExpertBank::~VirtualExpertBank() = default;

std::uint64_t VirtualExpertBank::fill(
    int, const std::vector<int>&, const std::vector<std::int64_t>&) {
  throw std::runtime_error(
      "VirtualExpertBank disabled: MLX cannot safely adopt mmap arena on this host");
}

array VirtualExpertBank::base() const {
  throw std::runtime_error("VirtualExpertBank disabled on this host");
}

std::vector<std::uintptr_t> VirtualExpertBank::pointers() const { return {}; }

VirtualExpertBank::Stats VirtualExpertBank::stats() const {
  return Stats{0, 0, 0, 0, 0, 0};
}
