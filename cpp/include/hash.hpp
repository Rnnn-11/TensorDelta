// TensorDelta - hash.hpp
// Content hashing for blocks: XXH3-128 via vendored xxHash (XXH_INLINE_ALL).
#pragma once

#include <cstdint>
#include <cstddef>
#include <functional>
#include <string>

namespace td {

// 128-bit content identifier. Also serves as the integrity checksum of a
// block's payload (recovery re-hashes and compares).
struct BlockId {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool operator==(const BlockId& o) const { return lo == o.lo && hi == o.hi; }
  bool operator!=(const BlockId& o) const { return !(*this == o); }
  bool operator<(const BlockId& o) const {
    if (hi != o.hi) return hi < o.hi;
    return lo < o.lo;
  }

  std::string hex() const;  // 32 lowercase hex chars
  static BlockId from_hex(const std::string& s);  // throws on bad input
};

// Hash a byte range with a fixed seed.
BlockId hash_block(const void* data, size_t size);

// XXH3_128 long/short dispatch is handled inside xxhash.h.
struct BlockIdHasher {
  size_t operator()(const BlockId& id) const noexcept {
    // 128->64 mix; low quality is fine for unordered_map bucketing.
    uint64_t h = id.hi * 0x9E3779B97F4A7C15ULL ^ id.lo;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }
};

}  // namespace td
