// TensorDelta - hash.cpp
#include "hash.hpp"

#define XXH_INLINE_ALL
#include "xxhash.h"

#include <cstdio>
#include <stdexcept>

namespace td {

std::string BlockId::hex() const {
  char buf[33];
  std::snprintf(buf, sizeof(buf), "%016lx%016lx",
                static_cast<unsigned long>(hi), static_cast<unsigned long>(lo));
  return std::string(buf, 32);
}

BlockId BlockId::from_hex(const std::string& s) {
  if (s.size() != 32) throw std::runtime_error("BlockId::from_hex: bad length");
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    throw std::runtime_error("BlockId::from_hex: bad char");
  };
  BlockId id;
  uint64_t hi = 0, lo = 0;
  for (int i = 0; i < 16; ++i) hi = (hi << 4) | static_cast<uint64_t>(nib(s[i]));
  for (int i = 16; i < 32; ++i) lo = (lo << 4) | static_cast<uint64_t>(nib(s[i]));
  id.hi = hi;
  id.lo = lo;
  return id;
}

BlockId hash_block(const void* data, size_t size) {
  XXH128_hash_t h = XXH3_128bits(data, size);
  BlockId id;
  id.lo = h.low64;
  id.hi = h.high64;
  return id;
}

}  // namespace td
