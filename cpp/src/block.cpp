// TensorDelta - block.cpp
#include "block.hpp"

#include <stdexcept>

namespace td {

std::vector<BlockRef> split_into_blocks(const void* base, uint64_t nbytes,
                                        uint64_t block_size) {
  std::vector<BlockRef> refs;
  if (block_size == 0) throw std::invalid_argument("block_size must be > 0");
  if (nbytes == 0) return refs;
  const uint8_t* p = static_cast<const uint8_t*>(base);
  uint64_t off = 0;
  while (off < nbytes) {
    BlockRef r;
    r.offset = off;
    uint64_t remain = nbytes - off;
    r.size = static_cast<uint32_t>(remain < block_size ? remain : block_size);
    refs.push_back(r);
    off += r.size;
  }
  (void)p;
  return refs;
}

}  // namespace td
