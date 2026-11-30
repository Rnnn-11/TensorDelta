// TensorDelta - block.hpp
// Fixed-size splitting of tensor payloads into blocks. The last block of a
// tensor may be short; all other blocks are exactly block_size bytes.
#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace td {

// Describes one block of one tensor within a checkpoint.
struct BlockRef {
  uint64_t tensor_index = 0;  // index into the checkpoint's tensor list
  uint64_t offset = 0;        // byte offset within the tensor payload
  uint32_t size = 0;          // actual bytes (last block may be short)
};

// Split [data, data+nbytes) into blocks of `block_size` bytes.
// Returns the byte ranges; hashing is done by the caller.
std::vector<BlockRef> split_into_blocks(const void* base, uint64_t nbytes,
                                        uint64_t block_size);

inline uint64_t blocks_for_size(uint64_t nbytes, uint64_t block_size) {
  return (nbytes + block_size - 1) / block_size;
}

}  // namespace td
