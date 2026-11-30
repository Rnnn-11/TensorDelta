// TensorDelta - tensor.hpp
// Tensor metadata + raw byte buffer. Phase 1 keeps dtype/shape as plain
// metadata; the engine treats tensor payloads as opaque bytes for chunking.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace td {

struct TensorMeta {
  std::string name;
  std::string dtype;             // "float32", "int64", ... (informational in phase 1)
  std::vector<int64_t> shape;
  uint64_t nbytes = 0;           // logical size in bytes
};

// A tensor with its payload. The engine does NOT take ownership of `data`
// during save calls; the buffer must stay alive until Save returns.
struct TensorData {
  TensorMeta meta;
  const uint8_t* data = nullptr;
};

// A tensor materialized by restore. Owns its bytes.
struct TensorBuffer {
  TensorMeta meta;
  std::vector<uint8_t> bytes;
};

inline size_t shape_numel(const std::vector<int64_t>& shape) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  return n;
}

}  // namespace td
