// TensorDelta - tensor.hpp
// Tensor metadata + raw byte buffer. Phase 1 keeps dtype/shape as plain
// metadata; the engine treats tensor payloads as opaque bytes for chunking.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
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

inline std::string_view dtype_without_byte_order(std::string_view dtype) {
  if (!dtype.empty() && (dtype.front() == '<' || dtype.front() == '>')) dtype.remove_prefix(1);
  return dtype;
}

// Bytes per element for supported dtype names.
inline uint64_t dtype_size(std::string_view dtype) {
  dtype = dtype_without_byte_order(dtype);
  if (dtype == "float32" || dtype == "int32" || dtype == "uint32") return 4;
  if (dtype == "float64" || dtype == "int64" || dtype == "uint64" ||
      dtype == "complex64")
    return 8;
  if (dtype == "complex128") return 16;
  if (dtype == "float16" || dtype == "bfloat16" || dtype == "int16" ||
      dtype == "uint16")
    return 2;
  if (dtype == "int8" || dtype == "uint8" || dtype == "bool") return 1;
  return 1;  // unknown: treat payload as opaque bytes
}

// Element width in bytes for floating-point byte-plane shuffling.
// Non-floating dtypes return 1 (no byte-plane transpose).
inline uint8_t float_elem_size(std::string_view dtype) {
  dtype = dtype_without_byte_order(dtype);
  if (dtype == "float32") return 4;
  if (dtype == "bfloat16" || dtype == "float16") return 2;
  if (dtype == "float64") return 8;
  return 1;
}

}  // namespace td
