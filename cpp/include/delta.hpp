// TensorDelta - delta.hpp
// XOR delta computation and the adaptive encoding decision.
//
// Given old bytes A and new bytes B (same size), delta_raw = A XOR B and
// B = A XOR delta_raw. The decision compares candidate encodings of
// delta_raw against storing B verbatim, taking metadata overhead and the
// required minimum gain into account. Encode time is measured and reported
// but the primary objective is stored size (see docs/algorithms.md).
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace td {

enum class DeltaStrategy : uint8_t {
  kFull = 0,       // store B verbatim (content-addressed block)
  kZstd = 1,       // B = A XOR zstd_dec(enc), enc = zstd(delta_raw)
  kSparse = 2,     // B = A XOR sparse_dec(enc)
  kSparseZstd = 3, // enc = zstd(sparse(delta_raw))
  kFpc = 4,        // enc = fpc(delta_raw) (varint of consecutive-word XOR)
};

const char* delta_strategy_name(DeltaStrategy s);

// Element-wise XOR of two equal-size buffers.
std::vector<uint8_t> xor_buffers(const uint8_t* A, const uint8_t* B, size_t n);

struct DeltaParams {
  int zstd_level = 3;
  double min_gain = 0.02;        // encoded must be >= 2% smaller than B to be worth it
  size_t sparse_gap = 16;        // sparse run merge threshold
};

struct DeltaDecision {
  DeltaStrategy strategy = DeltaStrategy::kFull;
  std::vector<uint8_t> encoded;  // payload to persist (empty for kFull)
  uint64_t encoded_size = 0;     // == encoded.size() or B size for kFull
  uint64_t nonzero_bytes = 0;    // nonzero bytes in delta_raw (diagnostics)
  double encode_ms = 0.0;        // wall time spent encoding
};

// Compute the decision for one block. A and B must have equal size > 0.
DeltaDecision encode_delta(const uint8_t* A, const uint8_t* B, size_t n,
                           const DeltaParams& p);

// Inverse of encode_delta: produce B's raw bytes from base A and payload.
// Throws std::runtime_error on any inconsistency.
std::vector<uint8_t> decode_delta(DeltaStrategy s, const uint8_t* A, size_t n,
                                  const uint8_t* enc, size_t enc_n);

}  // namespace td
