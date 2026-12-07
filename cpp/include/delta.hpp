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
  kWordVarint = 4,  // enc = wordvarint(delta_raw): consecutive-word XOR + varint
                    // (FPC-inspired; NOT the classic FPC algorithm)
  kShuffleZstd = 5,    // enc = zstd(byte_shuffle(delta_raw, elem_size)) for fp32/bf16/fp16/fp64
  kSubShuffleZstd = 6, // enc = zstd(byte_shuffle(zigzag(ordered(B) - ordered(A)), elem_size)) (v4)
};

constexpr size_t kNumDeltaStrategies = 7;

const char* delta_strategy_name(DeltaStrategy s);

// Element-wise XOR of two equal-size buffers.
std::vector<uint8_t> xor_buffers(const uint8_t* A, const uint8_t* B, size_t n);

struct DeltaParams {
  int zstd_level = 3;
  double min_gain = 0.02;        // encoded must be >= 2% smaller than B to be worth it
  size_t sparse_gap = 16;        // sparse run merge threshold
  // Joint-cost weights (0 = pure size, the default): the chosen candidate
  // minimizes encoded_size + restore_weight * restore_cost + cpu_weight *
  // candidate_encode_ms, where restore_cost is a processed-bytes estimate.
  double restore_weight = 0.0;
  double cpu_weight = 0.0;
  // Sample-based candidate gating (predict mode): estimate the XOR nonzero
  // ratio from a ~3% strided sample BEFORE any encoding; skip candidates
  // that cannot win at that density. Trades a small risk of misprediction
  // for a large encode-time reduction on dense deltas.
  bool predict = false;
  // Floating-point byte-plane shuffle parameters (appended for aggregate-init back-compat).
  uint8_t elem_size = 1;     // 2=bf16/fp16, 4=fp32, 8=fp64, 1=disabled
  bool enable_shuffle = true;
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

// Encode using a single explicitly forced strategy without evaluating the other
// adaptive candidates (experiment/ablation fast-path).
DeltaDecision encode_delta_forced(DeltaStrategy forced, const uint8_t* A,
                                  const uint8_t* B, size_t n,
                                  const DeltaParams& p);

// Inverse of encode_delta: produce B's raw bytes from base A and payload.
// `elem_size` is required for kShuffleZstd (ignored by other strategies).
// Throws std::runtime_error on any inconsistency.
std::vector<uint8_t> decode_delta(DeltaStrategy s, const uint8_t* A, size_t n,
                                  const uint8_t* enc, size_t enc_n,
                                  uint8_t elem_size = 1);

}  // namespace td
