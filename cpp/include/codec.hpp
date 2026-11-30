// TensorDelta - codec.hpp
// Lossless encoders used by the adaptive delta pipeline:
//  - Zstd frame compression (via system libzstd)
//  - Sparse run-length encoding of mostly-zero XOR deltas
//
// Sparse format (little-endian):
//   u32 n_runs
//   per run: u64 offset | u32 len | len raw bytes
// Runs are zero-byte gaps >= gap_threshold are NOT merged (kept separate);
// the encoder merges runs separated by fewer than `gap` zero bytes.
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace td {

// --- Zstd ---
// Compress `src` with the given level (1..19, 0 = default 3).
// Throws std::runtime_error on failure.
std::vector<uint8_t> zstd_compress(const uint8_t* src, size_t n, int level);
std::vector<uint8_t> zstd_decompress(const uint8_t* src, size_t n, size_t expected_size);
// Decompress when the decompressed size is not declared up-front
// (streaming API; used for sparse payloads).
std::vector<uint8_t> zstd_decompress_any(const uint8_t* src, size_t n);

// --- Sparse ---
struct SparseParams {
  size_t gap = 16;  // merge runs separated by fewer zero bytes than this
};

std::vector<uint8_t> sparse_encode(const uint8_t* delta, size_t n, const SparseParams& p);
// Decode back into a buffer of exactly `expected_size` (the raw XOR image).
// Throws std::runtime_error if the encoding is malformed or overruns.
std::vector<uint8_t> sparse_decode(const uint8_t* enc, size_t n, size_t expected_size);

// Number of nonzero bytes in [src, src+n) — used for decision diagnostics.
uint64_t count_nonzero(const uint8_t* src, size_t n);

}  // namespace td
