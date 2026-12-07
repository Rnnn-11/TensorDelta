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

// --- FPC-style predictor codec (xor-of-consecutive-words + varint) ---
// Treats the buffer as little-endian uint32 words and encodes
// x_i = word_i XOR word_{i-1} (word_{-1} = 0) as 7-bit varints — values that
// change only in their low bytes (e.g. float deltas confined to the
// mantissa) cost 1-3 bytes instead of 4. Tail bytes (n % 4) are copied raw.
// Worst case ~1.25x expansion on random data; the adaptive decision takes
// care of that. Requires a decode with the exact original size.
std::vector<uint8_t> wordvarint_encode(const uint8_t* src, size_t n);
std::vector<uint8_t> wordvarint_decode(const uint8_t* enc, size_t enc_n, size_t expected_size);

// --- Floating-point byte-plane shuffle (bit-exact lossless transpose) ---
// Groups the p-th byte of every element together:
//   dst[p * count + i] = src[i * elem_size + p],  count = n / elem_size
// Any trailing (n % elem_size) bytes are copied verbatim at the end.
// Supported elem_size: 2 (bf16/fp16), 4 (fp32), 8 (fp64); <= 1 is a plain copy.
std::vector<uint8_t> byte_shuffle(const uint8_t* src, size_t n, uint8_t elem_size);
std::vector<uint8_t> byte_unshuffle(const uint8_t* src, size_t n, uint8_t elem_size);

// --- 1-bit exponent-aligned rotation + byte-plane shuffle (v4, bit-exact) ---
// Rotates each float element left by 1 bit before byte-plane transposition so
// all 8 IEEE-754 exponent bits (FP32/BF16) align into one pure byte plane
// without sign-bit splitting. Inverse rotates right by 1 bit after unshuffle.
std::vector<uint8_t> byte_shuffle_rotl1(const uint8_t* src, size_t n, uint8_t elem_size);
std::vector<uint8_t> byte_unshuffle_rotr1(const uint8_t* src, size_t n, uint8_t elem_size);

// --- IEEE-754 order-preserving float subtraction + ZigZag + byte-plane shuffle (v4) ---
// Maps each float bit pattern bijectively to an order-preserving unsigned integer
// (preserving -0.0, subnormals, Inf, and all NaN payloads bit-for-bit), computes
// modular diff ordered(B) - ordered(A), ZigZag-encodes signed small steps to
// small unsigned integers (eliminating XOR power-of-2 carry avalanches), and
// scatters directly into byte planes in one fused pass.
std::vector<uint8_t> ordered_sub_zigzag_shuffle(const uint8_t* A, const uint8_t* B,
                                                size_t n, uint8_t elem_size);
std::vector<uint8_t> ordered_sub_zigzag_unshuffle_apply(const uint8_t* A,
                                                        const uint8_t* shuf_zz,
                                                        size_t n, uint8_t elem_size);

// Number of nonzero bytes in [src, src+n) — used for decision diagnostics.
uint64_t count_nonzero(const uint8_t* src, size_t n);

}  // namespace td
