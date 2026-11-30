// TensorDelta - delta.cpp
#include "delta.hpp"

#include "codec.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace td {

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

const char* delta_strategy_name(DeltaStrategy s) {
  switch (s) {
    case DeltaStrategy::kFull: return "full";
    case DeltaStrategy::kZstd: return "xor+zstd";
    case DeltaStrategy::kSparse: return "xor+sparse";
    case DeltaStrategy::kSparseZstd: return "xor+sparse+zstd";
    case DeltaStrategy::kFpc: return "xor+fpc";
  }
  return "?";
}

std::vector<uint8_t> xor_buffers(const uint8_t* A, const uint8_t* B, size_t n) {
  std::vector<uint8_t> d(n);
  for (size_t i = 0; i < n; ++i) d[i] = A[i] ^ B[i];
  return d;
}

DeltaDecision encode_delta(const uint8_t* A, const uint8_t* B, size_t n,
                           const DeltaParams& p) {
  if (n == 0) throw std::invalid_argument("encode_delta: empty block");
  auto t0 = std::chrono::steady_clock::now();
  DeltaDecision dec;

  if (std::memcmp(A, B, n) == 0) {
    // A == B: zero XOR. Valid and useful — the previous version's content may
    // only exist as a delta payload (not Ref-able), so represent the new
    // block as a delta against it. Sparse encoding of an all-zero vector is
    // a handful of bytes.
    SparseParams sp{p.sparse_gap};
    std::vector<uint8_t> zeros(n, 0);
    dec.strategy = DeltaStrategy::kSparse;
    dec.encoded = sparse_encode(zeros.data(), n, sp);
    dec.encoded_size = dec.encoded.size();
    dec.nonzero_bytes = 0;
    dec.encode_ms = ms_since(t0);
    return dec;
  }

  // Candidate payloads over delta_raw. kFull's payload is empty (B goes to
  // the content store), so it competes via size = n below. XOR is word-wise
  // (8 bytes per op) — byte semantics unchanged.
  std::vector<uint8_t> delta_raw(n);
  {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t x;
      std::memcpy(&x, A + i, 8);
      uint64_t y;
      std::memcpy(&y, B + i, 8);
      x ^= y;
      std::memcpy(delta_raw.data() + i, &x, 8);
    }
    for (; i < n; ++i) delta_raw[i] = A[i] ^ B[i];
  }
  dec.nonzero_bytes = count_nonzero(delta_raw.data(), n);

  auto c_zstd = zstd_compress(delta_raw.data(), n, p.zstd_level);
  auto c_sparse = sparse_encode(delta_raw.data(), n, {p.sparse_gap});
  // Gate: compressing a sparse blob that barely shrinks is pointless — the
  // decision would reject it anyway. Skip the second zstd pass when the
  // sparse payload is >= 90% of the raw block.
  std::vector<uint8_t> c_sz;
  if (c_sparse.size() < n - n / 10) {
    c_sz = zstd_compress(c_sparse.data(), c_sparse.size(), p.zstd_level);
  }
  // FPC candidate: only meaningful for whole 4-byte words (float/int32 data).
  std::vector<uint8_t> c_fpc;
  if (n % 4 == 0) c_fpc = fpc_encode(delta_raw.data(), n);

  // Metadata overhead: manifest block entry is ~64B regardless of strategy,
  // so the real decision variable is payload size vs full-block size.
  struct Cand {
    DeltaStrategy s;
    size_t size;
  };
  Cand cands[5] = {
    {DeltaStrategy::kZstd, c_zstd.size()},
    {DeltaStrategy::kSparse, c_sparse.size()},
    {DeltaStrategy::kSparseZstd, c_sz.empty() ? SIZE_MAX : c_sz.size()},
    {DeltaStrategy::kFpc, c_fpc.empty() ? SIZE_MAX : c_fpc.size()},
    {DeltaStrategy::kFull, n},
  };
  const Cand* best = &cands[4];
  for (int i = 3; i >= 0; --i)
    if (cands[i].size < best->size) best = &cands[i];

  // Require the minimum gain; otherwise fall back to full.
  if (static_cast<double>(best->size) > n * (1.0 - p.min_gain)) {
    best = &cands[4];
  }

  dec.strategy = best->s;
  switch (best->s) {
    case DeltaStrategy::kZstd: dec.encoded = std::move(c_zstd); break;
    case DeltaStrategy::kSparse: dec.encoded = std::move(c_sparse); break;
    case DeltaStrategy::kSparseZstd: dec.encoded = std::move(c_sz); break;
    case DeltaStrategy::kFpc: dec.encoded = std::move(c_fpc); break;
    case DeltaStrategy::kFull: dec.encoded.clear(); break;
  }
  dec.encoded_size = best->s == DeltaStrategy::kFull ? n : dec.encoded.size();
  dec.encode_ms = ms_since(t0);
  return dec;
}

std::vector<uint8_t> decode_delta(DeltaStrategy s, const uint8_t* A, size_t n,
                                  const uint8_t* enc, size_t enc_n) {
  std::vector<uint8_t> d;
  switch (s) {
    case DeltaStrategy::kZstd:
      d = zstd_decompress(enc, enc_n, n);
      break;
    case DeltaStrategy::kSparse:
      d = sparse_decode(enc, enc_n, n);
      break;
    case DeltaStrategy::kSparseZstd: {
      auto sp = zstd_decompress_any(enc, enc_n);
      d = sparse_decode(sp.data(), sp.size(), n);
      break;
    }
    case DeltaStrategy::kFpc:
      d = fpc_decode(enc, enc_n, n);
      break;
    case DeltaStrategy::kFull:
    default:
      throw std::logic_error("decode_delta: invalid strategy");
  }
  if (d.size() != n) throw std::runtime_error("decode_delta: size mismatch");
  for (size_t i = 0; i < n; ++i) d[i] ^= A[i];
  return d;
}

}  // namespace td
