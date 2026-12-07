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

void xor_into(uint8_t* dst, const uint8_t* A, const uint8_t* B, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t x, y;
    std::memcpy(&x, A + i, 8);
    std::memcpy(&y, B + i, 8);
    x ^= y;
    std::memcpy(dst + i, &x, 8);
  }
  for (; i < n; ++i) dst[i] = A[i] ^ B[i];
}
}  // namespace

const char* delta_strategy_name(DeltaStrategy s) {
  switch (s) {
    case DeltaStrategy::kFull: return "full";
    case DeltaStrategy::kZstd: return "xor+zstd";
    case DeltaStrategy::kSparse: return "xor+sparse";
    case DeltaStrategy::kSparseZstd: return "xor+sparse+zstd";
    case DeltaStrategy::kWordVarint: return "xor+wordvarint";
    case DeltaStrategy::kShuffleZstd: return "xor+shuffle+zstd";
    case DeltaStrategy::kSubShuffleZstd: return "sub+shuffle+zstd";
  }
  return "?";
}

std::vector<uint8_t> xor_buffers(const uint8_t* A, const uint8_t* B, size_t n) {
  std::vector<uint8_t> d(n);
  xor_into(d.data(), A, B, n);
  return d;
}

DeltaDecision encode_delta_forced(DeltaStrategy forced, const uint8_t* A,
                                  const uint8_t* B, size_t n,
                                  const DeltaParams& p) {
  if (n == 0) throw std::invalid_argument("encode_delta_forced: empty block");
  auto t0 = std::chrono::steady_clock::now();
  DeltaDecision dec;
  dec.strategy = forced;

  if (forced == DeltaStrategy::kFull) {
    dec.encoded_size = n;
    dec.encode_ms = ms_since(t0);
    return dec;
  }

  if (forced == DeltaStrategy::kSparse && std::memcmp(A, B, n) == 0) {
    dec.encoded = {0, 0, 0, 0};
    dec.encoded_size = 4;
    dec.nonzero_bytes = 0;
    dec.encode_ms = ms_since(t0);
    return dec;
  }

  if (forced == DeltaStrategy::kSubShuffleZstd) {
    auto sh = ordered_sub_zigzag_shuffle(A, B, n, p.elem_size);
    dec.encoded = zstd_compress(sh.data(), sh.size(), p.zstd_level);
    dec.encoded_size = dec.encoded.size();
    dec.encode_ms = ms_since(t0);
    return dec;
  }

  std::vector<uint8_t> delta_raw(n);
  xor_into(delta_raw.data(), A, B, n);

  switch (forced) {
    case DeltaStrategy::kZstd:
      dec.encoded = zstd_compress(delta_raw.data(), n, p.zstd_level);
      break;
    case DeltaStrategy::kSparse:
      dec.encoded = sparse_encode(delta_raw.data(), n, {p.sparse_gap});
      break;
    case DeltaStrategy::kWordVarint:
      dec.encoded = wordvarint_encode(delta_raw.data(), n);
      break;
    case DeltaStrategy::kSparseZstd: {
      auto sp = sparse_encode(delta_raw.data(), n, {p.sparse_gap});
      dec.encoded = zstd_compress(sp.data(), sp.size(), p.zstd_level);
      break;
    }
    case DeltaStrategy::kShuffleZstd: {
      auto sh = byte_shuffle(delta_raw.data(), n, p.elem_size);
      dec.encoded = zstd_compress(sh.data(), sh.size(), p.zstd_level);
      break;
    }
    case DeltaStrategy::kFull:
    default:
      dec.strategy = DeltaStrategy::kFull;
      dec.encoded.clear();
      break;
  }
  dec.encoded_size = dec.strategy == DeltaStrategy::kFull ? n : dec.encoded.size();
  dec.encode_ms = ms_since(t0);
  return dec;
}

DeltaDecision encode_delta(const uint8_t* A, const uint8_t* B, size_t n,
                           const DeltaParams& p) {
  if (n == 0) throw std::invalid_argument("encode_delta: empty block");
  auto t0 = std::chrono::steady_clock::now();
  DeltaDecision dec;

  if (std::memcmp(A, B, n) == 0) {
    // A == B: zero XOR. Sparse encoding of an all-zero block is a 4-byte
    // zero run-count header (no temporary zero buffer needed).
    dec.strategy = DeltaStrategy::kSparse;
    dec.encoded = {0, 0, 0, 0};
    dec.encoded_size = 4;
    dec.nonzero_bytes = 0;
    dec.encode_ms = ms_since(t0);
    return dec;
  }

  // Candidate payloads over delta_raw. kFull's payload is empty (B goes to
  // the content store), so it competes via size = n below. XOR is word-wise
  // (8 bytes per op) — byte semantics unchanged.
  std::vector<uint8_t> delta_raw(n);
  xor_into(delta_raw.data(), A, B, n);
  dec.nonzero_bytes = count_nonzero(delta_raw.data(), n);

  // --- sample-based candidate gating (predict mode) ---
  // ~3% strided sample of the XOR image estimates the nonzero ratio without
  // encoding anything. Dense deltas cannot win the sparse family (each run
  // costs >= 12 bytes of record overhead), and high-magnitude word XORs
  // cannot win the FPC candidate (varints grow to 5 bytes/word).
  double est_nz_ratio = 1.0;
  double est_low_magnitude = 0.0;
  uint64_t sample_sub_hi_z = 0;
  uint64_t sample_xor_hi_z = 0;
  const bool try_shuffle = p.enable_shuffle && p.elem_size >= 2 && n >= p.elem_size;
  if (p.predict) {
    uint64_t snz = 0, stotal = 0, slow = 0, swords = 0;
    for (size_t i = 0; i + 8 <= n; i += 257) {
      snz += count_nonzero(delta_raw.data() + i, 8);
      stotal += 8;
      if (i % 4 == 0) {
        uint32_t x;
        std::memcpy(&x, delta_raw.data() + i, 4);
        ++swords;
        if (x <= 0x00FFFFFF) ++slow;  // high byte zero: varint <= 4 bytes
      }
      if (try_shuffle) {
        const size_t aligned = i - (i % p.elem_size);
        if (p.elem_size == 2 && aligned + 2 <= n) {
          uint16_t ua, ub;
          std::memcpy(&ua, A + aligned, 2);
          std::memcpy(&ub, B + aligned, 2);
          uint16_t oa = (ua & 0x8000u) ? static_cast<uint16_t>(~ua) : static_cast<uint16_t>(ua ^ 0x8000u);
          uint16_t ob = (ub & 0x8000u) ? static_cast<uint16_t>(~ub) : static_cast<uint16_t>(ub ^ 0x8000u);
          uint16_t d = static_cast<uint16_t>(ob - oa);
          uint16_t z = static_cast<uint16_t>((d << 1) ^ static_cast<uint16_t>(0u - (d >> 15)));
          uint16_t xr = static_cast<uint16_t>(ua ^ ub);
          if ((z >> 8) == 0) ++sample_sub_hi_z;
          if ((xr >> 8) == 0) ++sample_xor_hi_z;
        } else if (p.elem_size == 4 && aligned + 4 <= n) {
          uint32_t ua, ub;
          std::memcpy(&ua, A + aligned, 4);
          std::memcpy(&ub, B + aligned, 4);
          uint32_t oa = (ua & 0x80000000u) ? ~ua : (ua ^ 0x80000000u);
          uint32_t ob = (ub & 0x80000000u) ? ~ub : (ub ^ 0x80000000u);
          uint32_t d = ob - oa;
          uint32_t z = (d << 1) ^ (0u - (d >> 31));
          uint32_t xr = ua ^ ub;
          if ((z >> 24) == 0) ++sample_sub_hi_z;
          if (((z >> 16) & 0xFFu) == 0) ++sample_sub_hi_z;
          if ((xr >> 24) == 0) ++sample_xor_hi_z;
          if (((xr >> 16) & 0xFFu) == 0) ++sample_xor_hi_z;
        } else if (p.elem_size == 8 && aligned + 8 <= n) {
          uint64_t ua, ub;
          std::memcpy(&ua, A + aligned, 8);
          std::memcpy(&ub, B + aligned, 8);
          uint64_t oa = (ua & 0x8000000000000000ull) ? ~ua : (ua ^ 0x8000000000000000ull);
          uint64_t ob = (ub & 0x8000000000000000ull) ? ~ub : (ub ^ 0x8000000000000000ull);
          uint64_t d = ob - oa;
          uint64_t z = (d << 1) ^ (0ull - (d >> 63));
          uint64_t xr = ua ^ ub;
          if ((z >> 56) == 0) ++sample_sub_hi_z;
          if (((z >> 48) & 0xFFu) == 0) ++sample_sub_hi_z;
          if ((xr >> 56) == 0) ++sample_xor_hi_z;
          if (((xr >> 48) & 0xFFu) == 0) ++sample_xor_hi_z;
        }
      }
    }
    if (stotal) est_nz_ratio = static_cast<double>(snz) / stotal;
    if (swords) est_low_magnitude = static_cast<double>(slow) / swords;
  }
  bool try_sparse = !p.predict || est_nz_ratio < 0.30;
  bool try_fpc = (n % 4 == 0) && (!p.predict || est_low_magnitude >= 0.60);
  bool try_sub_shuffle = try_shuffle && (!p.predict || sample_sub_hi_z >= sample_xor_hi_z);
  bool try_xor_shuffle = try_shuffle && (!p.predict || sample_xor_hi_z > sample_sub_hi_z);
  bool try_plain_zstd = !(p.predict && try_shuffle && est_nz_ratio >= 0.30);

  // Build candidates, timing each individually so cpu_weight can compare
  // strategies by their own encode cost.
  struct Cand {
    DeltaStrategy s;
    size_t size;
    double restore_cost;
    double enc_ms;
    std::vector<uint8_t> payload;
  };
  std::vector<Cand> cands;
  auto timed = [&](const char* what, auto&& fn) {
    auto c0 = std::chrono::steady_clock::now();
    auto payload = fn();
    double ms = ms_since(c0);
    (void)what;
    return std::make_pair(std::move(payload), ms);
  };

  if (try_plain_zstd) {
    auto [pay, ms] = timed("zstd", [&] {
      return zstd_compress(delta_raw.data(), n, p.zstd_level);
    });
    cands.push_back({DeltaStrategy::kZstd, pay.size(),
                     static_cast<double>(pay.size() + n), ms, std::move(pay)});
  }
  if (try_xor_shuffle) {
    auto [pay, ms] = timed("shufflezstd", [&] {
      auto shuf = byte_shuffle(delta_raw.data(), n, p.elem_size);
      return zstd_compress(shuf.data(), shuf.size(), p.zstd_level);
    });
    cands.push_back({DeltaStrategy::kShuffleZstd, pay.size(),
                     static_cast<double>(pay.size() + 1.15 * n), ms, std::move(pay)});
  }
  if (try_sub_shuffle) {
    auto [pay, ms] = timed("subshufflezstd", [&] {
      auto shuf = ordered_sub_zigzag_shuffle(A, B, n, p.elem_size);
      return zstd_compress(shuf.data(), shuf.size(), p.zstd_level);
    });
    cands.push_back({DeltaStrategy::kSubShuffleZstd, pay.size(),
                     static_cast<double>(pay.size() + 1.15 * n), ms, std::move(pay)});
  }
  if (try_sparse) {
    auto sparse = timed("sparse", [&] {
      return sparse_encode(delta_raw.data(), n, {p.sparse_gap});
    });
    auto& pay = sparse.first;
    const double ms = sparse.second;
    size_t sparse_size = pay.size();
    std::vector<uint8_t> pay2;
    double ms2 = 0;
    if (sparse_size < n - n / 10) {  // gate: sparse blob barely shrinks -> skip 2nd zstd
      auto [p2, m2] = timed("sparsezstd", [&] {
        return zstd_compress(pay.data(), sparse_size, p.zstd_level);
      });
      pay2 = std::move(p2);
      ms2 = m2;
    }
    cands.push_back({DeltaStrategy::kSparse, sparse_size,
                     static_cast<double>(sparse_size + dec.nonzero_bytes), ms,
                     std::move(pay)});
    if (!pay2.empty()) {
      cands.push_back({DeltaStrategy::kSparseZstd, pay2.size(),
                       static_cast<double>(pay2.size() + sparse_size + dec.nonzero_bytes),
                       ms + ms2, std::move(pay2)});
    }
  }
  if (try_fpc) {
    auto [pay, ms] = timed("fpc", [&] { return wordvarint_encode(delta_raw.data(), n); });
    cands.push_back({DeltaStrategy::kWordVarint, pay.size(),
                     static_cast<double>(pay.size() * 1.2 + n), ms, std::move(pay)});
  }
  // kFull: payload empty, size n, restore cost n, encode cost 0.
  cands.push_back({DeltaStrategy::kFull, n, static_cast<double>(n), 0.0, {}});

  // Joint-cost objective: encoded_size + restore_weight * restore_cost +
  // cpu_weight * encode_ms. Default weights (0, 0) = pure size comparison —
  // identical to the previous behavior.
  const Cand* best = nullptr;
  double best_obj = 0;
  for (const auto& c : cands) {
    double obj = static_cast<double>(c.size) + p.restore_weight * c.restore_cost +
                 p.cpu_weight * c.enc_ms;
    if (!best || obj < best_obj) {
      best = &c;
      best_obj = obj;
    }
  }

  // Require the minimum gain (space term); otherwise fall back to full.
  if (static_cast<double>(best->size) > n * (1.0 - p.min_gain)) {
    best = &cands.back();  // kFull
  }

  dec.strategy = best->s;
  dec.encoded = std::move(best->payload);
  dec.encoded_size = best->s == DeltaStrategy::kFull ? n : dec.encoded.size();
  dec.encode_ms = ms_since(t0);
  return dec;
}

std::vector<uint8_t> decode_delta(DeltaStrategy s, const uint8_t* A, size_t n,
                                  const uint8_t* enc, size_t enc_n,
                                  uint8_t elem_size) {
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
    case DeltaStrategy::kWordVarint:
      d = wordvarint_decode(enc, enc_n, n);
      break;
    case DeltaStrategy::kShuffleZstd: {
      auto shuf = zstd_decompress(enc, enc_n, n);
      d = byte_unshuffle(shuf.data(), shuf.size(), elem_size);
      break;
    }
    case DeltaStrategy::kSubShuffleZstd: {
      auto shuf = zstd_decompress(enc, enc_n, n);
      auto out = ordered_sub_zigzag_unshuffle_apply(A, shuf.data(), n, elem_size);
      if (out.size() != n) throw std::runtime_error("decode_delta: size mismatch");
      return out;
    }
    case DeltaStrategy::kFull:
    default:
      throw std::logic_error("decode_delta: invalid strategy");
  }
  if (d.size() != n) throw std::runtime_error("decode_delta: size mismatch");
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t x, y;
    std::memcpy(&x, d.data() + i, 8);
    std::memcpy(&y, A + i, 8);
    x ^= y;
    std::memcpy(d.data() + i, &x, 8);
  }
  for (; i < n; ++i) d[i] ^= A[i];
  return d;
}

}  // namespace td
