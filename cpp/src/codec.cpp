// TensorDelta - codec.cpp
#include "codec.hpp"

#include <zstd.h>

#include <cstring>
#include <stdexcept>

namespace td {

namespace {

void put_u32(std::vector<uint8_t>& v, uint32_t x) {
  v.insert(v.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + 4);
}
void put_u64(std::vector<uint8_t>& v, uint64_t x) {
  v.insert(v.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + 8);
}

struct Rd {
  const uint8_t* p;
  const uint8_t* end;
  void take(void* dst, size_t n) {
    if (static_cast<size_t>(end - p) < n) throw std::runtime_error("sparse: truncated input");
    std::memcpy(dst, p, n);
    p += n;
  }
  uint32_t u32() { uint32_t v; take(&v, 4); return v; }
  uint64_t u64() { uint64_t v; take(&v, 8); return v; }
};

// --- vectorized scanning helpers ---
// Word-at-a-time nonzero detection helpers live below (SSE2 when available).

// --- exact byte scanning ---
// SSE2 (baseline on x86-64) gives exact 16-byte-at-a-time zero/nonzero
// classification via pcmpeqb+movemask; scalar fallback elsewhere.
#if defined(__SSE2__)
#include <emmintrin.h>
#define TD_HAS_SSE2 1
#endif

// Index of the first byte != 0 in [p, p+n); returns n if all zero.
size_t first_nonzero(const uint8_t* p, size_t n) {
  size_t i = 0;
#if defined(TD_HAS_SSE2)
  const __m128i zero = _mm_setzero_si128();
  for (; i + 16 <= n; i += 16) {
    uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(
        _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i)), zero)));
    if (mask != 0xFFFF) return i + (__builtin_ctz(~mask));
  }
#endif
  for (; i < n; ++i)
    if (p[i] != 0) return i;
  return n;
}

// Index of the first byte == 0 in [p, p+n); returns n if all nonzero.
size_t first_zero(const uint8_t* p, size_t n) {
  size_t i = 0;
#if defined(TD_HAS_SSE2)
  const __m128i zero = _mm_setzero_si128();
  for (; i + 16 <= n; i += 16) {
    uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(
        _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i)), zero)));
    if (mask != 0) return i + (__builtin_ctz(mask));
  }
#endif
  for (; i < n; ++i)
    if (p[i] == 0) return i;
  return n;
}

}  // namespace

std::vector<uint8_t> zstd_compress(const uint8_t* src, size_t n, int level) {
  size_t bound = ZSTD_compressBound(n);
  std::vector<uint8_t> out(bound);
  size_t r = ZSTD_compress(out.data(), out.size(), src, n,
                           level > 0 ? level : ZSTD_CLEVEL_DEFAULT);
  if (ZSTD_isError(r)) throw std::runtime_error(std::string("zstd_compress: ") + ZSTD_getErrorName(r));
  out.resize(r);
  return out;
}

std::vector<uint8_t> zstd_decompress(const uint8_t* src, size_t n, size_t expected_size) {
  std::vector<uint8_t> out(expected_size);
  size_t r = ZSTD_decompress(out.data(), out.size(), src, n);
  if (ZSTD_isError(r)) throw std::runtime_error(std::string("zstd_decompress: ") + ZSTD_getErrorName(r));
  if (r != expected_size)
    throw std::runtime_error("zstd_decompress: size mismatch (" + std::to_string(r) + " != " +
                             std::to_string(expected_size) + ")");
  return out;
}

std::vector<uint8_t> zstd_decompress_any(const uint8_t* src, size_t n) {
  ZSTD_DStream* ds = ZSTD_createDStream();
  if (!ds) throw std::runtime_error("zstd_decompress_any: createDStream failed");
  size_t r = ZSTD_initDStream(ds);
  if (ZSTD_isError(r)) {
    ZSTD_freeDStream(ds);
    throw std::runtime_error(std::string("zstd init: ") + ZSTD_getErrorName(r));
  }
  ZSTD_inBuffer in{src, n, 0};
  std::vector<uint8_t> out;
  out.resize(ZSTD_DStreamOutSize() * 16);
  size_t out_pos = 0;
  while (true) {
    if (out_pos == out.size()) out.resize(out.size() * 2);
    ZSTD_outBuffer ob{out.data() + out_pos, out.size() - out_pos, 0};
    r = ZSTD_decompressStream(ds, &ob, &in);
    if (ZSTD_isError(r)) {
      ZSTD_freeDStream(ds);
      throw std::runtime_error(std::string("zstd_decompress_any: ") + ZSTD_getErrorName(r));
    }
    // No-progress guard: input exhausted but the frame is still incomplete
    // (truncated/corrupt payload). Without this, decompressStream would be
    // called forever with empty input -> 100% CPU spin.
    if (ob.pos == 0 && in.pos == in.size && r != 0) {
      ZSTD_freeDStream(ds);
      throw std::runtime_error("zstd_decompress_any: truncated frame (no progress)");
    }
    out_pos += ob.pos;
    if (r == 0 && in.pos == in.size) break;  // frame complete, input consumed
  }
  ZSTD_freeDStream(ds);
  out.resize(out_pos);
  return out;
}

uint64_t count_nonzero(const uint8_t* src, size_t n) {
  uint64_t nz = 0;
  size_t i = 0;
#if defined(TD_HAS_SSE2)
  const __m128i zero = _mm_setzero_si128();
  for (; i + 16 <= n; i += 16) {
    uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(
        _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), zero)));
    nz += 16 - static_cast<uint64_t>(__builtin_popcount(mask));
  }
#endif
  for (; i < n; ++i) nz += (src[i] != 0);
  return nz;
}

// --- FPC-style codec ---
std::vector<uint8_t> wordvarint_encode(const uint8_t* src, size_t n) {
  std::vector<uint8_t> out;
  out.reserve(n);
  uint32_t prev = 0;
  size_t nwords = n / 4;
  for (size_t w = 0; w < nwords; ++w) {
    uint32_t cur;
    std::memcpy(&cur, src + w * 4, 4);
    uint32_t x = cur ^ prev;
    prev = cur;
    while (x >= 0x80) {
      out.push_back(static_cast<uint8_t>(x & 0x7F) | 0x80);
      x >>= 7;
    }
    out.push_back(static_cast<uint8_t>(x));
  }
  out.insert(out.end(), src + nwords * 4, src + n);  // raw tail (n % 4)
  return out;
}

std::vector<uint8_t> wordvarint_decode(const uint8_t* enc, size_t enc_n, size_t expected_size) {
  std::vector<uint8_t> out(expected_size, 0);
  size_t ip = 0;
  uint32_t prev = 0;
  size_t nwords = expected_size / 4;
  for (size_t w = 0; w < nwords; ++w) {
    uint32_t x = 0;
    int shift = 0;
    while (true) {
      if (ip >= enc_n) throw std::runtime_error("fpc: truncated varint");
      uint8_t b = enc[ip++];
      x |= static_cast<uint32_t>(b & 0x7F) << shift;
      if ((b & 0x80) == 0) break;
      shift += 7;
      if (shift > 28) throw std::runtime_error("fpc: varint overrun");
    }
    uint32_t cur = x ^ prev;
    prev = cur;
    std::memcpy(out.data() + w * 4, &cur, 4);
  }
  // raw tail
  size_t tail = expected_size - nwords * 4;
  if (ip + tail > enc_n) throw std::runtime_error("fpc: truncated tail");
  std::memcpy(out.data() + nwords * 4, enc + ip, tail);
  ip += tail;
  if (ip != enc_n) throw std::runtime_error("fpc: trailing bytes");
  return out;
}

std::vector<uint8_t> sparse_encode(const uint8_t* delta, size_t n, const SparseParams& p) {
  // Pass 1: collect runs [start, end). Scans are word-at-a-time (first_zero /
  // first_nonzero); semantics identical to the original byte loops.
  struct Run {
    uint64_t off;
    uint32_t len;
  };
  std::vector<Run> runs;
  size_t i = 0;
  while (i < n) {
    i += first_nonzero(delta + i, n - i);  // skip zero bytes fast
    if (i >= n) break;
    size_t start = i;
    i += first_zero(delta + i, n - i);  // run of nonzero bytes ends at a zero
    runs.push_back({start, static_cast<uint32_t>(i - start)});
    // Extend this run across small zero gaps.
    // Invariant: `i` sits on a ZERO byte at loop entry (mirrors the original
    // byte-loop implementation — hopping past the gap here would make the
    // next window check trivially pass and swallow arbitrarily long zero
    // regions).
    while (i + p.gap < n) {
      if (first_nonzero(delta + i, p.gap) >= p.gap) break;  // gap is all zero
      i += first_nonzero(delta + i, p.gap);  // hop the zero gap (< gap bytes)
      if (i >= n) break;
      size_t z = first_zero(delta + i, n - i);
      i += z;  // extend through the nonzero run, stop at the next zero
      runs.back().len = static_cast<uint32_t>(i - runs.back().off);
      if (i >= n) break;  // nonzero bytes reached the very end: fully covered
    }
  }

  std::vector<uint8_t> out;
  out.reserve(4 + runs.size() * 20);
  put_u32(out, static_cast<uint32_t>(runs.size()));
  for (const Run& r : runs) {
    put_u64(out, r.off);
    put_u32(out, r.len);
    out.insert(out.end(), delta + r.off, delta + r.off + r.len);
  }
  return out;
}

std::vector<uint8_t> sparse_decode(const uint8_t* enc, size_t n, size_t expected_size) {
  std::vector<uint8_t> out(expected_size, 0);
  Rd r{enc, enc + n};
  uint32_t n_runs = r.u32();
  if (n_runs > 0xFFFFFFFu) throw std::runtime_error("sparse: absurd run count");
  for (uint32_t k = 0; k < n_runs; ++k) {
    uint64_t off = r.u64();
    uint32_t len = r.u32();
    if (off + len > expected_size) throw std::runtime_error("sparse: run out of range");
    if (static_cast<size_t>(r.end - r.p) < len) throw std::runtime_error("sparse: truncated run");
    std::memcpy(out.data() + off, r.p, len);
    r.p += len;
  }
  return out;
}

}  // namespace td
