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

struct ThreadZstdCCtx {
  ZSTD_CCtx* ctx = nullptr;
  ZSTD_CCtx* get() {
    if (!ctx) ctx = ZSTD_createCCtx();
    return ctx;
  }
  ~ThreadZstdCCtx() {
    if (ctx) ZSTD_freeCCtx(ctx);
  }
};

struct ThreadZstdDCtx {
  ZSTD_DCtx* ctx = nullptr;
  ZSTD_DCtx* get() {
    if (!ctx) ctx = ZSTD_createDCtx();
    return ctx;
  }
  ~ThreadZstdDCtx() {
    if (ctx) ZSTD_freeDCtx(ctx);
  }
};

ZSTD_CCtx* tls_cctx() {
  thread_local ThreadZstdCCtx holder;
  return holder.get();
}

ZSTD_DCtx* tls_dctx() {
  thread_local ThreadZstdDCtx holder;
  return holder.get();
}

}  // namespace

std::vector<uint8_t> zstd_compress(const uint8_t* src, size_t n, int level) {
  size_t bound = ZSTD_compressBound(n);
  std::vector<uint8_t> out(bound);
  int lvl = level > 0 ? level : ZSTD_CLEVEL_DEFAULT;
  ZSTD_CCtx* cctx = tls_cctx();
  size_t r = cctx ? ZSTD_compressCCtx(cctx, out.data(), out.size(), src, n, lvl)
                  : ZSTD_compress(out.data(), out.size(), src, n, lvl);
  if (ZSTD_isError(r)) throw std::runtime_error(std::string("zstd_compress: ") + ZSTD_getErrorName(r));
  out.resize(r);
  return out;
}

std::vector<uint8_t> zstd_decompress(const uint8_t* src, size_t n, size_t expected_size) {
  std::vector<uint8_t> out(expected_size);
  ZSTD_DCtx* dctx = tls_dctx();
  size_t r = dctx ? ZSTD_decompressDCtx(dctx, out.data(), out.size(), src, n)
                  : ZSTD_decompress(out.data(), out.size(), src, n);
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

// --- Floating-point byte-plane shuffle ---
std::vector<uint8_t> byte_shuffle(const uint8_t* src, size_t n, uint8_t elem_size) {
  std::vector<uint8_t> out(n);
  if (n == 0) return out;
  if (elem_size <= 1 || n < elem_size) {
    std::memcpy(out.data(), src, n);
    return out;
  }
  const size_t count = n / elem_size;
  const size_t body = count * elem_size;
  uint8_t* dst = out.data();
  if (elem_size == 2) {
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + count;
    const uint8_t* s = src;
    for (size_t i = 0; i < count; ++i, s += 2) {
      p0[i] = s[0];
      p1[i] = s[1];
    }
  } else if (elem_size == 4) {
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + count;
    uint8_t* p2 = dst + count * 2;
    uint8_t* p3 = dst + count * 3;
    const uint8_t* s = src;
    for (size_t i = 0; i < count; ++i, s += 4) {
      p0[i] = s[0];
      p1[i] = s[1];
      p2[i] = s[2];
      p3[i] = s[3];
    }
  } else if (elem_size == 8) {
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + count;
    uint8_t* p2 = dst + count * 2;
    uint8_t* p3 = dst + count * 3;
    uint8_t* p4 = dst + count * 4;
    uint8_t* p5 = dst + count * 5;
    uint8_t* p6 = dst + count * 6;
    uint8_t* p7 = dst + count * 7;
    const uint8_t* s = src;
    for (size_t i = 0; i < count; ++i, s += 8) {
      p0[i] = s[0];
      p1[i] = s[1];
      p2[i] = s[2];
      p3[i] = s[3];
      p4[i] = s[4];
      p5[i] = s[5];
      p6[i] = s[6];
      p7[i] = s[7];
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      for (size_t p = 0; p < elem_size; ++p) dst[p * count + i] = src[i * elem_size + p];
    }
  }
  if (body < n) std::memcpy(dst + body, src + body, n - body);
  return out;
}

std::vector<uint8_t> byte_unshuffle(const uint8_t* src, size_t n, uint8_t elem_size) {
  std::vector<uint8_t> out(n);
  if (n == 0) return out;
  if (elem_size <= 1 || n < elem_size) {
    std::memcpy(out.data(), src, n);
    return out;
  }
  const size_t count = n / elem_size;
  const size_t body = count * elem_size;
  uint8_t* dst = out.data();
  if (elem_size == 2) {
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + count;
    uint8_t* d = dst;
    for (size_t i = 0; i < count; ++i, d += 2) {
      d[0] = p0[i];
      d[1] = p1[i];
    }
  } else if (elem_size == 4) {
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + count;
    const uint8_t* p2 = src + count * 2;
    const uint8_t* p3 = src + count * 3;
    uint8_t* d = dst;
    for (size_t i = 0; i < count; ++i, d += 4) {
      d[0] = p0[i];
      d[1] = p1[i];
      d[2] = p2[i];
      d[3] = p3[i];
    }
  } else if (elem_size == 8) {
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + count;
    const uint8_t* p2 = src + count * 2;
    const uint8_t* p3 = src + count * 3;
    const uint8_t* p4 = src + count * 4;
    const uint8_t* p5 = src + count * 5;
    const uint8_t* p6 = src + count * 6;
    const uint8_t* p7 = src + count * 7;
    uint8_t* d = dst;
    for (size_t i = 0; i < count; ++i, d += 8) {
      d[0] = p0[i];
      d[1] = p1[i];
      d[2] = p2[i];
      d[3] = p3[i];
      d[4] = p4[i];
      d[5] = p5[i];
      d[6] = p6[i];
      d[7] = p7[i];
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      for (size_t p = 0; p < elem_size; ++p) dst[i * elem_size + p] = src[p * count + i];
    }
  }
  if (body < n) std::memcpy(dst + body, src + body, n - body);
  return out;
}

namespace {

inline uint16_t float_to_ordered16(uint16_t u) {
  return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
}
inline uint16_t ordered_to_float16(uint16_t o) {
  return (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u) : static_cast<uint16_t>(~o);
}
inline uint16_t zigzag_enc16(uint16_t u) {
  return static_cast<uint16_t>((u << 1) ^ static_cast<uint16_t>(0u - (u >> 15)));
}
inline uint16_t zigzag_dec16(uint16_t z) {
  return static_cast<uint16_t>((z >> 1) ^ static_cast<uint16_t>(0u - (z & 1u)));
}

inline uint32_t float_to_ordered32(uint32_t u) {
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
inline uint32_t ordered_to_float32(uint32_t o) {
  return (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
}
inline uint32_t zigzag_enc32(uint32_t u) {
  return (u << 1) ^ (0u - (u >> 31));
}
inline uint32_t zigzag_dec32(uint32_t z) {
  return (z >> 1) ^ (0u - (z & 1u));
}

inline uint64_t float_to_ordered64(uint64_t u) {
  return (u & 0x8000000000000000ull) ? ~u : (u ^ 0x8000000000000000ull);
}
inline uint64_t ordered_to_float64(uint64_t o) {
  return (o & 0x8000000000000000ull) ? (o ^ 0x8000000000000000ull) : ~o;
}
inline uint64_t zigzag_enc64(uint64_t u) {
  return (u << 1) ^ (0ull - (u >> 63));
}
inline uint64_t zigzag_dec64(uint64_t z) {
  return (z >> 1) ^ (0ull - (z & 1ull));
}

}  // namespace

std::vector<uint8_t> byte_shuffle_rotl1(const uint8_t* src, size_t n, uint8_t elem_size) {
  std::vector<uint8_t> out(n);
  if (n == 0) return out;
  if (elem_size <= 1 || n < elem_size) {
    std::memcpy(out.data(), src, n);
    return out;
  }
  const size_t count = n / elem_size;
  const size_t body = count * elem_size;
  uint8_t* dst = out.data();
  if (elem_size == 2) {
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + count;
    for (size_t i = 0; i < count; ++i) {
      uint16_t u;
      std::memcpy(&u, src + i * 2, 2);
      u = static_cast<uint16_t>((u << 1) | (u >> 15));
      p0[i] = static_cast<uint8_t>(u & 0xFFu);
      p1[i] = static_cast<uint8_t>(u >> 8);
    }
  } else if (elem_size == 4) {
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + count;
    uint8_t* p2 = dst + count * 2;
    uint8_t* p3 = dst + count * 3;
    for (size_t i = 0; i < count; ++i) {
      uint32_t u;
      std::memcpy(&u, src + i * 4, 4);
      u = (u << 1) | (u >> 31);
      p0[i] = static_cast<uint8_t>(u & 0xFFu);
      p1[i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
      p2[i] = static_cast<uint8_t>((u >> 16) & 0xFFu);
      p3[i] = static_cast<uint8_t>(u >> 24);
    }
  } else if (elem_size == 8) {
    uint8_t* p[8];
    for (int k = 0; k < 8; ++k) p[k] = dst + count * static_cast<size_t>(k);
    for (size_t i = 0; i < count; ++i) {
      uint64_t u;
      std::memcpy(&u, src + i * 8, 8);
      u = (u << 1) | (u >> 63);
      for (int k = 0; k < 8; ++k) p[k][i] = static_cast<uint8_t>((u >> (k * 8)) & 0xFFu);
    }
  } else {
    return byte_shuffle(src, n, elem_size);
  }
  if (body < n) std::memcpy(dst + body, src + body, n - body);
  return out;
}

std::vector<uint8_t> byte_unshuffle_rotr1(const uint8_t* src, size_t n, uint8_t elem_size) {
  std::vector<uint8_t> out(n);
  if (n == 0) return out;
  if (elem_size <= 1 || n < elem_size) {
    std::memcpy(out.data(), src, n);
    return out;
  }
  const size_t count = n / elem_size;
  const size_t body = count * elem_size;
  uint8_t* dst = out.data();
  if (elem_size == 2) {
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + count;
    for (size_t i = 0; i < count; ++i) {
      uint16_t u = static_cast<uint16_t>(p0[i]) | (static_cast<uint16_t>(p1[i]) << 8);
      u = static_cast<uint16_t>((u >> 1) | (u << 15));
      std::memcpy(dst + i * 2, &u, 2);
    }
  } else if (elem_size == 4) {
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + count;
    const uint8_t* p2 = src + count * 2;
    const uint8_t* p3 = src + count * 3;
    for (size_t i = 0; i < count; ++i) {
      uint32_t u = static_cast<uint32_t>(p0[i]) |
                   (static_cast<uint32_t>(p1[i]) << 8) |
                   (static_cast<uint32_t>(p2[i]) << 16) |
                   (static_cast<uint32_t>(p3[i]) << 24);
      u = (u >> 1) | (u << 31);
      std::memcpy(dst + i * 4, &u, 4);
    }
  } else if (elem_size == 8) {
    const uint8_t* p[8];
    for (int k = 0; k < 8; ++k) p[k] = src + count * static_cast<size_t>(k);
    for (size_t i = 0; i < count; ++i) {
      uint64_t u = 0;
      for (int k = 0; k < 8; ++k) u |= static_cast<uint64_t>(p[k][i]) << (k * 8);
      u = (u >> 1) | (u << 63);
      std::memcpy(dst + i * 8, &u, 8);
    }
  } else {
    return byte_unshuffle(src, n, elem_size);
  }
  if (body < n) std::memcpy(dst + body, src + body, n - body);
  return out;
}

std::vector<uint8_t> ordered_sub_zigzag_shuffle(const uint8_t* A, const uint8_t* B,
                                                size_t n, uint8_t elem_size) {
  std::vector<uint8_t> out(n);
  if (n == 0) return out;
  uint8_t* dst = out.data();
  if (elem_size != 2 && elem_size != 4 && elem_size != 8) {
    for (size_t i = 0; i < n; ++i) dst[i] = A[i] ^ B[i];
    return out;
  }
  const size_t count = n / elem_size;
  const size_t body = count * elem_size;
  if (elem_size == 2) {
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + count;
    for (size_t i = 0; i < count; ++i) {
      uint16_t ua, ub;
      std::memcpy(&ua, A + i * 2, 2);
      std::memcpy(&ub, B + i * 2, 2);
      uint16_t diff = static_cast<uint16_t>(float_to_ordered16(ub) - float_to_ordered16(ua));
      uint16_t z = zigzag_enc16(diff);
      p0[i] = static_cast<uint8_t>(z & 0xFFu);
      p1[i] = static_cast<uint8_t>(z >> 8);
    }
  } else if (elem_size == 4) {
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + count;
    uint8_t* p2 = dst + count * 2;
    uint8_t* p3 = dst + count * 3;
    for (size_t i = 0; i < count; ++i) {
      uint32_t ua, ub;
      std::memcpy(&ua, A + i * 4, 4);
      std::memcpy(&ub, B + i * 4, 4);
      uint32_t diff = float_to_ordered32(ub) - float_to_ordered32(ua);
      uint32_t z = zigzag_enc32(diff);
      p0[i] = static_cast<uint8_t>(z & 0xFFu);
      p1[i] = static_cast<uint8_t>((z >> 8) & 0xFFu);
      p2[i] = static_cast<uint8_t>((z >> 16) & 0xFFu);
      p3[i] = static_cast<uint8_t>(z >> 24);
    }
  } else {  // elem_size == 8
    uint8_t* p[8];
    for (int k = 0; k < 8; ++k) p[k] = dst + count * static_cast<size_t>(k);
    for (size_t i = 0; i < count; ++i) {
      uint64_t ua, ub;
      std::memcpy(&ua, A + i * 8, 8);
      std::memcpy(&ub, B + i * 8, 8);
      uint64_t diff = float_to_ordered64(ub) - float_to_ordered64(ua);
      uint64_t z = zigzag_enc64(diff);
      for (int k = 0; k < 8; ++k) p[k][i] = static_cast<uint8_t>((z >> (k * 8)) & 0xFFu);
    }
  }
  for (size_t i = body; i < n; ++i) dst[i] = A[i] ^ B[i];
  return out;
}

std::vector<uint8_t> ordered_sub_zigzag_unshuffle_apply(const uint8_t* A,
                                                        const uint8_t* shuf_zz,
                                                        size_t n, uint8_t elem_size) {
  std::vector<uint8_t> out(n);
  if (n == 0) return out;
  uint8_t* dst = out.data();
  if (elem_size != 2 && elem_size != 4 && elem_size != 8) {
    for (size_t i = 0; i < n; ++i) dst[i] = A[i] ^ shuf_zz[i];
    return out;
  }
  const size_t count = n / elem_size;
  const size_t body = count * elem_size;
  if (elem_size == 2) {
    const uint8_t* p0 = shuf_zz;
    const uint8_t* p1 = shuf_zz + count;
    for (size_t i = 0; i < count; ++i) {
      uint16_t ua;
      std::memcpy(&ua, A + i * 2, 2);
      uint16_t z = static_cast<uint16_t>(p0[i]) | (static_cast<uint16_t>(p1[i]) << 8);
      uint16_t diff = zigzag_dec16(z);
      uint16_t ub = ordered_to_float16(static_cast<uint16_t>(float_to_ordered16(ua) + diff));
      std::memcpy(dst + i * 2, &ub, 2);
    }
  } else if (elem_size == 4) {
    const uint8_t* p0 = shuf_zz;
    const uint8_t* p1 = shuf_zz + count;
    const uint8_t* p2 = shuf_zz + count * 2;
    const uint8_t* p3 = shuf_zz + count * 3;
    for (size_t i = 0; i < count; ++i) {
      uint32_t ua;
      std::memcpy(&ua, A + i * 4, 4);
      uint32_t z = static_cast<uint32_t>(p0[i]) |
                   (static_cast<uint32_t>(p1[i]) << 8) |
                   (static_cast<uint32_t>(p2[i]) << 16) |
                   (static_cast<uint32_t>(p3[i]) << 24);
      uint32_t diff = zigzag_dec32(z);
      uint32_t ub = ordered_to_float32(float_to_ordered32(ua) + diff);
      std::memcpy(dst + i * 4, &ub, 4);
    }
  } else {  // elem_size == 8
    const uint8_t* p[8];
    for (int k = 0; k < 8; ++k) p[k] = shuf_zz + count * static_cast<size_t>(k);
    for (size_t i = 0; i < count; ++i) {
      uint64_t ua;
      std::memcpy(&ua, A + i * 8, 8);
      uint64_t z = 0;
      for (int k = 0; k < 8; ++k) z |= static_cast<uint64_t>(p[k][i]) << (k * 8);
      uint64_t diff = zigzag_dec64(z);
      uint64_t ub = ordered_to_float64(float_to_ordered64(ua) + diff);
      std::memcpy(dst + i * 8, &ub, 8);
    }
  }
  for (size_t i = body; i < n; ++i) dst[i] = A[i] ^ shuf_zz[i];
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
