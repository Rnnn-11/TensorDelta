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
  for (size_t i = 0; i < n; ++i) nz += (src[i] != 0);
  return nz;
}

std::vector<uint8_t> sparse_encode(const uint8_t* delta, size_t n, const SparseParams& p) {
  // Pass 1: collect runs [start, end).
  struct Run {
    uint64_t off;
    uint32_t len;
  };
  std::vector<Run> runs;
  size_t i = 0;
  while (i < n) {
    if (delta[i] == 0) {
      ++i;
      continue;
    }
    size_t start = i;
    while (i < n && delta[i] != 0) ++i;
    runs.push_back({start, static_cast<uint32_t>(i - start)});
    // Extend this run across small zero gaps.
    while (i + p.gap < n) {
      bool any_nonzero = false;
      for (size_t j = i; j < i + p.gap; ++j) {
        if (delta[j] != 0) {
          any_nonzero = true;
          break;
        }
      }
      if (!any_nonzero) break;
      size_t j = i;
      while (j < n && delta[j] == 0) ++j;
      if (j >= n) break;
      size_t start2 = j;
      while (j < n && delta[j] != 0) ++j;
      runs.back().len = static_cast<uint32_t>(j - runs.back().off);
      i = j;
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
