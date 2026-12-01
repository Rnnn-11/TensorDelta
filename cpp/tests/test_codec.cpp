#include "codec.hpp"

#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

static std::vector<uint8_t> gen(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  return v;
}

static void test_zstd_roundtrip() {
  auto data = gen(100000, 1);
  auto enc = zstd_compress(data.data(), data.size(), 3);
  // Random data does not compress; just verify exact roundtrip and sane size.
  CHECK_LT(enc.size(), data.size() * 2);
  auto dec = zstd_decompress(enc.data(), enc.size(), data.size());
  CHECK(std::memcmp(dec.data(), data.data(), data.size()) == 0);
  // Truncated input must throw.
  CHECK_THROWS(zstd_decompress(enc.data(), enc.size() - 5, data.size()));
}

static void test_zstd_compressible() {
  std::vector<uint8_t> data(200000, 0x5A);
  auto enc = zstd_compress(data.data(), data.size(), 3);
  CHECK(enc.size() < 1000);
  auto dec = zstd_decompress(enc.data(), enc.size(), data.size());
  CHECK(std::memcmp(dec.data(), data.data(), data.size()) == 0);
}

static void test_zstd_decompress_any() {
  auto data = gen(50000, 2);
  auto enc = zstd_compress(data.data(), data.size(), 3);
  auto dec = zstd_decompress_any(enc.data(), enc.size());
  CHECK_EQ(dec.size(), data.size());
  CHECK(std::memcmp(dec.data(), data.data(), data.size()) == 0);
}

static void test_sparse_roundtrip() {
  // Mostly-zero delta with a few scattered runs.
  std::vector<uint8_t> delta(1 << 20, 0);
  std::mt19937 rng(3);
  for (int i = 0; i < 20; ++i) {
    size_t off = rng() % (delta.size() - 64);
    size_t len = rng() % 64;
    for (size_t j = 0; j < len; ++j) delta[off + j] = static_cast<uint8_t>(rng());
  }
  auto enc = sparse_encode(delta.data(), delta.size(), {16});
  CHECK(enc.size() < 4096);
  auto dec = sparse_decode(enc.data(), enc.size(), delta.size());
  CHECK(std::memcmp(dec.data(), delta.data(), delta.size()) == 0);
}

static void test_sparse_all_zero_and_all_nonzero() {
  std::vector<uint8_t> zero(4096, 0);
  auto e0 = sparse_encode(zero.data(), zero.size(), {16});
  CHECK_LT(e0.size(), size_t(16));
  auto d0 = sparse_decode(e0.data(), e0.size(), zero.size());
  CHECK(std::memcmp(d0.data(), zero.data(), zero.size()) == 0);

  auto nz = gen(4096, 4);
  auto e1 = sparse_encode(nz.data(), nz.size(), {16});
  // Worst case: encoding larger than input is allowed; decode must be exact.
  auto d1 = sparse_decode(e1.data(), e1.size(), nz.size());
  CHECK(std::memcmp(d1.data(), nz.data(), nz.size()) == 0);
}

static void test_sparse_nonzero_tail() {
  // Regression: a nonzero run extending to the very end (no trailing zero)
  // must be fully covered by the encoding. The vectorized scanner once
  // dropped this tail (decode mismatch at exactly the gap boundary).
  std::vector<uint8_t> delta(300, 0);
  std::mt19937 rng(9);
  for (size_t i = 100; i < 300; ++i) delta[i] = static_cast<uint8_t>(rng());
  auto enc = sparse_encode(delta.data(), delta.size(), {16});
  auto dec = sparse_decode(enc.data(), enc.size(), delta.size());
  CHECK(std::memcmp(dec.data(), delta.data(), delta.size()) == 0);
}

// Differential fuzz: the original byte-loop reference implementation, kept
// here to pin the vectorized scanner's exact semantics.
static std::vector<uint8_t> sparse_encode_ref(const uint8_t* delta, size_t n,
                                              const SparseParams& p) {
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
    while (i + p.gap < n) {
      bool any_nonzero = false;
      for (size_t j = i; j < i + p.gap; ++j)
        if (delta[j] != 0) {
          any_nonzero = true;
          break;
        }
      if (!any_nonzero) break;
      size_t j = i;
      while (j < n && delta[j] == 0) ++j;
      if (j >= n) break;
      while (j < n && delta[j] != 0) ++j;
      runs.back().len = static_cast<uint32_t>(j - runs.back().off);
      i = j;
    }
  }
  std::vector<uint8_t> out;
  auto pu32 = [&](uint32_t v) { out.insert(out.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 4); };
  auto pu64 = [&](uint64_t v) { out.insert(out.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 8); };
  pu32(static_cast<uint32_t>(runs.size()));
  for (const Run& r : runs) {
    pu64(r.off);
    pu32(r.len);
    out.insert(out.end(), delta + r.off, delta + r.off + r.len);
  }
  return out;
}

static void test_sparse_fuzz_vs_reference() {
  std::mt19937 rng(2026);
  for (int trial = 0; trial < 50; ++trial) {
    size_t n = 1 + rng() % 5000;              // varied sizes incl. < 8 (word edge)
    double density = (trial % 5) / 4.0;        // 0% .. 100% nonzero
    size_t gap = 1 + (rng() % 64);
    std::vector<uint8_t> delta(n, 0);
    for (size_t i = 0; i < n; ++i) {
      double r = static_cast<double>(rng()) / UINT32_MAX;
      if (r < density) delta[i] = static_cast<uint8_t>(rng());
    }
    SparseParams p{gap};
    auto got = sparse_encode(delta.data(), n, p);
    auto want = sparse_encode_ref(delta.data(), n, p);
    if (!(got == want)) {
      // Report trial number for triage, then fail the check.
      std::printf("  fuzz trial %d: n=%zu density=%.2f gap=%zu MISMATCH (got %zu, want %zu)\n",
                  trial, n, density, gap, got.size(), want.size());
      CHECK(got == want);
      continue;
    }
    auto dec = sparse_decode(got.data(), got.size(), n);
    CHECK(std::memcmp(dec.data(), delta.data(), n) == 0);
  }
}

static void test_sparse_corruption_throws() {
  std::vector<uint8_t> delta(1024, 0);
  delta[100] = 0xFF;
  delta[101] = 0x01;
  auto enc = sparse_encode(delta.data(), delta.size(), {16});
  // Corrupt run offset to point beyond the buffer.
  enc[4] = 0xFF;
  enc[5] = 0xFF;
  CHECK_THROWS(sparse_decode(enc.data(), enc.size(), delta.size()));
  // Truncated run.
  std::vector<uint8_t> trunc(enc.begin(), enc.begin() + enc.size() - 1);
  CHECK_THROWS(sparse_decode(trunc.data(), trunc.size(), delta.size()));
}

static void test_wordvarint_roundtrip() {
  // Low-magnitude word deltas: varint should shrink 4-byte words.
  std::vector<uint8_t> data(100 * 4, 0);
  std::mt19937 rng(11);
  uint32_t v = 0;
  for (size_t i = 0; i < 100; ++i) {
    v ^= (rng() % 256);  // tiny xor deltas
    std::memcpy(data.data() + i * 4, &v, 4);
  }
  auto enc = wordvarint_encode(data.data(), data.size());
  CHECK_LT(enc.size(), data.size() / 2);
  auto dec = wordvarint_decode(enc.data(), enc.size(), data.size());
  CHECK(std::memcmp(dec.data(), data.data(), data.size()) == 0);
  // tail bytes (n % 4) round-trip too
  std::vector<uint8_t> odd = data;
  odd.push_back(0xAB);
  odd.push_back(0xCD);
  odd.push_back(0xEF);
  auto enc2 = wordvarint_encode(odd.data(), odd.size());
  auto dec2 = wordvarint_decode(enc2.data(), enc2.size(), odd.size());
  CHECK(std::memcmp(dec2.data(), odd.data(), odd.size()) == 0);
}

static void test_wordvarint_worst_case() {
  // Random data: varint expands ~1.25x; decode must still be exact.
  auto data = gen(1000, 77);
  auto enc = wordvarint_encode(data.data(), data.size());
  auto dec = wordvarint_decode(enc.data(), enc.size(), data.size());
  CHECK(std::memcmp(dec.data(), data.data(), data.size()) == 0);
}

static void test_wordvarint_corruption_throws() {
  std::vector<uint8_t> data(64, 0);
  auto enc = wordvarint_encode(data.data(), data.size());
  std::vector<uint8_t> trunc(enc.begin(), enc.begin() + enc.size() - 1);
  CHECK_THROWS(wordvarint_decode(trunc.data(), trunc.size(), data.size()));
  CHECK_THROWS(wordvarint_decode(enc.data(), enc.size() + 4, data.size()));
}

static void test_byte_shuffle_roundtrip() {
  // Test all floating widths (2=bf16/fp16, 4=fp32, 8=fp64) and unaligned tails.
  const size_t sizes[] = {0, 1, 2, 3, 4, 7, 15, 16, 31, 32, 33, 1023, 4099};
  const uint8_t widths[] = {1, 2, 4, 8};
  for (uint8_t w : widths) {
    for (size_t n : sizes) {
      auto data = gen(n, 300 + w * 17 + static_cast<uint32_t>(n));
      auto shuf = byte_shuffle(data.data(), data.size(), w);
      CHECK_EQ(shuf.size(), data.size());
      auto back = byte_unshuffle(shuf.data(), shuf.size(), w);
      CHECK_EQ(back.size(), data.size());
      if (n > 0) CHECK(std::memcmp(back.data(), data.data(), n) == 0);
    }
  }
  // Verify plane grouping for fp32: high byte (plane 3) all zeros stays contiguous.
  const size_t count = 1024;
  std::vector<uint8_t> fp(count * 4, 0);
  for (size_t i = 0; i < count; ++i) {
    fp[i * 4 + 0] = static_cast<uint8_t>(i & 0xFF);
    fp[i * 4 + 1] = static_cast<uint8_t>((i * 3) & 0xFF);
    fp[i * 4 + 2] = static_cast<uint8_t>((i * 7) & 0xFF);
    fp[i * 4 + 3] = 0x00;  // identical exponent+sign plane
  }
  auto sh = byte_shuffle(fp.data(), fp.size(), 4);
  for (size_t i = 0; i < count; ++i) CHECK_EQ(sh[3 * count + i], uint8_t(0));
  auto un = byte_unshuffle(sh.data(), sh.size(), 4);
  CHECK(std::memcmp(un.data(), fp.data(), fp.size()) == 0);
}

int main() {
  int rc = 0;
  rc |= run_suite("test_codec", [] {
    test_zstd_roundtrip();
    test_zstd_compressible();
    test_zstd_decompress_any();
    test_sparse_roundtrip();
    test_sparse_all_zero_and_all_nonzero();
    test_sparse_nonzero_tail();
    test_sparse_fuzz_vs_reference();
    test_wordvarint_roundtrip();
    test_wordvarint_worst_case();
    test_wordvarint_corruption_throws();
    test_byte_shuffle_roundtrip();
    test_sparse_corruption_throws();
  });
  return rc;
}
