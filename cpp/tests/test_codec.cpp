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

int main() {
  int rc = 0;
  rc |= run_suite("test_codec", [] {
    test_zstd_roundtrip();
    test_zstd_compressible();
    test_zstd_decompress_any();
    test_sparse_roundtrip();
    test_sparse_all_zero_and_all_nonzero();
    test_sparse_corruption_throws();
  });
  return rc;
}
