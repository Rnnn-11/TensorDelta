#include "delta.hpp"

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

// Apply a decision's payload: decode and XOR with base.
static std::vector<uint8_t> apply(const DeltaDecision& d, const std::vector<uint8_t>& A) {
  if (d.strategy == DeltaStrategy::kFull) return A;  // caller treats as full block
  return decode_delta(d.strategy, A.data(), A.size(), d.encoded.data(), d.encoded.size());
}

static void test_few_bytes_changed_uses_sparse() {
  auto A = gen(1 << 20, 1);
  auto B = A;
  B[1000] ^= 0xFF;
  B[500000] ^= 0x0F;
  DeltaDecision d = encode_delta(A.data(), B.data(), A.size(), {});
  CHECK_EQ(d.strategy, DeltaStrategy::kSparse);
  CHECK_LT(d.encoded_size, size_t(1000));
  auto B2 = apply(d, A);
  CHECK(std::memcmp(B2.data(), B.data(), B.size()) == 0);
}

static void test_few_float_changes() {
  // Realistic SGD step: many float32 values bump by small amounts.
  size_t nfloats = 256 * 1024;
  std::vector<float> a(nfloats), b(nfloats);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < nfloats; ++i) a[i] = dist(rng);
  b = a;
  for (size_t i = 0; i < nfloats; ++i) b[i] += 0.001f * dist(rng);  // small lr step
  const uint8_t* A = reinterpret_cast<const uint8_t*>(a.data());
  const uint8_t* B = reinterpret_cast<const uint8_t*>(b.data());
  size_t n = nfloats * 4;
  DeltaDecision d = encode_delta(A, B, n, {});
  // Whatever the choice, roundtrip must be exact, and choice should beat full.
  CHECK_LT(d.encoded_size, n);
  auto B2 = apply(d, std::vector<uint8_t>(A, A + n));
  CHECK(std::memcmp(B2.data(), B, n) == 0);
}

static void test_dense_random_data_falls_back_to_full() {
  auto A = gen(1 << 18, 11);
  auto B = gen(1 << 18, 12);  // independent random: XOR is incompressible
  DeltaDecision d = encode_delta(A.data(), B.data(), A.size(), {});
  CHECK_EQ(d.strategy, DeltaStrategy::kFull);
  CHECK_EQ(d.encoded_size, A.size());
}

static void test_compressible_delta_uses_zstd() {
  // Systematic delta: XOR pattern that zstd likes, sparse hates.
  std::vector<uint8_t> A(1 << 18, 0x00);
  std::vector<uint8_t> B(1 << 18, 0xFF);  // delta = all 0xFF -> sparse encodes one big run
  // Use a repeating non-sparse pattern instead: delta alternates 0xFF00.
  for (size_t i = 0; i < B.size(); i += 2) B[i] = 0xFF;  // delta = FF 00 FF 00 ...
  DeltaDecision d = encode_delta(A.data(), B.data(), A.size(), {});
  CHECK(d.strategy == DeltaStrategy::kZstd || d.strategy == DeltaStrategy::kSparse ||
        d.strategy == DeltaStrategy::kSparseZstd);
  CHECK_LT(d.encoded_size, A.size() / 10);
  auto B2 = apply(d, A);
  CHECK(std::memcmp(B2.data(), B.data(), B.size()) == 0);
}

static void test_identical_zero_delta() {
  // A == B used to be rejected (dedup's job), but blocks whose previous
  // version is delta-encoded cannot be Ref'd, so a zero-XOR delta is the
  // correct representation: tiny sparse payload, exact roundtrip.
  auto A = gen(1024, 21);
  DeltaDecision d = encode_delta(A.data(), A.data(), A.size(), {});
  CHECK_EQ(d.strategy, DeltaStrategy::kSparse);
  CHECK_LT(d.encoded_size, size_t(32));
  CHECK_EQ(d.nonzero_bytes, uint64_t(0));
  auto B = decode_delta(d.strategy, A.data(), A.size(), d.encoded.data(), d.encoded.size());
  CHECK(std::memcmp(B.data(), A.data(), A.size()) == 0);
}

static void test_min_gain_gate() {
  auto A = gen(4096, 31);
  auto B = A;
  B[10] ^= 0x01;  // 1-byte change: sparse encodes to ~17 bytes (>99% smaller)

  // Default gain: tiny payload wins.
  DeltaDecision d0 = encode_delta(A.data(), B.data(), A.size(), {});
  CHECK_EQ(d0.strategy, DeltaStrategy::kSparse);

  // min_gain = 1.0 (>100% reduction) is impossible -> forced full.
  DeltaParams p1;
  p1.min_gain = 1.0;
  DeltaDecision d1 = encode_delta(A.data(), B.data(), A.size(), p1);
  CHECK_EQ(d1.strategy, DeltaStrategy::kFull);
}

static void test_strategy_names() {
  CHECK_EQ(std::string(delta_strategy_name(DeltaStrategy::kFull)), std::string("full"));
  CHECK_EQ(std::string(delta_strategy_name(DeltaStrategy::kSparseZstd)),
           std::string("xor+sparse+zstd"));
}

static void test_predict_mode() {
  // Predict mode gates candidates via a sampled nonzero ratio. On clear-cut
  // data it must pick the same strategy as exhaustive mode; either way the
  // roundtrip must stay exact.
  // (a) sparse-friendly: 1-byte change
  {
    auto A = gen(1 << 16, 61);
    auto B = A;
    B[500] ^= 0xFF;
    DeltaDecision d0 = encode_delta(A.data(), B.data(), A.size(), {});
    DeltaDecision d1 = encode_delta(A.data(), B.data(), A.size(), {3, 0.02, 16, 0, 0, true});
    CHECK_EQ(d0.strategy, d1.strategy);
    auto B1 = decode_delta(d1.strategy, A.data(), A.size(), d1.encoded.data(), d1.encoded.size());
    CHECK(std::memcmp(B1.data(), B.data(), B.size()) == 0);
  }
  // (b) dense random delta: predict skips sparse family, falls back to full
  {
    auto A = gen(1 << 16, 62);
    auto B = gen(1 << 16, 63);
    DeltaParams dp;
    dp.predict = true;
    DeltaDecision d = encode_delta(A.data(), B.data(), A.size(), dp);
    CHECK_EQ(d.strategy, DeltaStrategy::kFull);
  }
  // (c) predict saves encode time on dense data (gate skips sparse family)
  {
    auto A = gen(1 << 18, 64);
    auto B = gen(1 << 18, 65);
    DeltaDecision d0 = encode_delta(A.data(), B.data(), A.size(), {});
    DeltaParams dp;
    dp.predict = true;
    DeltaDecision d1 = encode_delta(A.data(), B.data(), A.size(), dp);
    CHECK_LT(d1.encode_ms, d0.encode_ms);
  }
}

static void test_joint_weights() {
  // With a huge cpu_weight, the zero-encode-cost kFull must win even over
  // strategies with much smaller payloads.
  auto A = gen(1 << 16, 71);
  auto B = A;
  B[100] ^= 0xFF;  // sparse would encode to ~20 bytes
  DeltaParams dp;
  dp.cpu_weight = 1e9;  // any nonzero encode time dwarfs the size term
  DeltaDecision d = encode_delta(A.data(), B.data(), A.size(), dp);
  CHECK_EQ(d.strategy, DeltaStrategy::kFull);

  // Default weights keep pure-size behavior.
  DeltaDecision d0 = encode_delta(A.data(), B.data(), A.size(), {});
  CHECK_EQ(d0.strategy, DeltaStrategy::kSparse);
}

int main() {
  int rc = 0;
  rc |= run_suite("test_delta", [] {
    test_few_bytes_changed_uses_sparse();
    test_few_float_changes();
    test_dense_random_data_falls_back_to_full();
    test_compressible_delta_uses_zstd();
    test_identical_zero_delta();
    test_min_gain_gate();
    test_strategy_names();
    test_predict_mode();
    test_joint_weights();
  });
  return rc;
}
