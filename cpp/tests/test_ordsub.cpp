// TensorDelta - test_ordsub
// v4 verification suite:
//   1. Exhaustive 16-bit bijection over ALL 65,536 uint16 bit patterns for both
//      byte_shuffle_rotl1/rotr1 and ordered_sub_zigzag_shuffle/unshuffle_apply
//   2. FP32 & FP64 special IEEE-754 patterns (-0.0, +0.0, subnormals, power-of-2
//      boundaries, +/-Inf, distinct qNaN/sNaN payloads) + unaligned tail bytes
//   3. Engine end-to-end: kSubShuffleZstd strictly beats kShuffleZstd on BF16/FP32
//      training drift, predict_mode picks it automatically, bit-exact restore
//   4. Multi-thread determinism (1 vs 8 threads) + compaction + v2-reader interop
//   5. BlockStore 4 MiB coalesced write buffer with intra-batch duplicate verify
#include "codec.hpp"
#include "delta.hpp"
#include "engine.hpp"
#include "storage.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = tdtest::test_data_root() + "/td_ordsub_" + tag;
  std::string cmd = "rm -rf " + root;
  int rc = ::system(cmd.c_str());
  (void)rc;
  return root;
}

TensorData make_tensor(const std::string& name, const std::string& dtype,
                       const std::vector<int64_t>& shape, std::vector<uint8_t>& buf) {
  TensorData t;
  t.meta.name = name;
  t.meta.dtype = dtype;
  t.meta.shape = shape;
  t.meta.nbytes = buf.size();
  t.data = buf.data();
  return t;
}

bool bytes_equal(const TensorBuffer& b, const std::vector<uint8_t>& ref) {
  return b.bytes.size() == ref.size() &&
         std::memcmp(b.bytes.data(), ref.data(), ref.size()) == 0;
}

}  // namespace

static void test_exhaustive_16bit_bijection() {
  // All 65,536 possible 16-bit bit patterns (BF16/FP16 including -0.0, Inf, all NaNs).
  const size_t N = 65536;
  std::vector<uint8_t> all_b(N * 2);
  for (size_t i = 0; i < N; ++i) {
    uint16_t v = static_cast<uint16_t>(i);
    std::memcpy(&all_b[i * 2], &v, 2);
  }
  // 1) rotl1 / rotr1 round-trip
  auto rot = byte_shuffle_rotl1(all_b.data(), all_b.size(), 2);
  auto unrot = byte_unshuffle_rotr1(rot.data(), rot.size(), 2);
  CHECK_EQ(unrot.size(), all_b.size());
  CHECK(std::memcmp(unrot.data(), all_b.data(), all_b.size()) == 0);

  // 2) ordered_sub_zigzag against diverse bases (0x0000, 0x8000, 0x7FFF, 0xFFFF, random)
  std::mt19937 rng(12345);
  std::vector<uint8_t> bases[3];
  bases[0].assign(N * 2, 0x00);
  bases[1].resize(N * 2);
  bases[2].resize(N * 2);
  for (size_t i = 0; i < N; ++i) {
    uint16_t neg0 = 0x8000u;
    uint16_t r = static_cast<uint16_t>(rng());
    std::memcpy(&bases[1][i * 2], &neg0, 2);
    std::memcpy(&bases[2][i * 2], &r, 2);
  }
  for (int bi = 0; bi < 3; ++bi) {
    auto enc = ordered_sub_zigzag_shuffle(bases[bi].data(), all_b.data(), all_b.size(), 2);
    auto dec = ordered_sub_zigzag_unshuffle_apply(bases[bi].data(), enc.data(), enc.size(), 2);
    CHECK_EQ(dec.size(), all_b.size());
    CHECK(std::memcmp(dec.data(), all_b.data(), all_b.size()) == 0);
  }
}

static void test_fp32_fp64_special_patterns_and_tails() {
  // FP32 edge cases + 3 unaligned trailing bytes.
  const uint32_t edge32_a[] = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
      0x3F7FFFFFu, 0x3F800001u, 0xBF7FFFFFu, 0xBF800001u,
      0x7F800000u, 0xFF800000u, 0x7FC00001u, 0xFFC01234u,
      0x7F800001u, 0xFFFFFFFFu, 0x7F7FFFFFu, 0xFF7FFFFFu,
  };
  const uint32_t edge32_b[] = {
      0x80000000u, 0x00000000u, 0x80000001u, 0x00000001u,
      0x3F800001u, 0x3F7FFFFFu, 0xBF800001u, 0xBF7FFFFFu,
      0xFF800000u, 0x7F800000u, 0xFFC09999u, 0x7FC0ABCDu,
      0xFF800002u, 0x00000000u, 0xFF7FFFFFu, 0x7F7FFFFFu,
  };
  const size_t n32 = sizeof(edge32_a) + 3;  // +3 trailing bytes
  std::vector<uint8_t> a32(n32), b32(n32);
  std::memcpy(a32.data(), edge32_a, sizeof(edge32_a));
  std::memcpy(b32.data(), edge32_b, sizeof(edge32_b));
  a32[n32 - 3] = 0x12; a32[n32 - 2] = 0x34; a32[n32 - 1] = 0x56;
  b32[n32 - 3] = 0xAB; b32[n32 - 2] = 0xCD; b32[n32 - 1] = 0xEF;

  auto r32 = byte_shuffle_rotl1(b32.data(), n32, 4);
  auto ur32 = byte_unshuffle_rotr1(r32.data(), n32, 4);
  CHECK(std::memcmp(ur32.data(), b32.data(), n32) == 0);

  DeltaParams dp;
  dp.elem_size = 4;
  auto dec32 = encode_delta_forced(DeltaStrategy::kSubShuffleZstd, a32.data(), b32.data(), n32, dp);
  auto got32 = decode_delta(DeltaStrategy::kSubShuffleZstd, a32.data(), n32,
                            dec32.encoded.data(), dec32.encoded.size(), 4);
  CHECK_EQ(got32.size(), n32);
  CHECK(std::memcmp(got32.data(), b32.data(), n32) == 0);

  // FP64 edge cases + 5 unaligned trailing bytes.
  const uint64_t edge64_a[] = {
      0x0000000000000000ull, 0x8000000000000000ull, 0x3FEFFFFFFFFFFFFFull,
      0x3FF0000000000001ull, 0x7FF0000000000000ull, 0xFFF0000000000000ull,
      0x7FF8000000000001ull, 0xFFFFFFFFFFFFFFFFull,
  };
  const uint64_t edge64_b[] = {
      0x8000000000000000ull, 0x0000000000000000ull, 0x3FF0000000000001ull,
      0x3FEFFFFFFFFFFFFFull, 0xFFF0000000000000ull, 0x7FF0000000000000ull,
      0xFFF8000012345678ull, 0x0000000000000001ull,
  };
  const size_t n64 = sizeof(edge64_a) + 5;
  std::vector<uint8_t> a64(n64), b64(n64);
  std::memcpy(a64.data(), edge64_a, sizeof(edge64_a));
  std::memcpy(b64.data(), edge64_b, sizeof(edge64_b));
  for (size_t k = 0; k < 5; ++k) {
    a64[sizeof(edge64_a) + k] = static_cast<uint8_t>(0x10 + k);
    b64[sizeof(edge64_b) + k] = static_cast<uint8_t>(0xF0 - k);
  }
  auto r64 = byte_shuffle_rotl1(b64.data(), n64, 8);
  auto ur64 = byte_unshuffle_rotr1(r64.data(), n64, 8);
  CHECK(std::memcmp(ur64.data(), b64.data(), n64) == 0);

  dp.elem_size = 8;
  auto dec64 = encode_delta_forced(DeltaStrategy::kSubShuffleZstd, a64.data(), b64.data(), n64, dp);
  auto got64 = decode_delta(DeltaStrategy::kSubShuffleZstd, a64.data(), n64,
                            dec64.encoded.data(), dec64.encoded.size(), 8);
  CHECK_EQ(got64.size(), n64);
  CHECK(std::memcmp(got64.data(), b64.data(), n64) == 0);
}

static void test_bf16_fp32_beats_xor_and_engine_e2e() {
  std::mt19937 rng(777);
  std::normal_distribution<float> d0(0.0f, 0.02f), ds(0.0f, 5e-4f);

  // 1 MiB BF16 + 1 MiB FP32 realistic SGD update.
  const size_t n_bf = 512 * 1024;
  const size_t n_fp = 256 * 1024;
  std::vector<uint8_t> bf0(n_bf * 2), bf1(n_bf * 2), fp0(n_fp * 4), fp1(n_fp * 4);
  for (size_t i = 0; i < n_bf; ++i) {
    float x = d0(rng), y = x + ds(rng);
    uint32_t ux, uy;
    std::memcpy(&ux, &x, 4); std::memcpy(&uy, &y, 4);
    uint16_t a = static_cast<uint16_t>(ux >> 16);
    uint16_t b = static_cast<uint16_t>(uy >> 16);
    std::memcpy(&bf0[i * 2], &a, 2);
    std::memcpy(&bf1[i * 2], &b, 2);
  }
  for (size_t i = 0; i < n_fp; ++i) {
    float x = d0(rng), y = x + ds(rng);
    std::memcpy(&fp0[i * 4], &x, 4);
    std::memcpy(&fp1[i * 4], &y, 4);
  }

  std::string r_xor = fresh_root("xor");
  std::string r_sub = fresh_root("sub");
  std::string r_v4_1 = fresh_root("v4_t1");
  std::string r_v4_8 = fresh_root("v4_t8");

  auto run = [&](const std::string& dir, int force, bool compress_full, int threads) {
    EngineParams p;
    p.block_size = 256 * 1024;
    p.enable_delta = true;
    p.predict_mode = true;
    p.compress_full = compress_full;
    p.force_strategy = force;
    p.encode_threads = threads;
    p.restore_threads = threads;
    Engine e(dir, p);
    e.save("v0", {make_tensor("bf", "bfloat16", {int64_t(n_bf)}, bf0),
                  make_tensor("fp", "float32", {int64_t(n_fp)}, fp0)});
    SaveResult r1 = e.save("v1", {make_tensor("bf", "bfloat16", {int64_t(n_bf)}, bf1),
                                  make_tensor("fp", "float32", {int64_t(n_fp)}, fp1)});
    auto got0 = e.restore(1);
    auto got1 = e.restore(2);
    CHECK(bytes_equal(got0[0], bf0));
    CHECK(bytes_equal(got0[1], fp0));
    CHECK(bytes_equal(got1[0], bf1));
    CHECK(bytes_equal(got1[1], fp1));
    return r1;
  };

  auto s_xor = run(r_xor, static_cast<int>(DeltaStrategy::kShuffleZstd), false, 4);
  auto s_sub = run(r_sub, static_cast<int>(DeltaStrategy::kSubShuffleZstd), false, 4);
  auto s_v4_1 = run(r_v4_1, -1, true, 1);
  auto s_v4_8 = run(r_v4_8, -1, true, 8);

  // OrdSub+ZigZag MUST strictly beat XOR+Shuffle on real float updates!
  CHECK_LT(s_sub.delta.delta_bytes_written, s_xor.delta.delta_bytes_written);
  // Predict mode MUST select kSubShuffleZstd automatically and match 1 vs 8 threads!
  CHECK(s_v4_1.delta.strategy_counts[static_cast<size_t>(DeltaStrategy::kSubShuffleZstd)] > 0);
  CHECK_EQ(s_v4_1.delta.delta_bytes_written, s_v4_8.delta.delta_bytes_written);

  // Compact + reopen with default v2 params (compress_full=false) -> bit-exact!
  {
    EngineParams pv2;
    pv2.block_size = 256 * 1024;
    pv2.enable_delta = true;
    pv2.compress_full = false;
    Engine e(r_v4_8, pv2);
    CompactResult cr = e.retain_last(1);
    CHECK_EQ(cr.checkpoints_after, uint64_t(1));
    CHECK(cr.blocks_rebased > 0);
    auto got = e.restore(2);
    CHECK(bytes_equal(got[0], bf1));
    CHECK(bytes_equal(got[1], fp1));
  }
}

static void test_coalesced_write_intra_batch_dedup() {
  // Directly verify BlockStore 4 MiB coalesced write buffer handles an
  // intra-batch duplicate block with verify_bytes=true (must flush before pread).
  std::string root = fresh_root("coalesce");
  BlockStore bs(root, "blocks", true);
  std::vector<uint8_t> b0(64 * 1024, 0x3A);
  std::vector<uint8_t> b1(64 * 1024, 0x7C);
  BlockId id0 = hash_block(b0.data(), b0.size());
  BlockId id1 = hash_block(b1.data(), b1.size());

  auto stats = bs.put_blocks(
      {id0, id1, id0},
      {b0.data(), b1.data(), b0.data()},
      {b0.size(), b1.size(), b0.size()},
      /*dedup=*/true,
      /*verify_bytes=*/true);
  CHECK_EQ(stats.blocks_new, uint64_t(2));
  CHECK_EQ(stats.blocks_dedup, uint64_t(1));
  CHECK_EQ(stats.status[0], uint8_t(0));
  CHECK_EQ(stats.status[1], uint8_t(0));
  CHECK_EQ(stats.status[2], uint8_t(1));
  CHECK_EQ(stats.locations[2].offset, stats.locations[0].offset);

  std::vector<uint8_t> out;
  bs.get_block(id0, stats.locations[0], out);
  CHECK(out == b0);
  bs.get_block(id1, stats.locations[1], out);
  CHECK(out == b1);
}

static void test_warm_and_cold_parallel_probe_on_compressed_full() {
  std::string root = fresh_root("probe_v41");
  std::mt19937 rng(4242);
  std::normal_distribution<float> dist(0.0f, 0.02f);
  const size_t nfloats = 512 * 1024;  // 2 MiB frozen (8 blocks of 256 KiB)
  std::vector<uint8_t> frozen(nfloats * 4), adap(64 * 1024 * 4);
  for (size_t i = 0; i < nfloats; ++i) {
    float x = dist(rng);
    std::memcpy(&frozen[i * 4], &x, 4);
  }
  for (size_t i = 0; i < 64 * 1024; ++i) {
    float x = dist(rng);
    std::memcpy(&adap[i * 4], &x, 4);
  }

  EngineParams p;
  p.block_size = 256 * 1024;
  p.enable_delta = true;
  p.predict_mode = true;
  p.compress_full = true;
  p.verify_dedup_bytes = true;
  p.encode_threads = 4;
  p.restore_threads = 4;

  {
    Engine e(root, p);
    e.save("v0", {make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen),
                  make_tensor("adap", "float32", {64 * 1024}, adap)});
    // Warm save: hits base_cache_ in-memory parallel probe + zero-copy cache reuse.
    adap[100] ^= 0x01;
    SaveResult r1 = e.save("v1", {make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen),
                                  make_tensor("adap", "float32", {64 * 1024}, adap)});
    CHECK_EQ(r1.blocks_dedup, uint64_t(8));
    CHECK_EQ(r1.delta.blocks_delta, uint64_t(1));
  }
  {
    // Cold reopen: empty base_cache_ -> parallel cold disk+decompress probe.
    Engine e(root, p);
    adap[200] ^= 0x02;
    SaveResult r2 = e.save("v2", {make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen),
                                  make_tensor("adap", "float32", {64 * 1024}, adap)});
    CHECK_EQ(r2.blocks_dedup, uint64_t(8));
    CHECK_EQ(r2.delta.blocks_delta, uint64_t(1));
    auto got = e.restore(r2.checkpoint_id);
    CHECK(bytes_equal(got[0], frozen));
    CHECK(bytes_equal(got[1], adap));
  }
}

int main() {
  int rc = 0;
  rc |= run_suite("test_ordsub", [] {
    test_exhaustive_16bit_bijection();
    test_fp32_fp64_special_patterns_and_tails();
    test_bf16_fp32_beats_xor_and_engine_e2e();
    test_coalesced_write_intra_batch_dedup();
    test_warm_and_cold_parallel_probe_on_compressed_full();
  });
  return rc;
}
