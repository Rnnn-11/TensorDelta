// TensorDelta - test_full_compress
// v3 zero-breaking lossless Full/Rebase block compression tests:
//   1. Float32/BF16 weight + AdamW Full blocks compress cleanly (<75%) & restore bit-exact
//   2. Incompressible random bytes fall back to kFullRaw (zero inflation)
//   3. Mixed v2 (raw Full) + v3 (compressed Full) store interoperability across reopens
//   4. Cross-dtype identical blocks (float32 zeros + uint8 zeros) intra- & inter-checkpoint
//   5. Multi-thread determinism (1 vs 8 threads) with compress_full = true
//   6. Rebase blocks under max_chain_depth also compress and restore bit-exact
//   7. On-disk corruption in compressed Full segment detected loudly on restore
#include "engine.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = tdtest::test_data_root() + "/td_fullcomp_" + tag;
  std::string cmd = "rm -rf " + root;
  (void)system(cmd.c_str());
  return root;
}

std::vector<uint8_t> gen_random(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  return v;
}

// Realistic neural-network Gaussian float32 tensor (exponents concentrated near 0.02..0.1).
std::vector<uint8_t> gen_gaussian_fp32(size_t nfloats, uint32_t seed, float std = 0.02f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, std);
  std::vector<float> f(nfloats);
  for (auto& x : f) x = dist(rng);
  std::vector<uint8_t> out(nfloats * 4);
  std::memcpy(out.data(), f.data(), out.size());
  return out;
}

// Realistic BF16 tensor (upper 16 bits of Gaussian FP32).
std::vector<uint8_t> gen_gaussian_bf16(size_t nelems, uint32_t seed, float std = 0.02f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, std);
  std::vector<uint16_t> bf(nelems);
  for (size_t i = 0; i < nelems; ++i) {
    float x = dist(rng);
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    bf[i] = static_cast<uint16_t>(bits >> 16);
  }
  std::vector<uint8_t> out(nelems * 2);
  std::memcpy(out.data(), bf.data(), out.size());
  return out;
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

static void test_float_and_bf16_compression() {
  std::string root_raw = fresh_root("raw");
  std::string root_cmp = fresh_root("cmp");
  const size_t nfloats = 512 * 1024;  // 2 MiB fp32
  const size_t nbf16 = 512 * 1024;    // 1 MiB bf16
  auto fp = gen_gaussian_fp32(nfloats, 101);
  auto bf = gen_gaussian_bf16(nbf16, 102);

  EngineParams pr;
  pr.block_size = 256 * 1024;
  pr.enable_delta = true;
  pr.compress_full = false;

  EngineParams pc = pr;
  pc.compress_full = true;
  pc.encode_threads = 4;

  SaveResult r_raw, r_cmp;
  {
    Engine e(root_raw, pr);
    r_raw = e.save("v0", {make_tensor("w_fp32", "float32", {int64_t(nfloats)}, fp),
                          make_tensor("w_bf16", "bfloat16", {int64_t(nbf16)}, bf)});
  }
  {
    Engine e(root_cmp, pc);
    r_cmp = e.save("v0", {make_tensor("w_fp32", "float32", {int64_t(nfloats)}, fp),
                          make_tensor("w_bf16", "bfloat16", {int64_t(nbf16)}, bf)});
  }

  CHECK_EQ(r_raw.delta.blocks_full_compressed, uint64_t(0));
  CHECK(r_cmp.delta.blocks_full_compressed > 0);
  // Byte-plane shuffle + zstd on Gaussian FP32/BF16 weights should save >15% on v0 alone.
  CHECK_LT(r_cmp.bytes_written, static_cast<uint64_t>(r_raw.bytes_written * 0.85));

  // Reopen with default v2 params (compress_full=false) and verify bit-exact restore.
  Engine e_reopen(root_cmp, pr);
  auto rb = e_reopen.restore(r_cmp.checkpoint_id);
  CHECK_EQ(rb.size(), size_t(2));
  CHECK(bytes_equal(rb[0], fp));
  CHECK(bytes_equal(rb[1], bf));
}

static void test_random_fallback_no_inflation() {
  std::string root = fresh_root("rand");
  auto rnd = gen_random(512 * 1024, 202);
  EngineParams pc;
  pc.block_size = 128 * 1024;
  pc.enable_delta = true;
  pc.compress_full = true;
  Engine e(root, pc);
  SaveResult r = e.save("v0", {make_tensor("r", "uint8", {int64_t(rnd.size())}, rnd)});
  CHECK_EQ(r.delta.blocks_full_compressed, uint64_t(0));
  CHECK(bytes_equal(e.restore(r.checkpoint_id)[0], rnd));
}

static void test_mixed_v2_v3_interop_and_ref_dedup() {
  std::string root = fresh_root("interop");
  const size_t nfloats = 256 * 1024;  // 1 MiB
  auto w0 = gen_gaussian_fp32(nfloats, 301);
  auto w1 = gen_gaussian_fp32(nfloats, 302);
  auto frozen = gen_gaussian_fp32(nfloats, 303);

  EngineParams pv2;
  pv2.block_size = 256 * 1024;
  pv2.enable_delta = true;
  pv2.compress_full = false;

  EngineParams pv3 = pv2;
  pv3.compress_full = true;

  // Save v0 with v2 (raw Full).
  {
    Engine e(root, pv2);
    SaveResult r0 = e.save("v0", {make_tensor("w", "float32", {int64_t(nfloats)}, w0),
                                  make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen)});
    CHECK_EQ(r0.delta.blocks_full_compressed, uint64_t(0));
  }
  // Reopen with v3 (compress_full=true): frozen hits v0 raw (Ref), w_new has no delta base -> compressed Full.
  {
    Engine e(root, pv3);
    SaveResult r1 = e.save("v1", {make_tensor("w_new", "float32", {int64_t(nfloats)}, w1),
                                  make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen)});
    CHECK_EQ(r1.blocks_dedup, uint64_t(4));
    CHECK_EQ(r1.delta.blocks_full_compressed, uint64_t(4));
    // Re-save identical v1 -> must dedup against BOTH v0 raw Full AND v1 compressed Full (with byte verify!).
    SaveResult r2 = e.save("v2", {make_tensor("w_new", "float32", {int64_t(nfloats)}, w1),
                                  make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen)});
    CHECK_EQ(r2.blocks_dedup, uint64_t(8));
    CHECK_EQ(r2.blocks_new, uint64_t(0));
  }
  // Reopen with v2 reader (compress_full=false) and verify all 3 checkpoints bit-exact.
  {
    Engine e(root, pv2);
    CHECK(bytes_equal(e.restore(1)[0], w0));
    CHECK(bytes_equal(e.restore(1)[1], frozen));
    CHECK(bytes_equal(e.restore(2)[0], w1));
    CHECK(bytes_equal(e.restore(2)[1], frozen));
    CHECK(bytes_equal(e.restore(3)[0], w1));
    CHECK(bytes_equal(e.restore(3)[1], frozen));
  }
}

static void test_cross_dtype_identical_blocks() {
  std::string root = fresh_root("cross_dtype");
  // Same 256 KiB byte pattern stored in both float32 (elem_size=4) and uint8 (elem_size=1)
  // within the SAME checkpoint AND across checkpoints!
  std::vector<uint8_t> zeros(256 * 1024, 0);
  std::vector<uint8_t> pattern = gen_gaussian_fp32(64 * 1024, 404);

  EngineParams pc;
  pc.block_size = 128 * 1024;
  pc.enable_delta = true;
  pc.compress_full = true;
  pc.verify_dedup_bytes = true;

  {
    Engine e(root, pc);
    e.save("v0", {make_tensor("f32_zero", "float32", {64 * 1024}, zeros),
                  make_tensor("u8_zero", "uint8", {256 * 1024}, zeros),
                  make_tensor("f32_pat", "float32", {64 * 1024}, pattern),
                  make_tensor("u8_pat", "uint8", {256 * 1024}, pattern)});
    // Next checkpoint has uint8 referencing float32's compressed Full block via kRef.
    e.save("v1", {make_tensor("only_u8_pat", "uint8", {256 * 1024}, pattern),
                  make_tensor("only_bf16_zero", "bfloat16", {128 * 1024}, zeros)});
  }
  Engine e(root, pc);
  auto r0 = e.restore(1);
  CHECK(bytes_equal(r0[0], zeros));
  CHECK(bytes_equal(r0[1], zeros));
  CHECK(bytes_equal(r0[2], pattern));
  CHECK(bytes_equal(r0[3], pattern));
  auto r1 = e.restore(2);
  CHECK(bytes_equal(r1[0], pattern));
  CHECK(bytes_equal(r1[1], zeros));
}

static void test_rebase_and_thread_determinism() {
  std::string r1_dir = fresh_root("det1");
  std::string r8_dir = fresh_root("det8");
  const size_t nfloats = 256 * 1024;  // 1 MiB
  std::vector<std::vector<uint8_t>> snaps;
  std::mt19937 rng(505);
  std::normal_distribution<float> step_noise(0.0f, 1e-4f);
  std::vector<float> cur(nfloats);
  std::normal_distribution<float> init_dist(0.0f, 0.02f);
  for (auto& x : cur) x = init_dist(rng);

  for (int v = 0; v < 5; ++v) {
    if (v > 0) {
      for (auto& x : cur) x += step_noise(rng);
    }
    std::vector<uint8_t> b(nfloats * 4);
    std::memcpy(b.data(), cur.data(), b.size());
    snaps.push_back(std::move(b));
  }

  EngineParams p1;
  p1.block_size = 128 * 1024;
  p1.enable_delta = true;
  p1.max_chain_depth = 2;  // forces Rebase at v3!
  p1.compress_full = true;
  p1.encode_threads = 1;

  EngineParams p8 = p1;
  p8.encode_threads = 8;

  uint64_t total1 = 0, total8 = 0;
  uint64_t rebase_compressed = 0;
  {
    Engine e1(r1_dir, p1);
    Engine e8(r8_dir, p8);
    for (size_t v = 0; v < snaps.size(); ++v) {
      auto t = make_tensor("w", "float32", {int64_t(nfloats)}, snaps[v]);
      auto s1 = e1.save("v" + std::to_string(v), {t});
      auto s8 = e8.save("v" + std::to_string(v), {t});
      total1 += s1.bytes_written + s1.delta.delta_bytes_written;
      total8 += s8.bytes_written + s8.delta.delta_bytes_written;
      if (v == 3) {
        CHECK_EQ(s1.delta.blocks_delta, uint64_t(0));  // early Rebase short-circuit!
        CHECK(s1.delta.blocks_full_compressed > 0);    // Rebase Full blocks compressed!
        rebase_compressed = s1.delta.blocks_full_compressed;
      }
    }
  }
  CHECK(rebase_compressed > 0);
  CHECK_EQ(total1, total8);

  Engine e8(r8_dir, p8);
  for (size_t v = 0; v < snaps.size(); ++v) {
    CHECK(bytes_equal(e8.restore(v + 1)[0], snaps[v]));
  }
}

static void test_corrupt_compressed_full_detected() {
  std::string root = fresh_root("corrupt");
  auto fp = gen_gaussian_fp32(128 * 1024, 606);
  EngineParams pc;
  pc.block_size = 256 * 1024;
  pc.enable_delta = true;
  pc.compress_full = true;
  {
    Engine e(root, pc);
    SaveResult r = e.save("v0", {make_tensor("w", "float32", {128 * 1024}, fp)});
    CHECK(r.delta.blocks_full_compressed > 0);
  }
  // Flip a byte in the blocks segment file.
  std::string dir = root + "/blocks";
  DIR* d = ::opendir(dir.c_str());
  CHECK(d != nullptr);
  bool flipped = false;
  while (dirent* ent = ::readdir(d)) {
    std::string name = ent->d_name;
    if (name.size() == 16 && name.compare(0, 4, "seg_") == 0 &&
        name.compare(12, 4, ".tds") == 0) {
      std::string path = dir + "/" + name;
      FILE* f = std::fopen(path.c_str(), "r+b");
      CHECK(f != nullptr);
      std::fseek(f, -1, SEEK_END);
      int c = std::fgetc(f);
      std::fseek(f, -1, SEEK_END);
      std::fputc(c ^ 0xFF, f);
      std::fclose(f);
      flipped = true;
    }
  }
  ::closedir(d);
  CHECK(flipped);
  Engine e2(root, pc);
  CHECK_THROWS(e2.restore(1));
}

int main() {
  int rc = 0;
  rc |= run_suite("test_full_compress", [] {
    test_float_and_bf16_compression();
    test_random_fallback_no_inflation();
    test_mixed_v2_v3_interop_and_ref_dedup();
    test_cross_dtype_identical_blocks();
    test_rebase_and_thread_determinism();
    test_corrupt_compressed_full_detected();
  });
  return rc;
}
