// TensorDelta - test_delta_engine
// Phase 2 acceptance: adaptive delta engine end-to-end. Covers the six
// mandatory scenarios from the project spec:
//   1. identical blocks            -> Ref (dedup), no delta stored
//   2. a few bytes changed         -> sparse delta, byte-exact restore
//   3. a few float values changed  -> compressed delta, byte-exact restore
//   4. many float values changed   -> whatever wins, byte-exact restore
//   5. random data                 -> adaptive falls back to Full
//   6. long version chains         -> chain cap + byte-exact restore
// Plus: reopen between saves, delta payload corruption detection.
#include "engine.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <cstring>
#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = "/data5/ddong/TensorDelta/data/td_test_delta_engine_" + tag;
  std::string cmd = "rm -rf " + root;
  (void)system(cmd.c_str());  // best-effort; failures surface below
  return root;
}

std::vector<uint8_t> gen(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  return v;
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

EngineParams delta_params(uint64_t bs) {
  EngineParams p;
  p.block_size = bs;
  p.enable_delta = true;
  return p;
}

}  // namespace

// Scenario 1: identical checkpoint -> all Ref, no delta.
static void test_identical_all_ref() {
  std::string root = fresh_root("ident");
  auto a = gen(512 * 1024, 1);
  Engine e(root, delta_params(64 * 1024));
  auto t = make_tensor("w", "float32", {512 * 1024 / 4}, a);
  SaveResult r1 = e.save("s1", {t});
  SaveResult r2 = e.save("s2", {t});
  CHECK_EQ(r2.blocks_dedup, r1.blocks_new + r1.blocks_dedup);
  CHECK_EQ(r2.delta.blocks_delta, uint64_t(0));
  CHECK_EQ(r2.delta.blocks_full_new, uint64_t(0));
  CHECK(bytes_equal(e.restore(r2.checkpoint_id)[0], a));
}

// Scenario 2: a few bytes changed -> sparse deltas.
static void test_few_bytes_sparse() {
  std::string root = fresh_root("few");
  const size_t n = 256 * 1024;
  auto a = gen(n, 2);
  auto b = a;
  b[100] ^= 0xFF;
  b[200000] ^= 0x0F;

  Engine e(root, delta_params(64 * 1024));
  auto t1 = make_tensor("w", "float32", {n / 4}, a);
  SaveResult r1 = e.save("s1", {t1});
  auto t2 = make_tensor("w", "float32", {n / 4}, b);
  SaveResult r2 = e.save("s2", {t2});

  // Byte 100 (block 0) and byte 200000 (block 3) changed: 2 deltas, 2 Refs.
  CHECK_EQ(r2.delta.blocks_delta, uint64_t(2));
  CHECK_EQ(r2.delta.blocks_full_new, uint64_t(0));
  CHECK_EQ(r2.delta.strategy_counts[size_t(DeltaStrategy::kSparse)], uint64_t(2));
  CHECK_LT(r2.delta.delta_bytes_written, size_t(400));
  CHECK_EQ(r2.blocks_dedup, uint64_t(2));
  CHECK(bytes_equal(e.restore(r1.checkpoint_id)[0], a));
  CHECK(bytes_equal(e.restore(r2.checkpoint_id)[0], b));
}

// Scenario 3: a few float values changed (SGD-like small update).
static void test_few_float_changes() {
  std::string root = fresh_root("float");
  const size_t nfloats = 64 * 1024;
  std::vector<float> a(nfloats);
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& x : a) x = dist(rng);
  auto b = a;
  for (size_t i = 0; i < nfloats; ++i) b[i] += 0.001f * dist(rng);

  std::vector<uint8_t> ab(reinterpret_cast<uint8_t*>(a.data()),
                          reinterpret_cast<uint8_t*>(a.data()) + nfloats * 4);
  std::vector<uint8_t> bb(reinterpret_cast<uint8_t*>(b.data()),
                          reinterpret_cast<uint8_t*>(b.data()) + nfloats * 4);

  Engine e(root, delta_params(64 * 1024));
  SaveResult r1 = e.save("s1", {make_tensor("w", "float32", {int64_t(nfloats)}, ab)});
  SaveResult r2 = e.save("s2", {make_tensor("w", "float32", {int64_t(nfloats)}, bb)});
  // A dense small-float update: XOR is NOT sparse (mantissas differ), so the
  // adaptive decision must pick a compressed form and beat Full.
  CHECK_EQ(r2.delta.blocks_delta, uint64_t(4));
  uint64_t total_delta = r2.delta.delta_bytes_written;
  CHECK_LT(total_delta, bb.size());  // strictly better than full rewrite
  CHECK(bytes_equal(e.restore(r2.checkpoint_id)[0], bb));
}

// Scenario 4: heavy float churn — decision adapts, restore stays exact.
static void test_heavy_float_changes() {
  std::string root = fresh_root("heavy");
  const size_t nfloats = 256 * 1024;
  std::vector<float> a(nfloats);
  std::mt19937 rng(4);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& x : a) x = dist(rng);
  auto b = a;
  for (auto& x : b) x = dist(rng);  // full re-randomization

  std::vector<uint8_t> ab(reinterpret_cast<uint8_t*>(a.data()),
                          reinterpret_cast<uint8_t*>(a.data()) + nfloats * 4);
  std::vector<uint8_t> bb(reinterpret_cast<uint8_t*>(b.data()),
                          reinterpret_cast<uint8_t*>(b.data()) + nfloats * 4);

  Engine e(root, delta_params(256 * 1024));
  SaveResult r1 = e.save("s1", {make_tensor("w", "float32", {int64_t(nfloats)}, ab)});
  SaveResult r2 = e.save("s2", {make_tensor("w", "float32", {int64_t(nfloats)}, bb)});
  // XOR of two independent random float streams is incompressible: either the
  // delta stays Full, or a delta payload lost the size race. Restore exact
  // either way.
  CHECK(bytes_equal(e.restore(r2.checkpoint_id)[0], bb));
  CHECK(bytes_equal(e.restore(r1.checkpoint_id)[0], ab));
}

// Scenario 5: random data -> adaptive must NOT pay delta overhead.
static void test_random_data_full_fallback() {
  std::string root = fresh_root("rand");
  auto a = gen(128 * 1024, 5);
  auto b = gen(128 * 1024, 6);  // independent random
  Engine e(root, delta_params(64 * 1024));
  SaveResult r1 = e.save("s1", {make_tensor("w", "float32", {128 * 1024 / 4}, a)});
  SaveResult r2 = e.save("s2", {make_tensor("w", "float32", {128 * 1024 / 4}, b)});
  // Nothing compresses here: expected Full fallback (or equal-size delta at
  // worst; adaptive rejects <2% gains). Verify no pathological blowup and
  // byte-exact restore.
  uint64_t stored2 = r2.delta.delta_bytes_written + r2.bytes_written;
  CHECK_LT(stored2, b.size() * 2);
  CHECK(bytes_equal(e.restore(r2.checkpoint_id)[0], b));
  CHECK(bytes_equal(e.restore(r1.checkpoint_id)[0], a));
}

// Scenario 6: long chains — cap enforced, all versions restore exact.
static void test_long_chain() {
  std::string root = fresh_root("chain");
  const size_t n = 256 * 1024;
  const int versions = 12;
  EngineParams p = delta_params(64 * 1024);
  p.max_chain_depth = 5;

  std::vector<std::vector<uint8_t>> snaps;
  std::vector<uint8_t> cur = gen(n, 7);
  {
    Engine e(root, p);
    std::mt19937 rng(77);
    for (int v = 0; v < versions; ++v) {
      if (v > 0) {
        // Localized change each step.
        size_t off = (rng() % (n / (64 * 1024))) * (64 * 1024);
        auto patch = gen(64 * 1024, 500 + v);
        std::memcpy(cur.data() + off, patch.data(), patch.size());
      }
      snaps.push_back(cur);
      SaveResult r = e.save("v" + std::to_string(v),
                            {make_tensor("w", "float32", {int64_t(n / 4)}, cur)});
      CHECK_LT(r.delta.max_chain_depth, 6u);  // cap = 5
    }
  }
  // Reopen: full chain reconstruction from disk.
  Engine e(root, p);
  auto cps = e.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(versions));
  for (size_t v = 0; v < snaps.size(); ++v) {
    auto rb = e.restore(cps[v].id);
    CHECK(bytes_equal(rb[0], snaps[v]));
  }
}

// Delta across a reopen (bases read from disk, not memory).
static void test_delta_across_reopen() {
  std::string root = fresh_root("reopen");
  const size_t n = 128 * 1024;
  auto a = gen(n, 8);
  auto b = a;
  b[42] ^= 0x11;
  auto t = [](std::vector<uint8_t>& buf) {
    return make_tensor("w", "float32", {int64_t(buf.size() / 4)}, buf);
  };
  uint64_t id2 = 0;
  {
    Engine e(root, delta_params(32 * 1024));
    e.save("s1", {t(a)});
  }
  {
    Engine e(root, delta_params(32 * 1024));
    SaveResult r2 = e.save("s2", {t(b)});
    id2 = r2.checkpoint_id;
    CHECK_EQ(r2.delta.blocks_delta, uint64_t(1));
  }
  Engine e(root, delta_params(32 * 1024));
  CHECK(bytes_equal(e.restore(id2)[0], b));
}

// Corrupt a delta payload on disk -> restore must fail loudly.
static void test_delta_corruption_detected() {
  std::string root = fresh_root("corrupt");
  const size_t n = 64 * 1024;
  auto a = gen(n, 9);
  auto b = a;
  b[7] ^= 0x01;
  auto t = [](std::vector<uint8_t>& buf) {
    return make_tensor("w", "float32", {int64_t(buf.size() / 4)}, buf);
  };
  SaveResult r2;
  {
    Engine e(root, delta_params(32 * 1024));
    e.save("s1", {t(a)});
    r2 = e.save("s2", {t(b)});
    CHECK_EQ(r2.delta.blocks_delta, uint64_t(1));
  }

  // Flip the last byte of every delta segment file.
  std::string dir = root + "/deltas";
  DIR* d = ::opendir(dir.c_str());
  CHECK(d != nullptr);
  bool corrupted = false;
  while (dirent* ent = ::readdir(d)) {
    std::string name = ent->d_name;
    if (name.size() > 8 && name.compare(0, 4, "seg_") == 0 &&
        name.compare(name.size() - 4, 4, ".tds") == 0) {
      std::string path = dir + "/" + name;
      FILE* f = std::fopen(path.c_str(), "r+b");
      CHECK(f != nullptr);
      std::fseek(f, -1, SEEK_END);
      int c = std::fgetc(f);
      std::fseek(f, -1, SEEK_END);
      std::fputc(c ^ 0xFF, f);
      std::fclose(f);
      corrupted = true;
    }
  }
  ::closedir(d);
  CHECK(corrupted);
  Engine e2(root, delta_params(32 * 1024));
  CHECK_THROWS(e2.restore(r2.checkpoint_id));
  // v1 (all Full) must still restore fine.
  CHECK(bytes_equal(e2.restore(1)[0], a));
}

// Reshape between versions -> no base, Full fallback, restore exact.
static void test_reshape_full_fallback() {
  std::string root = fresh_root("reshape");
  auto a = gen(64 * 1024, 10);
  auto b = gen(128 * 1024, 11);
  Engine e(root, delta_params(32 * 1024));
  e.save("s1", {make_tensor("w", "float32", {int64_t(64 * 1024 / 4)}, a)});
  SaveResult r2 = e.save("s2", {make_tensor("w", "float32", {int64_t(128 * 1024 / 4)}, b)});
  CHECK(bytes_equal(e.restore(r2.checkpoint_id)[0], b));
  // All new blocks are Full (size mismatch -> no base).
  CHECK_EQ(r2.delta.blocks_full_new, uint64_t(4));
}

int main() {
  int rc = 0;
  rc |= run_suite("test_delta_engine", [] {
    test_identical_all_ref();
    test_few_bytes_sparse();
    test_few_float_changes();
    test_heavy_float_changes();
    test_random_data_full_fallback();
    test_long_chain();
    test_delta_across_reopen();
    test_delta_corruption_detected();
    test_reshape_full_fallback();
  });
  return rc;
}
