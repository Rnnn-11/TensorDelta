// TensorDelta - test_thread_consistency
// Cross-thread-count determinism and correctness (review round 4, task 5):
//  - the SAME data saved with 1 vs 8 encode threads produces identical
//    restored bytes and identical storage footprint (encoding decisions are
//    deterministic w.r.t. thread count);
//  - multiple consecutive checkpoints stay consistent;
//  - random tensor updates restore byte-exact under parallel encoding.
#include "engine.hpp"

#include <cstring>
#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = "/data5/ddong/TensorDelta/data/td_thrcons_" + tag;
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

TensorData make_tensor(const std::string& name, std::vector<uint8_t>& buf) {
  TensorData t;
  t.meta.name = name;
  t.meta.dtype = "float32";
  t.meta.shape = {static_cast<int64_t>(buf.size() / 4)};
  t.meta.nbytes = buf.size();
  t.data = buf.data();
  return t;
}

bool bytes_equal(const TensorBuffer& b, const std::vector<uint8_t>& ref) {
  return b.bytes.size() == ref.size() &&
         std::memcmp(b.bytes.data(), ref.data(), ref.size()) == 0;
}

EngineParams params_with(int threads) {
  EngineParams p;
  p.block_size = 256 * 1024;
  p.enable_delta = true;
  p.encode_threads = threads;
  return p;
}

}  // namespace

static void test_cross_thread_consistency() {
  const size_t n = 4 << 20;
  auto v0 = gen(n, 100);
  auto v1 = v0;
  std::mt19937 rng(101);
  for (int i = 0; i < 2000; ++i) v1[rng() % n] ^= static_cast<uint8_t>(rng());
  auto v2 = v1;
  v2[500000] ^= 0x01;  // tiny change

  std::string r1 = fresh_root("t1");
  std::string r8 = fresh_root("t8");
  uint64_t stored1 = 0, stored8 = 0;
  {
    Engine e1(r1, params_with(1));
    Engine e8(r8, params_with(8));
    auto t0 = make_tensor("w", v0);
    auto t1 = make_tensor("w", v1);
    auto t2 = make_tensor("w", v2);
    auto a0 = e1.save("v0", {t0}), a1 = e1.save("v1", {t1}), a2 = e1.save("v2", {t2});
    auto b0 = e8.save("v0", {t0}), b1 = e8.save("v1", {t1}), b2 = e8.save("v2", {t2});
    stored1 = a0.bytes_written + a1.bytes_written + a1.delta.delta_bytes_written +
              a2.bytes_written + a2.delta.delta_bytes_written;
    stored8 = b0.bytes_written + b1.bytes_written + b1.delta.delta_bytes_written +
              b2.bytes_written + b2.delta.delta_bytes_written;
    // determinism: identical decisions -> identical stored bytes
    CHECK_EQ(stored1, stored8);
    (void)a0, (void)b0;
  }
  {
    Engine e1(r1, params_with(1));
    Engine e8(r8, params_with(8));
    CHECK(bytes_equal(e1.restore(3)[0], v2));
    CHECK(bytes_equal(e8.restore(3)[0], v2));
    CHECK(bytes_equal(e1.restore(2)[0], v1));
    CHECK(bytes_equal(e8.restore(2)[0], v1));
    CHECK(bytes_equal(e8.restore(1)[0], v0));
  }
}

static void test_consecutive_saves_random_updates() {
  std::string root = fresh_root("consec");
  const size_t n = 2 << 20;
  std::vector<std::vector<uint8_t>> snaps;
  auto cur = gen(n, 200);
  std::mt19937 rng(201);
  snaps.push_back(cur);
  {
    Engine e(root, params_with(8));
    e.save("v0", {make_tensor("w", cur)});
    for (int s = 1; s <= 5; ++s) {
      // random scattered updates
      for (int i = 0; i < 500; ++i) cur[rng() % n] ^= static_cast<uint8_t>(rng());
      snaps.push_back(cur);
      SaveResult sr = e.save("v" + std::to_string(s), {make_tensor("w", cur)});
      // Base cache is populated with the just-committed checkpoint, so every
      // consecutive save within budget must hit in-memory (0 disk chain walks).
      CHECK_EQ(sr.delta.base_cache_misses, uint64_t(0));
      CHECK(sr.delta.base_cache_hits > 0);
    }
    // restore every version in the same process (parallel restore path)
    auto cps = e.list_checkpoints();
    for (size_t i = 0; i < snaps.size(); ++i)
      CHECK(bytes_equal(e.restore(cps[i].id)[0], snaps[i]));
  }
  // and after reopen (cold restore with 8 threads vs 1 thread)
  Engine e_par(root, params_with(8));
  Engine e_ser(root, params_with(1));
  auto cps = e_par.list_checkpoints();
  for (size_t i = 0; i < snaps.size(); ++i) {
    auto rp = e_par.restore(cps[i].id);
    auto rs = e_ser.restore(cps[i].id);
    CHECK(bytes_equal(rp[0], snaps[i]));
    CHECK(bytes_equal(rs[0], snaps[i]));
  }
}

int main() {
  int rc = 0;
  rc |= run_suite("test_thread_consistency", [] {
    test_cross_thread_consistency();
    test_consecutive_saves_random_updates();
  });
  return rc;
}
