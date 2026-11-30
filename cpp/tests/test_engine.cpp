#include "engine.hpp"

#include "block.hpp"

#include <sys/stat.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = "/data5/ddong/TensorDelta/data/td_test_engine_" + tag;
  std::string cmd = "rm -rf " + root;
  (void)system(cmd.c_str());  // best-effort; test fails loudly below if dir is bad
  return root;
}

// Deterministic pseudo-random bytes.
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

}  // namespace

static void test_save_restore_two_versions() {
  std::string root = fresh_root("two");
  const size_t tensor_bytes = 2 * 1024 * 1024 + 12345;  // non-multiple of block size
  const uint64_t bs = 256 * 1024;

  std::vector<uint8_t> w0 = gen(tensor_bytes, 100);  // "layer0.weight"
  std::vector<uint8_t> b0 = gen(4096, 101);          // "layer0.bias"

  uint64_t id1 = 0, id2 = 0;
  {
    Engine e(root, bs);
    auto t1 = make_tensor("layer0.weight", w0);
    auto t2 = make_tensor("layer0.bias", b0);
    SaveResult r1 = e.save("step_1", {t1, t2});
    id1 = r1.checkpoint_id;
    CHECK_EQ(id1, uint64_t(1));
    CHECK_EQ(r1.logical_bytes, uint64_t(tensor_bytes + 4096));
    CHECK_EQ(r1.blocks_dedup, uint64_t(0));  // fresh store, nothing to dedup
    CHECK_EQ(r1.blocks_new, uint64_t(blocks_for_size(tensor_bytes, bs) + 1));
  }
  {
    Engine e(root, bs);  // reopen: index rebuilt from segments
    // Version 2: layer0.weight mostly unchanged (one byte flipped), bias new.
    std::vector<uint8_t> w1 = w0;
    w1[777] ^= 0x01;
    std::vector<uint8_t> b1 = gen(4096, 102);
    auto t1 = make_tensor("layer0.weight", w1);
    auto t2 = make_tensor("layer0.bias", b1);
    SaveResult r2 = e.save("step_2", {t1, t2});
    id2 = r2.checkpoint_id;
    CHECK_EQ(id2, uint64_t(2));
    // Exactly one weight block changed (contains byte 777); the bias block
    // changed too. All other weight blocks dedup: nblocks - 1.
    const uint64_t nblocks = blocks_for_size(tensor_bytes, bs);
    CHECK_EQ(r2.blocks_dedup, nblocks - 1);
    CHECK_EQ(r2.blocks_new, uint64_t(2));
    CHECK_EQ(r2.logical_bytes, uint64_t(tensor_bytes + 4096));
  }
  {
    Engine e(root, bs);
    auto v1 = e.restore(id1);
    CHECK_EQ(v1.size(), size_t(2));
    CHECK(bytes_equal(v1[0], w0));
    CHECK(bytes_equal(v1[1], b0));
    CHECK_EQ(v1[0].meta.name, std::string("layer0.weight"));
    CHECK_EQ(v1[0].meta.shape.size(), size_t(1));

    auto v2 = e.restore(id2);
    std::vector<uint8_t> w1 = w0;
    w1[777] ^= 0x01;
    CHECK(bytes_equal(v2[0], w1));
    CHECK(bytes_equal(v2[1], gen(4096, 102)));
  }
}

static void test_identical_checkpoint_full_dedup() {
  std::string root = fresh_root("ident");
  std::vector<uint8_t> a = gen(1024 * 1024, 200);
  Engine e(root, 256 * 1024);
  auto t = make_tensor("t", a);
  SaveResult r1 = e.save("s1", {t});
  SaveResult r2 = e.save("s2", {t});
  CHECK_EQ(r2.blocks_new, uint64_t(0));
  CHECK_EQ(r2.blocks_dedup, r1.blocks_new);
  CHECK_EQ(r2.bytes_written, uint64_t(0));
  auto v = e.restore(r2.checkpoint_id);
  CHECK(bytes_equal(v[0], a));
}

static void test_block_size_mismatch_rejected() {
  std::string root = fresh_root("bsmatch");
  std::vector<uint8_t> a = gen(4096, 300);
  {
    Engine e(root, 1024);
    auto t = make_tensor("t", a);
    e.save("s1", {t});
  }
  CHECK_THROWS(Engine(root, 4096));
}

static void test_corrupt_manifest_detected() {
  std::string root = fresh_root("corruptm");
  std::vector<uint8_t> a = gen(8192, 400);
  {
    Engine e(root, 1024);
    auto t = make_tensor("t", a);
    e.save("s1", {t});
  }
  std::string path = root + "/manifest.bin";
  FILE* f = std::fopen(path.c_str(), "r+b");
  CHECK(f != nullptr);
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, sz - 2, SEEK_SET);
  std::fputc(0x5A, f);
  std::fputc(0xA5, f);
  std::fclose(f);
  CHECK_THROWS(Engine e(root, 1024));
}

static void test_missing_checkpoint_throws() {
  std::string root = fresh_root("missing");
  Engine e(root, 4096);
  CHECK_THROWS(e.restore(99));
}

static void test_list_checkpoints() {
  std::string root = fresh_root("list");
  std::vector<uint8_t> a = gen(2048, 500);
  Engine e(root, 1024);
  auto t = make_tensor("t", a);
  e.save("first", {t});
  e.save("second", {t});
  auto cps = e.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(2));
  CHECK_EQ(cps[0].id, uint64_t(1));
  CHECK_EQ(cps[0].name, std::string("first"));
  CHECK_EQ(cps[1].id, uint64_t(2));
  CHECK_EQ(cps[1].name, std::string("second"));
  CHECK(cps[0].created_unix_sec > 0);
}

int main() {
  int rc = 0;
  rc |= run_suite("test_engine", [] {
    test_save_restore_two_versions();
    test_identical_checkpoint_full_dedup();
    test_block_size_mismatch_rejected();
    test_corrupt_manifest_detected();
    test_missing_checkpoint_throws();
    test_list_checkpoints();
  });
  return rc;
}
