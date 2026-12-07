// TensorDelta - demo_mvp
// Phase 1 demonstration: save two overlapping checkpoints, show dedup stats,
// restore both versions and verify byte-for-byte against the originals.
//
// Usage: ./demo_mvp <store_root>
#include "engine.hpp"

#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace td;

namespace {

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

}  // namespace

int main(int argc, char** argv) {
  struct stat st;
  std::string default_root = (::stat("/data5/ddong/TensorDelta/data", &st) == 0 && S_ISDIR(st.st_mode))
                                 ? "/data5/ddong/TensorDelta/data/td_demo_store"
                                 : "/tmp/td_demo_store";
  std::string root = argc > 1 ? argv[1] : default_root;
  const uint64_t block_size = 1 << 20;  // 1 MiB

  std::cout << "=== TensorDelta Phase 1 MVP demo ===\n";
  std::cout << "store:    " << root << "\n";
  std::cout << "block:    " << (block_size / 1024) << " KiB\n\n";

  try {
    Engine engine(root, block_size);

    // "Model" with two tensors; ~4 MiB weight + small bias.
    std::vector<uint8_t> w0 = gen(4 * 1024 * 1024, 42);
    std::vector<uint8_t> b0 = gen(16 * 1024, 43);

    auto w0_t = make_tensor("model.weight", "float32", {1024, 1024}, w0);
    auto b0_t = make_tensor("model.bias", "float32", {4096}, b0);

    std::cout << "[save #1] step_100: full write\n";
    SaveResult r1 = engine.save("step_100", {w0_t, b0_t});
    std::cout << "  logical=" << (r1.logical_bytes >> 10) << " KiB, new_blocks="
              << r1.blocks_new << ", dedup_blocks=" << r1.blocks_dedup << "\n\n";

    // Simulated localized training update: modify a contiguous slice of the
    // weight (e.g. one updated layer region) plus a small bias drift.
    std::vector<uint8_t> w1 = w0;
    std::mt19937 rng(7);
    size_t region_off = 1024 * 1024;  // second 1 MiB block
    for (size_t i = 0; i < 500; ++i)
      w1[region_off + (rng() % (256 * 1024))] = static_cast<uint8_t>(rng());
    std::vector<uint8_t> b1 = b0;
    for (int i = 0; i < 100; ++i)
      b1[rng() % b1.size()] = static_cast<uint8_t>(rng());

    auto w1_t = make_tensor("model.weight", "float32", {1024, 1024}, w1);
    auto b1_t = make_tensor("model.bias", "float32", {4096}, b1);

    std::cout << "[save #2] step_200: ~600 bytes changed in one local region\n";
    SaveResult r2 = engine.save("step_200", {w1_t, b1_t});
    std::cout << "  logical=" << (r2.logical_bytes >> 10) << " KiB, new_blocks="
              << r2.blocks_new << ", dedup_blocks=" << r2.blocks_dedup << "\n";
    double saved = 100.0 * r2.blocks_dedup / (r2.blocks_dedup + r2.blocks_new);
    std::cout << "  dedup ratio: " << saved << "% of blocks reused\n\n";

    // Third save: identical to #2 (e.g. a retry / same step saved twice).
    std::cout << "[save #3] step_200_retry: identical data to step_200\n";
    SaveResult r3 = engine.save("step_200_retry", {w1_t, b1_t});
    std::cout << "  new_blocks=" << r3.blocks_new << ", dedup_blocks="
              << r3.blocks_dedup << " (100% dedup expected)\n\n";

    std::cout << "[list]\n";
    for (const auto& cp : engine.list_checkpoints())
      std::cout << "  id=" << cp.id << " name=" << cp.name << " tensors="
                << cp.tensors.size() << "\n";
    std::cout << "\n";

    std::cout << "[restore + verify]\n";
    auto v1 = engine.restore(r1.checkpoint_id);
    bool ok1 = bytes_equal(v1[0], w0) && bytes_equal(v1[1], b0);
    std::cout << "  v1 (step_100): " << (ok1 ? "BYTE-EXACT MATCH" : "MISMATCH!") << "\n";
    auto v2 = engine.restore(r2.checkpoint_id);
    bool ok2 = bytes_equal(v2[0], w1) && bytes_equal(v2[1], b1);
    std::cout << "  v2 (step_200): " << (ok2 ? "BYTE-EXACT MATCH" : "MISMATCH!") << "\n";
    auto v3 = engine.restore(r3.checkpoint_id);
    bool ok3 = bytes_equal(v3[0], w1) && bytes_equal(v3[1], b1);
    std::cout << "  v3 (retry):    " << (ok3 ? "BYTE-EXACT MATCH" : "MISMATCH!") << "\n";

    if (!ok1 || !ok2 || !ok3) {
      std::cout << "\nDEMO FAILED\n";
      return 1;
    }
    std::cout << "\nDEMO PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "demo error: " << e.what() << "\n";
    return 1;
  }
}
