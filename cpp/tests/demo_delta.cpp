// TensorDelta - demo_delta
// Phase 2 demonstration: adaptive delta encoding across simulated training
// steps (few-byte fix, small-float SGD update, random rewrite), showing the
// chosen strategy per step and byte-exact verification of every version.
//
// Usage: ./demo_delta <store_root>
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

TensorData make_tensor(const std::string& name, const std::vector<int64_t>& shape,
                       std::vector<uint8_t>& buf) {
  TensorData t;
  t.meta.name = name;
  t.meta.dtype = "float32";
  t.meta.shape = shape;
  t.meta.nbytes = buf.size();
  t.data = buf.data();
  return t;
}

bool bytes_equal(const TensorBuffer& b, const std::vector<uint8_t>& ref) {
  return b.bytes.size() == ref.size() &&
         std::memcmp(b.bytes.data(), ref.data(), ref.size()) == 0;
}

std::string strategy_counts_str(const SaveResult& r) {
  std::string s;
  const char* names[kNumDeltaStrategies] = {"full", "zstd", "sparse", "sparse+zstd", "wordvarint", "shuffle+zstd", "sub+shuffle+zstd"};
  for (size_t i = 0; i < kNumDeltaStrategies; ++i)
    if (r.delta.strategy_counts[i] > 0) {
      if (!s.empty()) s += ", ";
      s += std::string(names[i]) + "=" + std::to_string(r.delta.strategy_counts[i]);
    }
  return s.empty() ? "-" : s;
}

}  // namespace

int main(int argc, char** argv) {
  struct stat st;
  std::string default_root = (::stat("/data5/ddong/TensorDelta/data", &st) == 0 && S_ISDIR(st.st_mode))
                                 ? "/data5/ddong/TensorDelta/data/td_demo_delta"
                                 : "/tmp/td_demo_delta";
  std::string root = argc > 1 ? argv[1] : default_root;
  const uint64_t block_size = 256 * 1024;

  std::cout << "=== TensorDelta Phase 2 delta demo ===\n";
  std::cout << "store: " << root << ", block: " << (block_size / 1024) << " KiB\n\n";

  try {
    EngineParams p;
    p.block_size = block_size;
    p.enable_delta = true;
    Engine engine(root, p);

    const size_t wf = 1024 * 1024;  // 1M floats = 4 MiB weight
    std::vector<float> w(wf);
    std::vector<uint8_t> bias(32 * 1024);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : w) x = dist(rng);
    bias = gen(bias.size(), 2);
    std::vector<uint8_t> wbytes(reinterpret_cast<uint8_t*>(w.data()),
                                reinterpret_cast<uint8_t*>(w.data()) + wf * 4);

    auto save = [&](const std::string& name, const std::string& desc) {
      auto r = engine.save(name, {make_tensor("weight", {int64_t(wf)}, wbytes),
                                  make_tensor("bias", {int64_t(bias.size() / 4)}, bias)});
      std::cout << "[" << name << "] " << desc << "\n";
      std::cout << "  strategies: " << strategy_counts_str(r)
                << " | delta_payload=" << (r.delta.delta_bytes_written >> 10)
                << " KiB, content_written=" << (r.bytes_written >> 10) << " KiB"
                << ", dedup_blocks=" << r.blocks_dedup
                << ", encode_ms=" << r.delta.encode_ms << "\n";
      return r;
    };

    std::vector<std::vector<uint8_t>> snaps;
    auto save_snap = [&](const std::string& name, const std::string& desc) {
      snaps.push_back(wbytes);
      auto r = save(name, desc);
      return r;
    };

    SaveResult r0 = save_snap("step_0", "initial full save");

    // 1) tiny numeric fix: one byte
    wbytes[123456] ^= 0x01;
    SaveResult r1 = save_snap("step_1", "1-byte fix (sparse expected)");

    // 2) SGD update on 5% of weights, small lr
    for (int i = 0; i < int(wf * 0.05); ++i) {
      size_t idx = rng() % wf;
      float v;
      std::memcpy(&v, &wbytes[idx * 4], 4);
      v += 0.001f * dist(rng);
      std::memcpy(&wbytes[idx * 4], &v, 4);
    }
    SaveResult r2 = save_snap("step_2", "SGD update, 5% of weights");

    // 3) full re-randomization (worst case)
    for (auto& x : w) x = dist(rng);
    std::memcpy(wbytes.data(), w.data(), wf * 4);
    SaveResult r3 = save_snap("step_3", "full re-randomization (full expected)");

    std::cout << "\n[restore + verify] all 4 versions byte-exact:\n";
    bool all_ok = true;
    for (size_t i = 0; i < snaps.size(); ++i) {
      auto rb = engine.restore(i + 1);
      bool ok = bytes_equal(rb[0], snaps[i]) && bytes_equal(rb[1], bias);
      std::cout << "  step_" << i << ": " << (ok ? "BYTE-EXACT MATCH" : "MISMATCH!") << "\n";
      all_ok = all_ok && ok;
    }

    uint64_t logical = (r0.logical_bytes + r1.logical_bytes + r2.logical_bytes + r3.logical_bytes);
    uint64_t stored = r0.bytes_written + r1.bytes_written + r2.bytes_written + r3.bytes_written +
                      r0.delta.delta_bytes_written + r1.delta.delta_bytes_written +
                      r2.delta.delta_bytes_written + r3.delta.delta_bytes_written;
    std::cout << "\nspace: logical=" << (logical >> 20) << " MiB, stored=" << (stored >> 20)
              << " MiB (" << (100.0 * stored / logical) << "%)\n";

    if (!all_ok) {
      std::cout << "DEMO FAILED\n";
      return 1;
    }
    std::cout << "\nDEMO PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "demo error: " << e.what() << "\n";
    return 1;
  }
}
