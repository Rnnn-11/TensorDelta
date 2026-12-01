// TensorDelta - bench_baseline
// Phase 1 baseline: sequential checkpoint saves of a shrinking-evolving model,
// measuring per-save wall time, bytes written, dedup ratio, and restore time.
//
// Usage: ./bench_baseline <store_root> [tensor_mib] [versions] [block_kib]
// Each "training step" modifies a localized 2 MiB region of the tensor
// (realistic for SGD updates concentrated in some layers) plus rewrites the
// bias tensor. Results go to stdout as CSV and are verified per version.
#include "engine.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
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

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : "/data5/ddong/TensorDelta/data/td_bench_baseline";
  size_t tensor_mib = argc > 2 ? std::stoul(argv[2]) : 128;
  int versions = argc > 3 ? std::stoi(argv[3]) : 10;
  uint64_t block_size = (argc > 4 ? std::stoul(argv[4]) : 1024) * 1024;

  const size_t wbytes = tensor_mib << 20;
  const size_t bias_bytes = 64 * 1024;

  std::cout << "param,tensor_mib=" << tensor_mib << ",versions=" << versions
            << ",block_kib=" << (block_size / 1024) << "\n";
  std::cout << "step,save_ms,restore_ms,logical_bytes,bytes_written,blocks_new,blocks_dedup,"
               "dedup_pct,verify\n";

  try {
    std::vector<uint8_t> w = gen(wbytes, 1);
    std::vector<uint8_t> bias = gen(bias_bytes, 2);
    std::mt19937 rng(42);

    // Snapshots for byte-exact verification of every version.
    std::vector<std::vector<uint8_t>> w_snaps;
    std::vector<std::vector<uint8_t>> b_snaps;

    uint64_t total_written = 0, total_logical = 0;
    {
      Engine engine(root, block_size);
      for (int step = 0; step < versions; ++step) {
        if (step > 0) {
          // Localized update: one 2 MiB region rewritten.
          size_t off = static_cast<size_t>(rng() % (wbytes / (2 << 20))) * (2 << 20);
          std::vector<uint8_t> region = gen(2 << 20, 1000 + step);
          std::memcpy(w.data() + off, region.data(), region.size());
          std::vector<uint8_t> bd = gen(bias_bytes, 2000 + step);
          std::memcpy(bias.data(), bd.data(), bias.size());
        }
        w_snaps.push_back(w);
        b_snaps.push_back(bias);

        auto wt = make_tensor("weight", "float32", {static_cast<int64_t>(wbytes / 4)}, w);
        auto bt = make_tensor("bias", "float32", {static_cast<int64_t>(bias_bytes / 4)}, bias);

        auto t0 = std::chrono::steady_clock::now();
        SaveResult r = engine.save("step_" + std::to_string(step), {wt, bt});
        double save_ms = ms_since(t0);
        total_written += r.bytes_written;
        total_logical += r.logical_bytes;

        // Verify immediately: restore must equal the snapshot.
        auto t1 = std::chrono::steady_clock::now();
        auto restored = engine.restore(r.checkpoint_id);
        double restore_ms = ms_since(t1);
        bool ok = restored.size() == 2 &&
                  restored[0].bytes.size() == w_snaps.back().size() &&
                  std::memcmp(restored[0].bytes.data(), w_snaps.back().data(), wbytes) == 0 &&
                  std::memcmp(restored[1].bytes.data(), bias.data(), bias.size()) == 0;

        uint64_t total_blocks = r.blocks_new + r.blocks_dedup;
        double dedup_pct = total_blocks ? 100.0 * r.blocks_dedup / total_blocks : 0.0;
        std::cout << step << "," << save_ms << "," << restore_ms << "," << r.logical_bytes << ","
                  << r.bytes_written << "," << r.blocks_new << "," << r.blocks_dedup << ","
                  << dedup_pct << "," << (ok ? "OK" : "FAIL") << "\n";
        if (!ok) {
          std::cerr << "bench_baseline: VERIFICATION FAILED at step " << step << "\n";
          return 1;
        }
      }
    }

    std::cout << "summary,logical_total=" << total_logical << ",written_total=" << total_written
              << ",space_ratio=" << (100.0 * total_written / total_logical) << "%\n";

    // Cold restore sweep: reopen and restore every version, timing each.
    std::cout << "cold_restore:version,ms\n";
    Engine fresh(root, block_size);
    for (const auto& cp : fresh.list_checkpoints()) {
      auto t = std::chrono::steady_clock::now();
      auto restored = fresh.restore(cp.id);
      double ms = ms_since(t);
      std::cout << "cold_restore:" << cp.id << "," << ms << "," << restored[0].bytes.size()
                << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "bench_baseline error: " << e.what() << "\n";
    return 1;
  }
}
