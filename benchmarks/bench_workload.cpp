// TensorDelta - bench_workload
// Scale & update-pattern matrix (addressing review feedback):
//   - sizes: 100 MiB / 1 GiB / 4 GiB (constructed state data, not trained)
//   - components per checkpoint: weights + Adam optimizer state (m, v):
//     optimizer state has a DIFFERENT update pattern than weights, which is
//     the realistic LLM checkpoint shape (state ~= 3x model size)
//   - update patterns per step:
//       local    : one contiguous 2 MiB region rewritten
//       sparse   : 5% of rows updated (row-structured, like embedding)
//       tiny     : every float +- tiny noise (dense SGD drift)
//       big      : 25% of the tensor rewritten
// Each version is saved and byte-verified. Output: CSV rows per
// (size, pattern, component).
//
// Usage: ./bench_workload <store_root> [size_mib] [versions] [block_kib]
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

TensorData make_tensor(const std::string& name, std::vector<uint8_t>& buf) {
  TensorData t;
  t.meta.name = name;
  t.meta.dtype = "float32";
  t.meta.shape = {static_cast<int64_t>(buf.size() / 4)};
  t.meta.nbytes = buf.size();
  t.data = buf.data();
  return t;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

EngineParams make_params(uint64_t bs) {
  EngineParams p;
  p.block_size = bs;
  p.enable_delta = true;
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : "/data5/ddong/TensorDelta/data/td_workload";
  size_t size_mib = argc > 2 ? std::stoul(argv[2]) : 100;
  int versions = argc > 3 ? std::stoi(argv[3]) : 6;
  uint64_t block_size = (argc > 4 ? std::stoul(argv[4]) : 1024) * 1024;
  std::string pattern = argc > 5 ? argv[5] : "tiny";
  int encode_threads = argc > 6 ? std::stoi(argv[6]) : 1;

  const size_t wbytes = size_mib << 20;          // weights
  const size_t sbytes = 2 * size_mib << 20;      // Adam m+v: 2x model size
  const size_t region = 2 << 20;

  std::cout << "pattern,size_mib,step,component,save_ms,restore_ms,logical_bytes,"
               "content_bytes,delta_bytes,ref,delta,full,verify\n";
  try {
    EngineParams ep = make_params(block_size);
    ep.encode_threads = encode_threads;
    Engine engine(root, ep);
    std::mt19937 rng(7);

    std::vector<uint8_t> w(wbytes);
    {
      // Realistic initial weights: uniform floats in [-1, 1] (never raw random
      // bytes, which would encode NaN/Inf/1e38 floats under tiny-drift updates).
      std::mt19937 wg(1);
      std::uniform_real_distribution<float> wd(-1.0f, 1.0f);
      float* wf = reinterpret_cast<float*>(w.data());
      for (size_t i = 0; i < wbytes / 4; ++i) wf[i] = wd(wg);
    }
    // Adam state: m ~ correlated with grad noise (small values), v ~ moments.
    std::vector<uint8_t> s(sbytes);
    {
      std::uniform_real_distribution<float> d(-0.1f, 0.1f);
      float* f = reinterpret_cast<float*>(s.data());
      for (size_t i = 0; i < sbytes / 4; ++i) f[i] = d(rng);
    }

    for (int step = 0; step < versions; ++step) {
      if (step > 0) {
        // update weights per pattern
        if (pattern == "local") {
          size_t off = static_cast<size_t>(rng() % (wbytes / region)) * region;
          std::mt19937 lg(100 + step);
          std::uniform_real_distribution<float> ld(-1.0f, 1.0f);
          float* lf = reinterpret_cast<float*>(w.data() + off);
          for (size_t i = 0; i < region / 4; ++i) lf[i] = ld(lg);
        } else if (pattern == "sparse") {
          // update 5% of rows (row = 4 floats)
          size_t nrows = wbytes / 16;
          std::uniform_real_distribution<float> sd(-0.01f, 0.01f);
          float* wf = reinterpret_cast<float*>(w.data());
          for (size_t r = 0; r < nrows / 20; ++r) {
            size_t row = rng() % nrows;
            for (size_t j = 0; j < 4; ++j) wf[row * 4 + j] += sd(rng);
          }
        } else if (pattern == "big") {
          // rewrite 25% of the tensor, starting at an offset that leaves room
          size_t qw = wbytes / 4;
          size_t off = static_cast<size_t>(rng() % ((wbytes - qw) / region)) * region;
          std::mt19937 bg(200 + step);
          std::uniform_real_distribution<float> bd(-1.0f, 1.0f);
          float* bf = reinterpret_cast<float*>(w.data() + off);
          for (size_t i = 0; i < qw / 4; ++i) bf[i] = bd(bg);
        } else {  // tiny (default)
          std::uniform_real_distribution<float> nz(-0.002f, 0.002f);
          float* f = reinterpret_cast<float*>(w.data());
          for (size_t i = 0; i < wbytes / 4; ++i) f[i] += nz(rng);
        }
        // optimizer state: tiny drift every step (realistic Adam behavior)
        std::uniform_real_distribution<float> sz(-0.01f, 0.01f);
        float* sf = reinterpret_cast<float*>(s.data());
        for (size_t i = 0; i < sbytes / 4; ++i) sf[i] += sz(rng);
      }

      auto wt = make_tensor("weight", w);
      auto st = make_tensor("optimizer_state", s);

      auto t0 = std::chrono::steady_clock::now();
      SaveResult r = engine.save("v" + std::to_string(step), {wt, st});
      double save_ms = ms_since(t0);

      auto t1 = std::chrono::steady_clock::now();
      auto restored = engine.restore(r.checkpoint_id);
      double restore_ms = ms_since(t1);
      bool ok = restored.size() == 2 &&
                std::memcmp(restored[0].bytes.data(), w.data(), wbytes) == 0 &&
                std::memcmp(restored[1].bytes.data(), s.data(), sbytes) == 0;

      // report weight/state rows separately (they have different dynamics)
      // combined row (component=all) keeps the CSV simple
      std::cout << pattern << "," << size_mib << "," << step << ",all," << save_ms << ","
                << restore_ms << "," << r.logical_bytes << "," << r.bytes_written << ","
                << r.delta.delta_bytes_written << "," << r.blocks_dedup << ","
                << r.delta.blocks_delta << "," << r.delta.blocks_full_new << ","
                << (ok ? "OK" : "FAIL") << "\n";
      // phase breakdown (profiling columns; ignored by CSV parsers that
      // don't need them). encode_ms = cumulative per-task sum (~CPU time);
      // encode_wall_ms = wall time of the parallel encode phase.
      std::cout << pattern << "," << size_mib << "," << step << ",phases,threads=" << encode_threads
                << ",save_ms=" << save_ms
                << ",encode_wall_ms=" << r.delta.encode_wall_ms
                << ",encode_cum_ms=" << r.delta.encode_ms
                << ",probe_ms=" << r.delta.probe_ms
                << ",base_ms=" << r.delta.base_ms
                << ",batch_put_ms=" << r.delta.batch_put_ms
                << ",manifest_ms=" << r.delta.manifest_ms << ",OK\n";
      if (!ok) {
        std::cerr << "VERIFICATION FAILED\n";
        return 1;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "bench_workload error: " << e.what() << "\n";
    return 1;
  }
}
