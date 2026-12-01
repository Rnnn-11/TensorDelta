// TensorDelta - bench_delta
// Phase 2 benchmark: compare storage strategies on the same evolving data.
// Modes:
//   full        : no dedup, no delta (pure full rewrite)  [reference]
//   dedup       : dedup only (delta disabled)
//   zstd        : dedup + forced xor+zstd deltas
//   sparse      : dedup + forced xor+sparse deltas
//   sparsezstd  : dedup + forced xor+sparse+zstd deltas
//   adaptive    : dedup + adaptive decision (the real system)
// Workload: weight tensor with a localized 2MiB update per step + bias churn.
// Every version is restored and byte-verified. Output: CSV lines on stdout.
//
// Usage: ./bench_delta <mode> <store_root> [tensor_mib] [steps] [block_kib]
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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: bench_delta <full|dedup|zstd|sparse|sparsezstd|adaptive> "
                 "<store_root> [tensor_mib] [steps] [block_kib]\n";
    return 2;
  }
  std::string mode = argv[1];
  std::string root = argv[2];
  size_t tensor_mib = argc > 3 ? std::stoul(argv[3]) : 128;
  int steps = argc > 4 ? std::stoi(argv[4]) : 10;
  uint64_t block_size = (argc > 5 ? std::stoul(argv[5]) : 1024) * 1024;
  uint64_t max_chain = argc > 6 ? std::stoul(argv[6]) : 10;

  EngineParams p;
  p.block_size = block_size;
  p.max_chain_depth = static_cast<uint32_t>(max_chain);
  if (mode == "full") {
    p.enable_delta = false;
  } else if (mode == "dedup") {
    p.enable_delta = false;
  } else if (mode == "zstd") {
    p.enable_delta = true;
    p.force_strategy = int(DeltaStrategy::kZstd);
  } else if (mode == "sparse") {
    p.enable_delta = true;
    p.force_strategy = int(DeltaStrategy::kSparse);
  } else if (mode == "sparsezstd") {
    p.enable_delta = true;
    p.force_strategy = int(DeltaStrategy::kSparseZstd);
  } else if (mode == "shufflezstd") {
    p.enable_delta = true;
    p.force_strategy = int(DeltaStrategy::kShuffleZstd);
  } else if (mode == "adaptive") {
    p.enable_delta = true;
  } else if (mode == "adaptivep") {
    p.enable_delta = true;
    p.predict_mode = true;  // sample-based candidate gating
  } else if (mode == "adaptivej") {
    p.enable_delta = true;
    p.restore_weight = 1.0;  // joint-cost objective: 1 byte of restore work
                             // weighted like 1 byte of storage
  } else if (mode == "adaptivecpu") {
    p.enable_delta = true;
    p.cpu_weight = 20.0;  // weight encode CPU ms heavily
  } else if (mode == "fullcopy") {
    p.enable_delta = false;
    p.disable_dedup = true;  // TRUE full rewrite: every version writes all bytes
  } else {
    std::cerr << "unknown mode " << mode << "\n";
    return 2;
  }

  const size_t wbytes = tensor_mib << 20;
  const size_t bias_bytes = 64 * 1024;

  std::cout << "mode,step,save_ms,restore_ms,logical_bytes,content_bytes,delta_bytes,"
               "blocks_ref,blocks_delta,blocks_full,verify\n";
  try {
    Engine engine(root, p);
    // Realistic initial data: uniform floats in [-1, 1] (like init weights),
    // not raw random bytes (which would encode NaN/inf float patterns).
    std::vector<uint8_t> w(wbytes);
    {
      std::mt19937 g(1);
      std::uniform_real_distribution<float> d(-1.0f, 1.0f);
      float* f = reinterpret_cast<float*>(w.data());
      for (size_t i = 0; i < wbytes / 4; ++i) f[i] = d(g);
    }
    std::vector<uint8_t> bias(bias_bytes);
    {
      std::mt19937 g(2);
      std::uniform_real_distribution<float> d(-1.0f, 1.0f);
      float* f = reinterpret_cast<float*>(bias.data());
      for (size_t i = 0; i < bias_bytes / 4; ++i) f[i] = d(g);
    }
    std::mt19937 rng(42);
    std::vector<std::vector<uint8_t>> w_snaps, b_snaps;

    for (int step = 0; step < steps; ++step) {
      if (step > 0) {
        // Realistic training update: the localized region drifts by a small
        // amount (like weights under SGD), not a random rewrite — this is
        // exactly the regime TensorDelta's delta encoders target.
        size_t off = static_cast<size_t>(rng() % (wbytes / (2 << 20))) * (2 << 20);
        float* region = reinterpret_cast<float*>(w.data() + off);
        const size_t nfloats = (2 << 20) / 4;
        std::mt19937 rgen(1000 + step);
        std::uniform_real_distribution<float> noise(-0.002f, 0.002f);
        for (size_t i = 0; i < nfloats; ++i) region[i] += noise(rgen);
        float* biasf = reinterpret_cast<float*>(bias.data());
        std::uniform_real_distribution<float> bnoise(-0.002f, 0.002f);
        for (size_t i = 0; i < bias_bytes / 4; ++i) biasf[i] += bnoise(rgen);
      }
      w_snaps.push_back(w);
      b_snaps.push_back(bias);

      auto wt = make_tensor("weight", w);
      auto bt = make_tensor("bias", bias);

      auto t0 = std::chrono::steady_clock::now();
      SaveResult r = engine.save("s" + std::to_string(step), {wt, bt});
      double save_ms = ms_since(t0);

      auto t1 = std::chrono::steady_clock::now();
      auto restored = engine.restore(r.checkpoint_id);
      double restore_ms = ms_since(t1);
      bool ok = restored.size() == 2 &&
                std::memcmp(restored[0].bytes.data(), w_snaps.back().data(), wbytes) == 0 &&
                std::memcmp(restored[1].bytes.data(), bias.data(), bias.size()) == 0;

      std::cout << mode << "," << step << "," << save_ms << "," << restore_ms << ","
                << r.logical_bytes << "," << r.bytes_written << ","
                << r.delta.delta_bytes_written << "," << r.blocks_dedup << ","
                << r.delta.blocks_delta << "," << r.delta.blocks_full_new << ","
                << (ok ? "OK" : "FAIL") << "\n";
      if (!ok) {
        std::cerr << "bench_delta: VERIFICATION FAILED step " << step << "\n";
        return 1;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "bench_delta error: " << e.what() << "\n";
    return 1;
  }
}
