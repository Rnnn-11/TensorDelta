// TensorDelta - bench_async
// Phase 3 benchmark: synchronous save vs async stage+await vs async pipeline.
// Reports, per step, the training-thread latency (time until the training
// thread can proceed) and the durability latency (until data is committed),
// separately. Data is verified for every mode.
//
// Usage: ./bench_async <sync|async|pipeline> <store_root> [tensor_mib] [steps] [block_kib]
#include "async_writer.hpp"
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
  if (argc < 3) {
    std::cerr << "usage: bench_async <sync|async|pipeline> <store_root> "
                 "[tensor_mib] [steps] [block_kib]\n";
    return 2;
  }
  std::string mode = argv[1];
  std::string root = argv[2];
  size_t tensor_mib = argc > 3 ? std::stoul(argv[3]) : 128;
  int steps = argc > 4 ? std::stoi(argv[4]) : 10;
  uint64_t block_size = (argc > 5 ? std::stoul(argv[5]) : 1024) * 1024;

  const size_t wbytes = tensor_mib << 20;
  const size_t bias_bytes = 64 * 1024;

  std::cout << "mode,step,train_thread_ms,durable_ms,total_bytes,verify\n";
  try {
    Engine engine(root, make_params(block_size));
    AsyncWriter aw(engine);  // unused in sync mode
    std::vector<uint8_t> w = gen(wbytes, 1);
    std::vector<uint8_t> bias = gen(bias_bytes, 2);
    std::mt19937 rng(42);
    std::vector<std::vector<uint8_t>> w_snaps, b_snaps;

    std::vector<std::pair<AsyncWriter::Handle, double>> pending;

    for (int step = 0; step < steps; ++step) {
      if (step > 0) {
        size_t off = static_cast<size_t>(rng() % (wbytes / (2 << 20))) * (2 << 20);
        auto region = gen(2 << 20, 1000 + step);
        std::memcpy(w.data() + off, region.data(), region.size());
        auto bd = gen(bias_bytes, 2000 + step);
        std::memcpy(bias.data(), bd.data(), bias.size());
      }
      w_snaps.push_back(w);
      b_snaps.push_back(bias);
      auto wt = make_tensor("weight", w);
      auto bt = make_tensor("bias", bias);

      auto t0 = std::chrono::steady_clock::now();
      double train_ms = 0, durable_ms = 0;
      SaveResult r;
      if (mode == "sync") {
        r = engine.save("s" + std::to_string(step), {wt, bt});
        durable_ms = train_ms = ms_since(t0);  // training thread blocked the whole time
      } else if (mode == "async") {
        double stage_ms = 0;
        auto h = aw.stage("s" + std::to_string(step), {wt, bt}, 0, &stage_ms);
        train_ms = ms_since(t0);  // training thread free after memcpy
        r = aw.await(h);          // then wait for durability
        durable_ms = ms_since(t0);
      } else if (mode == "pipeline") {
        double stage_ms = 0;
        auto h = aw.stage("s" + std::to_string(step), {wt, bt}, 0, &stage_ms);
        train_ms = stage_ms;  // do NOT wait; keep the pipeline full
        pending.emplace_back(h, stage_ms);
        continue;
      } else {
        std::cerr << "unknown mode\n";
        return 2;
      }
      auto restored = engine.restore(r.checkpoint_id);
      bool ok = restored.size() == 2 &&
                std::memcmp(restored[0].bytes.data(), w_snaps.back().data(), wbytes) == 0 &&
                std::memcmp(restored[1].bytes.data(), b_snaps.back().data(), bias.size()) == 0;
      std::cout << mode << "," << step << "," << train_ms << "," << durable_ms << ","
                << r.bytes_written + r.delta.delta_bytes_written << "," << (ok ? "OK" : "FAIL")
                << "\n";
      if (!ok) return 1;
    }

    if (mode == "pipeline") {
      // Training thread finished staging all steps; now collect durability.
      for (size_t i = 0; i < pending.size(); ++i) {
        auto t0 = std::chrono::steady_clock::now();
        SaveResult r = aw.await(pending[i].first);
        double dur = ms_since(t0);
        auto restored = engine.restore(r.checkpoint_id);
        bool ok = restored.size() == 2 &&
                  std::memcmp(restored[0].bytes.data(), w_snaps[i].data(), wbytes) == 0 &&
                  std::memcmp(restored[1].bytes.data(), b_snaps[i].data(), bias.size()) == 0;
        std::cout << mode << "," << i << "," << pending[i].second << ","
                  << pending[i].second + dur << ","
                  << r.bytes_written + r.delta.delta_bytes_written << ","
                  << (ok ? "OK" : "FAIL") << "\n";
        if (!ok) return 1;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "bench_async error: " << e.what() << "\n";
    return 1;
  }
}
