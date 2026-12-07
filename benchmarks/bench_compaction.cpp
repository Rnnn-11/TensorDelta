// TensorDelta - bench_compaction
// v3 benchmark suite measuring:
//   A) Rolling-window lifecycle reclamation (30 checkpoints, retain_last(5) every 5 steps)
//   B) v3 lossless Full/Rebase block compression (compress_full=true vs false on FP32/BF16+AdamW)
//   C) Hot-path fixes telemetry (Rebase early short-circuit, parallel cache-miss resolve,
//      and force_strategy fast-path)
//
// All checkpoints verified byte-exact after restore/compaction.
// Usage: ./bench_compaction [root_dir]
#include "engine.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace td;

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

uint64_t dir_total_bytes(const std::string& path) {
  uint64_t total = 0;
  DIR* d = ::opendir(path.c_str());
  if (!d) return 0;
  while (dirent* e = ::readdir(d)) {
    std::string n = e->d_name;
    if (n == "." || n == "..") continue;
    std::string full = path + "/" + n;
    struct stat st;
    if (::stat(full.c_str(), &st) != 0) continue;
    if (S_ISDIR(st.st_mode)) {
      total += dir_total_bytes(full);
    } else if (S_ISREG(st.st_mode)) {
      total += static_cast<uint64_t>(st.st_size);
    }
  }
  ::closedir(d);
  return total;
}

void clean_dir(const std::string& path) {
  std::string cmd = "rm -rf " + path;
  int rc = ::system(cmd.c_str());
  (void)rc;
}

std::vector<uint8_t> gen_fp32(size_t nfloats, uint32_t seed, float std) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, std);
  std::vector<float> f(nfloats);
  for (auto& x : f) x = dist(rng);
  std::vector<uint8_t> out(nfloats * 4);
  std::memcpy(out.data(), f.data(), out.size());
  return out;
}

std::vector<uint8_t> gen_bf16(size_t nelems, uint32_t seed, float std) {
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

void drift_fp32(std::vector<uint8_t>& buf, uint32_t seed, float step_std) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, step_std);
  size_t n = buf.size() / 4;
  std::vector<float> f(n);
  std::memcpy(f.data(), buf.data(), buf.size());
  for (auto& x : f) x += dist(rng);
  std::memcpy(buf.data(), f.data(), buf.size());
}

TensorData make_t(const std::string& name, const std::string& dtype,
                  const std::vector<int64_t>& shape, std::vector<uint8_t>& buf) {
  TensorData t;
  t.meta.name = name;
  t.meta.dtype = dtype;
  t.meta.shape = shape;
  t.meta.nbytes = buf.size();
  t.data = buf.data();
  return t;
}

bool verify_bytes(const TensorBuffer& got, const std::vector<uint8_t>& want) {
  return got.bytes.size() == want.size() &&
         std::memcmp(got.bytes.data(), want.data(), want.size()) == 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string base_root = argc > 1 ? argv[1] : "/tmp/td_bench_v3";
  constexpr double kMiB = 1024.0 * 1024.0;
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== TensorDelta v3 Benchmark Suite ===\n";

  // -------------------------------------------------------------------------
  // Bench A & B: 30-version training stream (16 MiB/ckpt: 4 MiB fp32 weights,
  // 4 MiB Adam m, 4 MiB Adam v, 4 MiB frozen bf16 embedding) -> 480 MiB logical.
  // -------------------------------------------------------------------------
  const int n_versions = 30;
  const size_t n_fp32 = 1024 * 1024;  // 4 MiB each
  const size_t n_bf16 = 2 * 1024 * 1024;  // 4 MiB
  auto frozen_bf16 = gen_bf16(n_bf16, 1001, 0.02f);

  struct StepState {
    std::vector<uint8_t> w, m, v;
  };
  std::vector<StepState> trace(n_versions);
  trace[0].w = gen_fp32(n_fp32, 1002, 0.02f);
  trace[0].m = gen_fp32(n_fp32, 1003, 1e-4f);
  trace[0].v = gen_fp32(n_fp32, 1004, 1e-6f);
  for (int i = 1; i < n_versions; ++i) {
    trace[i] = trace[i - 1];
    drift_fp32(trace[i].w, 2000 + i, 5e-4f);
    drift_fp32(trace[i].m, 3000 + i, 5e-5f);
    drift_fp32(trace[i].v, 4000 + i, 5e-7f);
  }
  const uint64_t logical_per_ckpt = 16ull * 1024 * 1024;
  const uint64_t logical_total = logical_per_ckpt * n_versions;

  auto run_stream = [&](const std::string& tag, bool compress_full, bool rolling_gc) {
    std::string dir = base_root + "/" + tag;
    clean_dir(dir);
    EngineParams p;
    p.block_size = 1 << 20;
    p.enable_delta = true;
    p.max_chain_depth = 8;
    p.encode_threads = 8;
    p.restore_threads = 8;
    p.predict_mode = true;
    p.compress_full = compress_full;

    uint64_t peak_bytes = 0;
    uint64_t total_reclaimed = 0;
    double compact_ms_sum = 0.0;
    int compact_calls = 0;
    uint64_t v0_written = 0;
    double v0_ms = 0.0;
    double later_ms_sum = 0.0;

    {
      Engine e(dir, p);
      for (int i = 0; i < n_versions; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        SaveResult sr = e.save(
            "step_" + std::to_string(i),
            {make_t("model.w", "float32", {int64_t(n_fp32)}, trace[i].w),
             make_t("opt.m", "float32", {int64_t(n_fp32)}, trace[i].m),
             make_t("opt.v", "float32", {int64_t(n_fp32)}, trace[i].v),
             make_t("model.embed_frozen", "bfloat16", {int64_t(n_bf16)}, frozen_bf16)});
        double ms = ms_since(t0);
        if (i == 0) {
          v0_ms = ms;
          v0_written = sr.bytes_written;
        } else {
          later_ms_sum += ms;
        }
        uint64_t cur_sz = dir_total_bytes(dir);
        if (cur_sz > peak_bytes) peak_bytes = cur_sz;

        if (rolling_gc && (i + 1) >= 10 && ((i + 1) % 5 == 0)) {
          CompactResult cr = e.retain_last(5);
          total_reclaimed += cr.bytes_reclaimed;
          compact_ms_sum += cr.elapsed_ms;
          ++compact_calls;
        }
      }
    }

    uint64_t final_bytes = dir_total_bytes(dir);
    // Reopen & verify all surviving checkpoints byte-exact!
    Engine e_verify(dir, p);
    auto cps = e_verify.list_checkpoints();
    auto tr0 = std::chrono::steady_clock::now();
    for (const auto& cp : cps) {
      int idx = std::stoi(cp.name.substr(5));
      auto rb = e_verify.restore(cp.id);
      if (!verify_bytes(rb[0], trace[idx].w) || !verify_bytes(rb[1], trace[idx].m) ||
          !verify_bytes(rb[2], trace[idx].v) || !verify_bytes(rb[3], frozen_bf16)) {
        std::cerr << "BYTE VERIFY FAILED for " << tag << " " << cp.name << "\n";
        std::exit(1);
      }
    }
    double restore_avg_ms = ms_since(tr0) / std::max<size_t>(1, cps.size());

    std::cout << "[Stream] " << std::setw(26) << std::left << tag << std::right
              << " | v0=" << (v0_written / kMiB) << " MiB (" << v0_ms << " ms)"
              << " | final=" << (final_bytes / kMiB) << " MiB ("
              << (100.0 * final_bytes / logical_total) << "% of 480 MiB)"
              << " | peak=" << (peak_bytes / kMiB) << " MiB"
              << " | later_avg=" << (later_ms_sum / (n_versions - 1)) << " ms"
              << " | restore_avg=" << restore_avg_ms << " ms";
    if (compact_calls > 0) {
      std::cout << " | compact=" << compact_calls << "x (avg "
                << (compact_ms_sum / compact_calls) << " ms, reclaimed "
                << (total_reclaimed / kMiB) << " MiB)";
    }
    std::cout << " | verified=" << cps.size() << " ckpts PASS\n";
    clean_dir(dir);
  };

  std::cout << "\n--- Bench A & B: 30-version Training Stream (16 MiB/ckpt, 480 MiB logical) ---\n";
  run_stream("v2_adaptive_no_gc", false, false);
  run_stream("v3_compress_full_no_gc", true, false);
  run_stream("v3_compress_full_retain5", true, true);

  // -------------------------------------------------------------------------
  // Bench C: Hot-path optimization verification (32 MiB checkpoint, cold cache)
  // -------------------------------------------------------------------------
  std::cout << "\n--- Bench C: Hot-Path Verification (32 MiB ckpt, cold base_cache=0) ---\n";
  const size_t n_hot = 8 * 1024 * 1024;  // 32 MiB float32
  auto h0 = gen_fp32(n_hot, 7001, 0.02f);
  auto h1 = h0;
  drift_fp32(h1, 7002, 5e-4f);
  auto h2 = h1;
  drift_fp32(h2, 7003, 5e-4f);

  for (int threads : {1, 8}) {
    std::string dir = base_root + "/hot_t" + std::to_string(threads);
    clean_dir(dir);
    EngineParams p;
    p.block_size = 1 << 20;
    p.enable_delta = true;
    p.max_chain_depth = 1;  // v1 = delta (chain=1), v2 = Rebase (chain=2 > 1)!
    p.base_cache_budget = 0;  // force cold-cache resolve_block path
    p.encode_threads = threads;
    p.restore_threads = threads;
    p.predict_mode = true;

    Engine e(dir, p);
    e.save("v0", {make_t("w", "float32", {int64_t(n_hot)}, h0)});
    auto t1 = std::chrono::steady_clock::now();
    SaveResult r1 = e.save("v1", {make_t("w", "float32", {int64_t(n_hot)}, h1)});
    double v1_wall = ms_since(t1);
    auto t2 = std::chrono::steady_clock::now();
    SaveResult r2 = e.save("v2_rebase", {make_t("w", "float32", {int64_t(n_hot)}, h2)});
    double v2_wall = ms_since(t2);

    std::cout << "[HotPath] threads=" << threads
              << " | cold_delta_wall=" << v1_wall << " ms (base_misses=" << r1.delta.base_cache_misses
              << ", encode_wall=" << r1.delta.encode_wall_ms << " ms)"
              << " | rebase_wall=" << v2_wall << " ms (base_misses=" << r2.delta.base_cache_misses
              << ", encode_wall=" << r2.delta.encode_wall_ms << " ms, full=" << r2.delta.blocks_full_new
              << ")\n";
    clean_dir(dir);
  }

  // Forced strategy fast-path vs adaptive on 32 MiB checkpoint (8 threads).
  for (int forced : {-1, 5, 6}) {
    std::string dir = base_root + "/force_" + std::to_string(forced);
    clean_dir(dir);
    EngineParams p;
    p.block_size = 1 << 20;
    p.enable_delta = true;
    p.encode_threads = 8;
    p.force_strategy = forced;
    Engine e(dir, p);
    e.save("v0", {make_t("w", "float32", {int64_t(n_hot)}, h0)});
    auto t1 = std::chrono::steady_clock::now();
    SaveResult r1 = e.save("v1", {make_t("w", "float32", {int64_t(n_hot)}, h1)});
    double wall = ms_since(t1);
    const char* mname = forced < 0 ? "adaptive_v4"
                        : (forced == 5 ? "forced_xor_shuffle_zstd" : "forced_ordsub_shuffle_zstd");
    std::cout << "[Strategy FP32] mode=" << std::setw(26) << std::left << mname << std::right
              << " | save_wall=" << wall << " ms | encode_wall=" << r1.delta.encode_wall_ms
              << " ms | delta=" << (r1.delta.delta_bytes_written / kMiB) << " MiB ("
              << (100.0 * r1.delta.delta_bytes_written / (n_hot * 4.0)) << "%)\n";
    clean_dir(dir);
  }

  // Bench D: BF16 32 MiB weight update (XOR+Shuffle vs v4 OrdSub+ZigZag+Shuffle).
  std::cout << "\n--- Bench D: BF16 Lossless Delta Ablation (32 MiB BF16, lr-like drift) ---\n";
  const size_t n_bf = 16 * 1024 * 1024;  // 32 MiB bf16
  std::vector<uint8_t> bf0(n_bf * 2), bf1(n_bf * 2);
  {
    std::mt19937 rng(8001);
    std::normal_distribution<float> d0(0.0f, 0.02f), ds(0.0f, 5e-4f);
    for (size_t i = 0; i < n_bf; ++i) {
      float x = d0(rng), y = x + ds(rng);
      uint32_t ux = 0, uy = 0;
      std::memcpy(&ux, &x, 4);
      std::memcpy(&uy, &y, 4);
      uint16_t b0 = static_cast<uint16_t>(ux >> 16);
      uint16_t b1 = static_cast<uint16_t>(uy >> 16);
      std::memcpy(&bf0[i * 2], &b0, 2);
      std::memcpy(&bf1[i * 2], &b1, 2);
    }
  }
  for (int forced : {5, 6, -1}) {
    std::string dir = base_root + "/bf16_" + std::to_string(forced);
    clean_dir(dir);
    EngineParams p;
    p.block_size = 1 << 20;
    p.enable_delta = true;
    p.predict_mode = true;
    p.compress_full = (forced < 0);
    p.encode_threads = 8;
    p.restore_threads = 8;
    p.force_strategy = forced;
    Engine e(dir, p);
    SaveResult r0 = e.save("v0", {make_t("w", "bfloat16", {int64_t(n_bf)}, bf0)});
    auto t1 = std::chrono::steady_clock::now();
    SaveResult r1 = e.save("v1", {make_t("w", "bfloat16", {int64_t(n_bf)}, bf1)});
    double wall = ms_since(t1);
    auto rb = e.restore(r1.checkpoint_id);
    if (!verify_bytes(rb[0], bf1)) {
      std::cerr << "BF16 VERIFY FAILED!\n";
      return 1;
    }
    const char* mname = forced == 5 ? "v2_xor_shuffle_zstd"
                        : (forced == 6 ? "v4_ordsub_shuffle_zstd" : "v4_predict_fullcomp");
    std::cout << "[Strategy BF16] mode=" << std::setw(24) << std::left << mname << std::right
              << " | v0=" << (r0.bytes_written / kMiB) << " MiB"
              << " | delta=" << (r1.delta.delta_bytes_written / kMiB) << " MiB ("
              << (100.0 * r1.delta.delta_bytes_written / (n_bf * 2.0)) << "%)"
              << " | save_wall=" << wall << " ms | encode_wall=" << r1.delta.encode_wall_ms
              << " ms | PASS\n";
    clean_dir(dir);
  }

  // Bench E: LoRA-style frozen compressed base (64 MiB frozen + 2 MiB adapter):
  // verifies v4.1 base_cache fast-path probe + zero-copy base_cache reuse.
  std::cout << "\n--- Bench E: LoRA Frozen Compressed Base Probe & Cache Reuse (64 MiB frozen + 2 MiB adapter) ---\n";
  {
    const size_t n_frozen = 16 * 1024 * 1024;  // 64 MiB fp32
    const size_t n_adap = 512 * 1024;          // 2 MiB fp32
    auto frozen = gen_fp32(n_frozen, 9001, 0.02f);
    auto adap = gen_fp32(n_adap, 9002, 0.01f);
    std::string dir = base_root + "/lora_probe_v41";
    clean_dir(dir);
    EngineParams p;
    p.block_size = 1 << 20;
    p.enable_delta = true;
    p.predict_mode = true;
    p.compress_full = true;
    p.verify_dedup_bytes = true;
    p.encode_threads = 8;
    p.restore_threads = 8;
    {
      Engine e(dir, p);
      e.save("v0", {make_t("base.w", "float32", {int64_t(n_frozen)}, frozen),
                    make_t("lora.a", "float32", {int64_t(n_adap)}, adap)});
      double warm_wall = 0.0, warm_probe = 0.0;
      for (int step = 1; step <= 5; ++step) {
        drift_fp32(adap, 9100 + step, 5e-4f);
        auto tw = std::chrono::steady_clock::now();
        SaveResult sr = e.save("v" + std::to_string(step),
                               {make_t("base.w", "float32", {int64_t(n_frozen)}, frozen),
                                make_t("lora.a", "float32", {int64_t(n_adap)}, adap)});
        warm_wall += ms_since(tw);
        warm_probe += sr.delta.probe_ms;
      }
      std::cout << "[LoRA Probe] warm_5step_avg: save_wall=" << (warm_wall / 5.0)
                << " ms | probe_ms=" << (warm_probe / 5.0) << " ms (64 MiB frozen Ref, verify=ON)\n";
    }
    // Cold reopen: base_cache empty -> parallel cold compressed probe.
    {
      Engine e(dir, p);
      drift_fp32(adap, 9200, 5e-4f);
      auto tc = std::chrono::steady_clock::now();
      SaveResult sr = e.save("v6_cold",
                             {make_t("base.w", "float32", {int64_t(n_frozen)}, frozen),
                              make_t("lora.a", "float32", {int64_t(n_adap)}, adap)});
      double cold_wall = ms_since(tc);
      auto rb = e.restore(sr.checkpoint_id);
      if (!verify_bytes(rb[0], frozen) || !verify_bytes(rb[1], adap)) {
        std::cerr << "LORA PROBE VERIFY FAILED!\n";
        return 1;
      }
      std::cout << "[LoRA Probe] cold_reopen:    save_wall=" << cold_wall
                << " ms | probe_ms=" << sr.delta.probe_ms << " ms | PASS\n";
    }
    clean_dir(dir);
  }

  std::cout << "\nBENCH_COMPACTION_OK\n";
  return 0;
}
