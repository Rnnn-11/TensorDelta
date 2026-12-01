// TensorDelta - test_longrun_memory
// Round 5.1 acceptance: long-run memory stability of the async writer
// after the Round 5 memory-accumulation fix.
//
// Protocol (per AsyncConfig::queue_depth in {1, 2, 4}):
//   - 1000 consecutive checkpoints, fixed 4 MiB TensorBuffer per checkpoint;
//   - checkpoint i = checkpoint 0 with deterministic byte flips applied
//     (position p_j = (j * 1048583) % n, flipped in order j < i) so expected
//     content can be REGENERATED at verification time without holding
//     snapshots (snapshot memory would pollute the RSS measurement);
//   - per save: sample VmRSS / VmHWM (from /proc/self/status) and
//     in_flight() -> CSV;
//   - acceptance (asserted):
//       * in_flight() <= queue_depth at every sample;
//       * RSS linear slope over the run < 100 KB/checkpoint (a leak of the
//         4 MiB buffers would show ~4096 KB/checkpoint);
//       * every checkpoint restores byte-exact after reopen;
//   - failure-path memory: repeated failed stages must not grow RSS and must
//     release capacity slots (in_flight returns to 0);
//   - copy-failure path: an impossible-to-allocate tensor must release the
//     reserved slot and leave the writer usable.
#include "async_writer.hpp"
#include "engine.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

constexpr size_t kTensorBytes = 4u << 20;  // 4 MiB fixed-size buffer
constexpr int kSaves = 1000;

EngineParams make_params() {
  EngineParams p;
  p.block_size = 1 << 20;
  p.enable_delta = false;  // focus: async writer memory, not delta encoding
  return p;
}

std::string fresh_root(const std::string& tag) {
  std::string root = "/data5/ddong/TensorDelta/data/td_longrun_" + tag;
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

size_t flip_pos(int j, size_t n) { return (static_cast<size_t>(j) * 1048583u) % n; }

// Expected content of checkpoint i: v0 with flips 0..i-1 applied.
std::vector<uint8_t> expected_at(const std::vector<uint8_t>& v0, int i) {
  std::vector<uint8_t> v = v0;
  for (int j = 0; j < i; ++j) v[flip_pos(j, v.size())] ^= 0xFF;
  return v;
}

bool bytes_equal(const TensorBuffer& b, const std::vector<uint8_t>& ref) {
  return b.bytes.size() == ref.size() &&
         std::memcmp(b.bytes.data(), ref.data(), ref.size()) == 0;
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

// VmRSS / VmHWM in KiB from /proc/self/status (Linux-only; this project
// targets Ubuntu servers).
struct MemStatus {
  long vm_rss_kb = -1;
  long vm_hwm_kb = -1;
};
MemStatus read_mem_status() {
  MemStatus m;
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.compare(0, 6, "VmRSS:") == 0)
      m.vm_rss_kb = std::atol(line.c_str() + 6);
    else if (line.compare(0, 6, "VmHWM:") == 0)
      m.vm_hwm_kb = std::atol(line.c_str() + 6);
  }
  CHECK(m.vm_rss_kb >= 0);  // measurement must actually work
  CHECK(m.vm_hwm_kb >= 0);
  return m;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Ordinary least squares slope of y over x (KB per checkpoint).
double linear_slope(const std::vector<double>& x, const std::vector<double>& y) {
  const size_t n = x.size();
  if (n < 2) return 0.0;
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (size_t i = 0; i < n; ++i) {
    sx += x[i];
    sy += y[i];
    sxx += x[i] * x[i];
    sxy += x[i] * y[i];
  }
  double denom = n * sxx - sx * sx;
  if (denom == 0) return 0.0;
  return (n * sxy - sx * sy) / denom;
}

// The long-run scenario for one queue_depth. Returns the RSS slope
// (KB per checkpoint) for assertion by the caller.
double run_long_run(const std::string& root, int depth, const std::string& csv_path) {
  std::ofstream csv(csv_path);
  csv << "idx,in_flight,rss_kb,hwm_kb,save_ms\n";

  auto v0 = gen(kTensorBytes, 1);
  std::vector<uint8_t> cur = v0;

  EngineParams p = make_params();
  AsyncConfig cfg;
  cfg.queue_depth = static_cast<size_t>(depth);
  std::vector<double> xs, rsss;
  std::vector<AsyncWriter::Handle> handles;  // hold all handles: exercised path
  handles.reserve(kSaves);

  int hwm_reported = 0;
  {
    Engine engine(root, p);
    AsyncWriter aw(engine, cfg);
    for (int i = 0; i < kSaves; ++i) {
      if (i > 0) cur[flip_pos(i - 1, kTensorBytes)] ^= 0xFF;  // advance content
      double stage_ms = 0;
      auto h = aw.stage("ck_" + std::to_string(i),
                        {make_tensor("w", cur)}, 0, &stage_ms);
      handles.push_back(h);

      // No drain/await: lets the pipeline reach steady state. Before staging
      // the NEXT checkpoint the queue is necessarily at capacity again, so
      // sampling here sees the bounded steady state.
      MemStatus m = read_mem_status();
      hwm_reported = static_cast<int>(m.vm_hwm_kb);
      csv << i << "," << aw.in_flight() << "," << m.vm_rss_kb << "," << m.vm_hwm_kb << ","
          << stage_ms << "\n";
      xs.push_back(static_cast<double>(i));
      rsss.push_back(static_cast<double>(m.vm_rss_kb));
      (void)hwm_reported;
    }
    csv.close();

    // Durability catch-up.
    aw.drain();
    CHECK_EQ(aw.in_flight(), size_t(0));
  }

  // Acceptance 1: outstanding_ never exceeded queue_depth. Sampled per save
  // above; assert the CSV never shows a violation.
  {
    std::ifstream in(csv_path);
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
      // idx,in_flight,...
      size_t c1 = line.find(',');
      size_t c2 = line.find(',', c1 + 1);
      int fl = std::atoi(line.substr(c1 + 1, c2 - c1 - 1).c_str());
      CHECK(fl <= depth);
    }
  }

  // Acceptance 2: RSS slope must be near zero. A leak of the 4 MiB payload
  // per checkpoint would produce a slope of ~4096 KB/save.
  double slope = linear_slope(xs, rsss);
  std::cout << "  [depth=" << depth << "] rss slope = " << slope << " KB/checkpoint, "
            << "VmHWM = " << hwm_reported << " KB\n";
  CHECK_LT(slope, 100.0);  // generous vs the 4096 KB/checkpoint leak signature

  // Acceptance 3: EVERY checkpoint restores byte-exact after reopen.
  {
    Engine e(root, p);
    auto cps = e.list_checkpoints();
    CHECK_EQ(cps.size(), size_t(kSaves));
    for (int i = 0; i < kSaves; ++i) {
      auto expect = expected_at(v0, i);
      CHECK(bytes_equal(e.restore(cps[i].id)[0], expect));
    }
  }
  return slope;
}

}  // namespace

// 1000 consecutive checkpoints at queue_depth = 1, 2, 4.
static void test_long_run_all_depths() {
  for (int depth : {1, 2, 4}) {
    std::string root = fresh_root("d" + std::to_string(depth));
    std::string csv = "/data5/ddong/TensorDelta/results/longrun_memory_d" +
                      std::to_string(depth) + ".csv";
    std::cout << "[long-run] depth=" << depth << " starting (" << kSaves
              << " checkpoints, " << (kTensorBytes >> 20) << " MiB each)\n";
    double slope = run_long_run(root, depth, csv);
    CHECK_LT(slope, 100.0);
  }
}

// Failed saves must release payload memory and capacity slots.
static void test_failed_jobs_release_memory() {
  std::string root = fresh_root("failmem");
  auto v1 = gen(8 << 20, 10);
  Engine engine(root, make_params());
  engine.save("committed", {make_tensor("w", v1)});

  std::string blocks = root + "/blocks";
  CHECK(::chmod(blocks.c_str(), 0555) == 0);

  MemStatus before = read_mem_status();
  {
    AsyncConfig cfg;
    cfg.queue_depth = 2;
    AsyncWriter aw(engine, cfg);
    for (int i = 0; i < 30; ++i) {
      auto big = gen(8 << 20, 100 + i);
      auto h = aw.stage("failing_" + std::to_string(i), {make_tensor("w", big)});
      bool threw = false;
      try {
        aw.await(h);
      } catch (const std::exception&) {
        threw = true;
      }
      CHECK(threw);
      CHECK(!aw.durable(h));  // failed is not durable (P0 regression)
    }
    aw.drain();
    CHECK_EQ(aw.in_flight(), size_t(0));
  }
  CHECK(::chmod(blocks.c_str(), 0755) == 0);
  MemStatus after = read_mem_status();
  // 30 x 8 MiB leaked buffers would be ~240 MiB RSS growth. Allow 32 MiB
  // for allocator retention and unrelated noise.
  CHECK_LT(after.vm_rss_kb - before.vm_rss_kb, 32 * 1024);

  // Writer still works.
  auto v2 = gen(8 << 20, 200);
  {
    AsyncWriter aw(engine);
    auto h = aw.stage("after_failures", {make_tensor("w", v2)});
    auto r = aw.await(h);
    CHECK_EQ(r.checkpoint_id, uint64_t(2));
  }
  CHECK(bytes_equal(engine.restore(2)[0], v2));
}

// Impossible-to-copy tensor: the reserved slot must be released and the
// writer must remain usable (release path + lifecycle).
static void test_stage_copy_failure_releases_slot() {
  std::string root = fresh_root("copyfail");
  Engine engine(root, make_params());
  {
    AsyncConfig cfg;
    cfg.queue_depth = 1;
    AsyncWriter aw(engine, cfg);
    std::vector<uint8_t> tiny = gen(1024, 1);
    auto ok = aw.stage("seed", {make_tensor("w", tiny)});
    aw.drain();
    CHECK(aw.durable(ok));

    // size_t near-overflow: resize throws length_error/bad_alloc.
    std::vector<uint8_t> bogus(1024);
    TensorData t;
    t.meta.name = "huge";
    t.meta.dtype = "float32";
    t.meta.shape = {static_cast<int64_t>(1) << 40};
    t.meta.nbytes = static_cast<uint64_t>(1) << 62;  // ~4 EiB
    t.data = bogus.data();
    bool threw = false;
    try {
      aw.stage("huge", {t});
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw);
    CHECK_EQ(aw.in_flight(), size_t(0));  // reserved slot released

    // Writer fully usable afterwards.
    auto h = aw.stage("after_huge", {make_tensor("w", tiny)});
    aw.await(h);
    CHECK(aw.durable(h));
  }
  // "seed" and "after_huge" committed; "huge" threw before staging = 2 total.
  CHECK_EQ(engine.list_checkpoints().size(), size_t(2));
}

// Multi-producer concurrency: outstanding_ bound holds, all jobs committed,
// every checkpoint restores byte-exact.
static void test_multi_producer_memory_bound() {
  std::string root = fresh_root("multiprod");
  Engine engine(root, make_params());
  AsyncConfig cfg;
  cfg.queue_depth = 2;
  AsyncWriter aw(engine, cfg);

  constexpr int kProducers = 4;
  constexpr int kPerProducer = 25;
  std::vector<std::thread> producers;
  std::vector<AsyncWriter::Handle> handles[kProducers];
  std::atomic<int> max_in_flight{0};
  std::atomic<bool> stop_sampler{false};
  std::vector<std::vector<uint8_t>> payloads;

  for (int p = 0; p < kProducers; ++p) {
    for (int i = 0; i < kPerProducer; ++i) {
      payloads.push_back(gen(1 << 20, 1000 + p * 100 + i));
    }
  }

  std::thread sampler([&] {
    while (!stop_sampler.load()) {
      int f = static_cast<int>(aw.in_flight());
      int prev = max_in_flight.load();
      while (f > prev && !max_in_flight.compare_exchange_weak(prev, f)) {
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });

  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p] {
      for (int i = 0; i < kPerProducer; ++i) {
        int idx = p * kPerProducer + i;
        auto h = aw.stage("p" + std::to_string(p) + "_" + std::to_string(i),
                          {make_tensor("w", payloads[idx])});
        handles[p].push_back(h);
      }
    });
  }
  for (auto& t : producers) t.join();
  aw.drain();
  stop_sampler = true;
  sampler.join();

  CHECK(max_in_flight.load() <= 2);              // acceptance: bound holds
  CHECK_EQ(aw.in_flight(), size_t(0));
  auto cps = engine.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(kProducers * kPerProducer));
  // Byte-exact restore of every checkpoint.
  for (auto& cp : cps) {
    int p = std::stoi(cp.name.substr(1, cp.name.find('_') - 1));
    int i = std::stoi(cp.name.substr(cp.name.rfind('_') + 1));
    int idx = p * kPerProducer + i;
    CHECK(bytes_equal(engine.restore(cp.id)[0], payloads[idx]));
  }
}

int main() {
  int rc = 0;
  rc |= run_suite("test_longrun_memory", [] {
    std::cout << "[long-run] total estimated time: 5-10 minutes\n";
    test_long_run_all_depths();
    test_failed_jobs_release_memory();
    test_stage_copy_failure_releases_slot();
    test_multi_producer_memory_bound();
  });
  return rc;
}
