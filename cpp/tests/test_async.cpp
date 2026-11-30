// TensorDelta - test_async
// Phase 3 acceptance: async writer correctness + crash recovery.
#include "async_writer.hpp"
#include "engine.hpp"

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = "/data5/ddong/TensorDelta/data/td_test_async_" + tag;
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

EngineParams make_params(uint64_t bs) {
  EngineParams p;
  p.block_size = bs;
  p.enable_delta = true;
  return p;
}

}  // namespace

// Staging returns fast (memcpy only) and await returns durable results.
static void test_stage_await_roundtrip() {
  std::string root = fresh_root("roundtrip");
  const size_t n = 32 * 1024 * 1024;  // 32 MiB: writes are slow enough to poll
  auto v1 = gen(n, 1);
  auto v2 = v1;
  v2[123456] ^= 0xFF;

  Engine engine(root, make_params(1024 * 1024));
  AsyncWriter aw(engine);

  double stage_ms = -1;
  auto h1 = aw.stage("s1", {make_tensor("w", v1)}, 0, &stage_ms);
  CHECK_LT(stage_ms, 200.0);  // memcpy of 32 MiB, far below write+fsync time

  // Not durable immediately (worker still writing). Poll a few times.
  int polls = 0;
  while (!aw.durable(h1) && polls < 5000) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ++polls;
  }
  CHECK(aw.durable(h1));

  auto h2 = aw.stage("s2", {make_tensor("w", v2)});
  SaveResult r2 = aw.await(h2);
  CHECK_EQ(r2.checkpoint_id, uint64_t(2));
  CHECK_EQ(r2.blocks_dedup, n / (1024 * 1024) - 1);  // all blocks Ref except the changed one

  auto rb = engine.restore(2);
  CHECK(bytes_equal(rb[0], v2));
}

// Multiple staged checkpoints serialize correctly.
static void test_multiple_versions() {
  std::string root = fresh_root("multi");
  Engine engine(root, make_params(256 * 1024));
  AsyncWriter aw(engine);
  {
    AsyncWriter aw2(engine);  // two writers on one engine: serialized by engine lock
    std::vector<AsyncWriter::Handle> hs;
    for (int i = 0; i < 6; ++i) {
      auto buf = gen(256 * 1024, 10 + i);
      auto h = (i % 2 ? aw : aw2).stage("s" + std::to_string(i),
                                        {make_tensor("w", buf)});
      hs.push_back(h);
    }
    for (auto& h : hs) aw.await(h);
  }
  auto cps = engine.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(6));
  // Two writers enqueue concurrently: committed order is arbitrary, so match
  // by checkpoint NAME, not position.
  for (const auto& cp : cps) {
    int i = std::stoi(cp.name.substr(1));
    auto expect = gen(256 * 1024, 10 + i);
    auto rb = engine.restore(cp.id);
    CHECK(bytes_equal(rb[0], expect));
  }
}

// Worker errors propagate to await.
static void test_error_propagation() {
  std::string root = fresh_root("err");
  auto v1 = gen(256 * 1024, 21);
  Engine engine(root, make_params(256 * 1024));
  auto w = make_tensor("w", v1);
  engine.save("s1", {w});

  // Make the content dir read-only: new segment creation must fail.
  std::string blocks = root + "/blocks";
  CHECK(::chmod(blocks.c_str(), 0555) == 0);

  {
    AsyncWriter aw(engine);
    auto v2 = gen(256 * 1024, 22);
    auto h = aw.stage("s2", {make_tensor("w", v2)});
    bool threw = false;
    try {
      aw.await(h);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw);
    // P0 fix regression: a FAILED job must NOT be reported durable.
    CHECK(!aw.durable(h));
  }
  CHECK(::chmod(blocks.c_str(), 0755) == 0);

  // Store still consistent: last committed checkpoint restores.
  auto rb = engine.restore(1);
  CHECK(bytes_equal(rb[0], v1));

  // After a failed job, the writer still accepts and completes new work.
  {
    AsyncWriter aw(engine);
    auto v3 = gen(256 * 1024, 23);
    auto h3 = aw.stage("s3", {make_tensor("w", v3)});
    auto r3 = aw.await(h3);
    CHECK(aw.durable(h3));
    CHECK(bytes_equal(engine.restore(r3.checkpoint_id)[0], v3));
  }
}

// Crash mid-write: staged job vanishes, committed history stays intact.
static void test_crash_recovery() {
  std::string root = fresh_root("crash");
  const size_t n = 256 * 1024 * 1024;  // 256 MiB: write takes seconds

  auto v1 = gen(n, 31);
  EngineParams p = make_params(1024 * 1024);
  {
    Engine engine(root, p);
    engine.save("committed", {make_tensor("w", v1)});
  }

  pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    // Child: stage a big checkpoint and die mid-write (worker thread killed
    // abruptly by _exit; nothing after this line is guaranteed to run).
    Engine child_engine(root, p);
    AsyncWriter aw(child_engine);
    auto v2 = gen(n, 32);
    aw.stage("staged_and_killed", {make_tensor("w", v2)});
    ::_exit(9);  // hard exit, no atexit handlers, no thread join
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 9);

  // Parent reopens: manifest must show only the committed checkpoint.
  Engine engine(root, p);
  auto cps = engine.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(1));
  CHECK_EQ(cps[0].name, std::string("committed"));
  auto rb = engine.restore(cps[0].id);
  CHECK(bytes_equal(rb[0], v1));
}

// Drain semantics.
static void test_drain() {
  std::string root = fresh_root("drain");
  Engine engine(root, make_params(256 * 1024));
  {
    AsyncWriter aw(engine);
    for (int i = 0; i < 5; ++i) {
      auto buf = gen(512 * 1024, 40 + i);
      aw.stage("s" + std::to_string(i), {make_tensor("w", buf)});
    }
    aw.drain();
    CHECK_EQ(aw.in_flight(), size_t(0));
  }  // destructor also drains
  CHECK_EQ(engine.list_checkpoints().size(), size_t(5));
}

// P0-B regression: queue_depth bounds OUTSTANDING jobs (running + queued),
// never exceeded even with a slow worker.
static void test_outstanding_bound() {
  std::string root = fresh_root("bound");
  Engine engine(root, make_params(1024 * 1024));
  AsyncConfig cfg;
  cfg.queue_depth = 2;
  AsyncWriter aw(engine, cfg);
  std::vector<AsyncWriter::Handle> hs;
  for (int i = 0; i < 4; ++i) {
    auto buf = gen(16 << 20, 60 + i);  // 16 MiB each: worker stays busy
    auto h = aw.stage("s" + std::to_string(i), {make_tensor("w", buf)});
    hs.push_back(h);
    // The stage() call blocks until outstanding < depth, then enqueues:
    // right after returning, outstanding == depth exactly.
    CHECK(aw.in_flight() <= size_t(2));
  }
  aw.drain();
  CHECK_EQ(aw.in_flight(), size_t(0));
  for (int i = 0; i < 4; ++i) {
    auto expect = gen(16 << 20, 60 + i);
    CHECK(bytes_equal(engine.restore(hs[i].seq())[0], expect));
  }
}

// P0-B scenario 5: destroying the writer with a job still running must
// drain it (checkpoint committed) rather than lose the staged data.
static void test_destructor_drains_running_job() {
  std::string root = fresh_root("dtor");
  auto v1 = gen(32 << 20, 80);
  EngineParams p = make_params(1024 * 1024);
  {
    Engine engine(root, p);
    {
      AsyncWriter aw(engine);
      aw.stage("staged_before_destroy", {make_tensor("w", v1)});
      // no drain, no await: destructor must finish the job
    }
    // engine still open here: checkpoint must be visible immediately
    auto cps = engine.list_checkpoints();
    CHECK_EQ(cps.size(), size_t(1));
    CHECK(bytes_equal(engine.restore(cps[0].id)[0], v1));
  }
}

int main() {
  int rc = 0;
  auto step = [](const char* name) { std::fprintf(stderr, "[enter %s]\n", name); };
  rc |= run_suite("test_async", [&] {
    step("stage_await_roundtrip");
    test_stage_await_roundtrip();
    step("multiple_versions");
    test_multiple_versions();
    step("error_propagation");
    test_error_propagation();
    step("crash_recovery");
    test_crash_recovery();
    step("drain");
    test_drain();
    step("outstanding_bound");
    test_outstanding_bound();
    step("destructor_drains");
    test_destructor_drains_running_job();
  });
  return rc;
}
