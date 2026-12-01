// TensorDelta - test_eintr
// P0 regression (review round 7): read_exact() must retry EINTR instead of
// treating it as a failed read. The old code conflated {EOF, EINTR, real I/O
// error} into "torn tail", so a signal-interrupted pread during the open-time
// segment scan could ftruncate VALID committed data.
//
// Test: install a SIGALRM handler WITHOUT SA_RESTART and arm a high-frequency
// interval timer, then repeatedly reopen the store (each open scans every
// segment entry via pread) and restore. All committed data must survive every
// reopen byte-exact. The handler counts delivered signals so the test can
// report actual interruption coverage.
#include "engine.hpp"

#include <signal.h>
#include <sys/time.h>
#include <sys/stat.h>

#include <atomic>
#include <cstring>
#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::atomic<int> g_signals{0};

void alarm_handler(int) { g_signals.fetch_add(1, std::memory_order_relaxed); }

std::string fresh_root() {
  std::string root = "/data5/ddong/TensorDelta/data/td_eintr";
  (void)system(("rm -rf " + root).c_str());
  return root;
}

std::vector<uint8_t> gen(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  return v;
}

}  // namespace

static void test_reopen_under_signal_barrage() {
  std::string root = fresh_root();
  const size_t n = 8 << 20;  // 8 MiB -> 8 blocks of 1 MiB per checkpoint
  auto v1 = gen(n, 1);
  auto v2 = v1;
  v2[123456] ^= 0xFF;
  v2[n - 7] ^= 0x0F;

  EngineParams p;
  p.block_size = 1 << 20;
  p.enable_delta = true;
  {
    Engine e(root, p);
    TensorData t1{"w", "float32", {int64_t(n / 4)}, n, v1.data()};
    TensorData t2{"w", "float32", {int64_t(n / 4)}, n, v2.data()};
    e.save("v1", {t1});
    e.save("v2", {t2});
  }

  // Arm an interrupting timer: handler installed via sigaction WITHOUT
  // SA_RESTART, so pread returns EINTR when the signal lands mid-read.
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = alarm_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // deliberately no SA_RESTART
  CHECK(::sigaction(SIGALRM, &sa, nullptr) == 0);
  struct itimerval tv;
  tv.it_interval.tv_sec = 0;
  tv.it_interval.tv_usec = 30;   // 30 us -> very high frequency
  tv.it_value = tv.it_interval;
  CHECK(::setitimer(ITIMER_REAL, &tv, nullptr) == 0);

  int interrupts_seen = 0;
  for (int i = 0; i < 60; ++i) {
    Engine e(root, p);  // open-time segment scan runs under signal barrage
    auto rb2 = e.restore(2);
    auto rb1 = e.restore(1);
    CHECK(rb2.size() == 1 && std::memcmp(rb2[0].bytes.data(), v2.data(), n) == 0);
    CHECK(rb1.size() == 1 && std::memcmp(rb1[0].bytes.data(), v1.data(), n) == 0);
    CHECK_EQ(e.list_checkpoints().size(), size_t(2));
  }
  interrupts_seen = g_signals.load();

  // Disarm before finishing.
  struct itimerval off = {{0, 0}, {0, 0}};
  CHECK(::setitimer(ITIMER_REAL, &off, nullptr) == 0);
  ::signal(SIGALRM, SIG_DFL);

  std::printf("  signal interruptions delivered during test: %d\n", interrupts_seen);
  // The invariant is unconditional (data must survive regardless); the
  // counter is reported for coverage transparency. Even 0 interruptions on
  // a quiet machine leaves this as a standing regression net.
}

int main() {
  int rc = 0;
  rc |= run_suite("test_eintr", [] { test_reopen_under_signal_barrage(); });
  return rc;
}
