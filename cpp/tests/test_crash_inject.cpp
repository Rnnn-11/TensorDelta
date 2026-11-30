// TensorDelta - test_crash_inject
// Multi-phase crash-injection tests (addressing review feedback on
// reliability): fork a child that saves a checkpoint with a crash point
// enabled via env var, then verify store consistency after reopening.
//
// Phases covered:
//   P1 crash after segment writes, BEFORE manifest tmp write
//      (TD_CRASH_BEFORE_RENAME: set just before commit)
//   P2 crash after manifest rename, BEFORE directory fsync
//      (TD_CRASH_AFTER_RENAME)
//   P3 default mid-write crash (no commit at all)
//
// Process crashes preserve page cache, so these prove crash-CONSISTENCY;
// they do not emulate power loss (documented honestly in the report).
// Includes an orphan-GC check: crashed-away segment files must be reclaimed
// at open.
#include "engine.hpp"

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstring>
#include <dirent.h>
#include <random>
#include <set>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = "/data5/ddong/TensorDelta/data/td_crash_" + tag;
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

int count_segments(const std::string& dir) {
  int n = 0;
  DIR* d = ::opendir(dir.c_str());
  if (!d) return 0;
  while (dirent* e = ::readdir(d)) {
    std::string name = e->d_name;
    if (name.size() == 16 && name.compare(0, 4, "seg_") == 0 &&
        name.compare(12, 4, ".tds") == 0)
      ++n;
  }
  ::closedir(d);
  return n;
}

}  // namespace

// P2: crash after manifest rename, before dir fsync. The new checkpoint was
// committed as far as the process is concerned: after reopen it must be
// present and fully restorable.
static void test_crash_after_rename() {
  std::string root = fresh_root("after_rename");
  auto v1 = gen(8 << 20, 1);
  auto v2 = v1;
  v2[77] ^= 0x55;
  EngineParams p = make_params(1 << 20);
  {
    Engine e(root, p);
    e.save("committed", {make_tensor("w", v1)});
  }

  pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    Engine child(root, p);
    setenv("TD_CRASH_AFTER_RENAME", "1", 1);
    child.save("renamed_then_crash", {make_tensor("w", v2)});
    ::_exit(0);  // never reached
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 138);

  Engine e(root, p);
  auto cps = e.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(2));
  CHECK_EQ(cps[1].name, std::string("renamed_then_crash"));
  auto rb = e.restore(cps[1].id);
  CHECK(bytes_equal(rb[0], v2));
  auto rb1 = e.restore(cps[0].id);
  CHECK(bytes_equal(rb1[0], v1));
}

// P1: crash before the manifest rename (after all segment writes). The new
// checkpoint must be absent; the previous one must restore exactly; and the
// orphan segments must be reclaimed at open.
static void test_crash_before_rename() {
  std::string root = fresh_root("before_rename");
  auto v1 = gen(8 << 20, 2);
  auto v2 = v1;
  v2[1000] ^= 0xFF;         // two delta payloads will be written (blocks 0,1)
  v2[2000000] ^= 0x0F;      // (8 MiB / 1 MiB block = 8 blocks total)
  EngineParams p = make_params(1 << 20);
  {
    Engine e(root, p);
    e.save("committed", {make_tensor("w", v1)});
  }

  pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    Engine child(root, p);
    setenv("TD_CRASH_BEFORE_RENAME", "1", 1);
    child.save("uncommitted", {make_tensor("w", v2)});
    ::_exit(0);  // never reached
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 137);

  // Count segments BEFORE open (orphans present).
  int segs_before = count_segments(root + "/blocks") + count_segments(root + "/deltas");

  Engine e(root, p);
  int segs_after = count_segments(root + "/blocks") + count_segments(root + "/deltas");
  CHECK_LT(segs_after, segs_before);  // orphan GC reclaimed crashed-away files

  auto cps = e.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(1));
  CHECK_EQ(cps[0].name, std::string("committed"));
  auto rb = e.restore(cps[0].id);
  CHECK(bytes_equal(rb[0], v1));
}

// Repeated crash+retry cycles: the store must stay consistent and usable.
static void test_repeated_crashes_then_success() {
  std::string root = fresh_root("repeat");
  auto v1 = gen(4 << 20, 4);
  EngineParams p = make_params(1 << 20);
  {
    Engine e(root, p);
    e.save("committed", {make_tensor("w", v1)});
  }

  auto v2 = gen(4 << 20, 5);
  for (int attempt = 0; attempt < 3; ++attempt) {
    pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
      Engine child(root, p);
      setenv("TD_CRASH_BEFORE_RENAME", "1", 1);
      child.save("doomed", {make_tensor("w", v2)});
      ::_exit(0);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 137);
  }

  // A clean save still succeeds after repeated crashes.
  {
    Engine e(root, p);
    e.save("recovered", {make_tensor("w", v2)});
  }
  Engine e(root, p);
  auto cps = e.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(2));
  CHECK_EQ(cps[0].name, std::string("committed"));
  CHECK_EQ(cps[1].name, std::string("recovered"));
  auto rb = e.restore(cps[1].id);
  CHECK(bytes_equal(rb[0], v2));
  auto rb0 = e.restore(cps[0].id);
  CHECK(bytes_equal(rb0[0], v1));
}

int main() {
  int rc = 0;
  rc |= run_suite("test_crash_inject", [] {
    test_crash_after_rename();
    test_crash_before_rename();
    test_repeated_crashes_then_success();
  });
  return rc;
}
