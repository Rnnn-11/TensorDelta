// TensorDelta - test_compaction
// v3 checkpoint lifecycle & crash-safe block-level compaction tests:
//   1. Delete head + middle checkpoints -> automatic chain Rebase + Ref promotion + post-compact save
//   2. Rolling window retain_last(5) across 30 versions -> >65% real physical byte reclamation
//   3. Crash injection P1 (TD_CRASH_BEFORE_RENAME) mid-compaction -> old store 100% intact + orphan GC
//   4. Crash injection P2 (TD_CRASH_AFTER_RENAME) mid-compaction -> new compacted store intact + old GC
//   5. Compaction with compress_full=true + cross-dtype Ref promotion (elem_size safety)
//   6. Delete all checkpoints (retain_last(0)) -> 0 physical bytes + monotonic ID on next save
#include "engine.hpp"

#include <dirent.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

namespace {

std::string fresh_root(const std::string& tag) {
  std::string root = tdtest::test_data_root() + "/td_compact_" + tag;
  std::string cmd = "rm -rf " + root;
  (void)system(cmd.c_str());
  return root;
}

std::vector<uint8_t> gen_fp32(size_t nfloats, uint32_t seed, float std = 0.02f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, std);
  std::vector<float> f(nfloats);
  for (auto& x : f) x = dist(rng);
  std::vector<uint8_t> out(nfloats * 4);
  std::memcpy(out.data(), f.data(), out.size());
  return out;
}

void drift_fp32(std::vector<uint8_t>& buf, uint32_t seed, float step_std = 5e-4f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, step_std);
  size_t n = buf.size() / 4;
  std::vector<float> f(n);
  std::memcpy(f.data(), buf.data(), buf.size());
  for (auto& x : f) x += dist(rng);
  std::memcpy(buf.data(), f.data(), buf.size());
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

bool bytes_equal(const TensorBuffer& b, const std::vector<uint8_t>& ref) {
  return b.bytes.size() == ref.size() &&
         std::memcmp(b.bytes.data(), ref.data(), ref.size()) == 0;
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

static void test_delete_middle_rebases_chain() {
  std::string root = fresh_root("middle");
  const size_t nfloats = 128 * 1024;  // 512 KiB
  auto frozen = gen_fp32(nfloats, 11);
  auto cur = gen_fp32(nfloats, 12);

  EngineParams p;
  p.block_size = 128 * 1024;
  p.enable_delta = true;
  p.max_chain_depth = 10;

  std::vector<std::vector<uint8_t>> snaps;
  std::vector<uint64_t> ids;
  {
    Engine e(root, p);
    for (int v = 0; v < 6; ++v) {
      if (v > 0) drift_fp32(cur, 100 + v);
      snaps.push_back(cur);
      SaveResult r = e.save("v" + std::to_string(v),
                            {make_tensor("w", "float32", {int64_t(nfloats)}, cur),
                             make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen)});
      ids.push_back(r.checkpoint_id);
    }

    // Delete head (v0, id=1) and middle (v2, id=3). Keep v1, v3, v4, v5.
    CompactResult cr = e.delete_checkpoints({ids[0], ids[2], 99999});
    CHECK_EQ(cr.checkpoints_before, uint64_t(6));
    CHECK_EQ(cr.checkpoints_after, uint64_t(4));
    CHECK_EQ(cr.checkpoints_deleted, uint64_t(2));
    CHECK(cr.blocks_rebased > 0);        // v1 and v3 broke from v0/v2 -> rebased!
    CHECK(cr.blocks_copied_delta > 0);   // v4 and v5 kept delta chain intact!
    CHECK(cr.blocks_dedup_ref > 0);      // frozen tensor deduplicated across v3/v4/v5!

    // Deleted checkpoints must fail to restore.
    CHECK_THROWS(e.restore(ids[0]));
    CHECK_THROWS(e.restore(ids[2]));

    // Surviving checkpoints restore bit-exact immediately.
    for (size_t idx : {size_t(1), size_t(3), size_t(4), size_t(5)}) {
      auto rb = e.restore(ids[idx]);
      CHECK(bytes_equal(rb[0], snaps[idx]));
      CHECK(bytes_equal(rb[1], frozen));
    }

    // Continuing to save after compaction works and uses strictly monotonic ID.
    drift_fp32(cur, 200);
    snaps.push_back(cur);
    SaveResult r6 = e.save("v6", {make_tensor("w", "float32", {int64_t(nfloats)}, cur),
                                  make_tensor("frozen", "float32", {int64_t(nfloats)}, frozen)});
    CHECK(r6.checkpoint_id > ids.back());
    CHECK_EQ(r6.blocks_dedup, uint64_t(4));  // frozen still hits content_meta_!
    ids.push_back(r6.checkpoint_id);
  }

  // Reopen from disk and verify every surviving checkpoint bit-exact.
  Engine e2(root, p);
  auto cps = e2.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(5));
  for (size_t idx : {size_t(1), size_t(3), size_t(4), size_t(5), size_t(6)}) {
    auto rb = e2.restore(ids[idx]);
    CHECK(bytes_equal(rb[0], snaps[idx]));
    CHECK(bytes_equal(rb[1], frozen));
  }
}

static void test_retain_last_rolling_window_reclaims_space() {
  std::string root = fresh_root("rolling");
  const size_t nfloats = 256 * 1024;  // 1 MiB
  auto cur = gen_fp32(nfloats, 21);

  EngineParams p;
  p.block_size = 256 * 1024;
  p.enable_delta = true;
  p.max_chain_depth = 8;
  p.compress_full = true;
  p.encode_threads = 4;

  std::vector<std::vector<uint8_t>> snaps;
  std::vector<uint64_t> ids;
  {
    Engine e(root, p);
    for (int v = 0; v < 30; ++v) {
      if (v > 0) drift_fp32(cur, 300 + v, 2e-3f);
      snaps.push_back(cur);
      SaveResult r = e.save("step_" + std::to_string(v),
                            {make_tensor("w", "float32", {int64_t(nfloats)}, cur)});
      ids.push_back(r.checkpoint_id);
    }

    CompactResult cr = e.retain_last(5);
    CHECK_EQ(cr.checkpoints_before, uint64_t(30));
    CHECK_EQ(cr.checkpoints_after, uint64_t(5));
    CHECK_EQ(cr.checkpoints_deleted, uint64_t(25));
    CHECK(cr.bytes_before > 0);
    CHECK(cr.bytes_after > 0);
    // Dropping 25 of 30 checkpoints must reclaim >65% of physical segment bytes!
    CHECK_LT(cr.bytes_after, static_cast<uint64_t>(cr.bytes_before * 0.35));
    CHECK_EQ(cr.bytes_reclaimed, cr.bytes_before - cr.bytes_after);

    // Compacted store has at most 1 live content segment + 1 live delta segment.
    CHECK(count_segments(root + "/blocks") <= 1);
    CHECK(count_segments(root + "/deltas") <= 1);
  }

  // Reopen and verify all 5 retained checkpoints bit-exact.
  Engine e2(root, p);
  auto cps = e2.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(5));
  for (size_t i = 0; i < 5; ++i) {
    size_t orig = 25 + i;
    CHECK_EQ(cps[i].id, ids[orig]);
    CHECK(bytes_equal(e2.restore(cps[i].id)[0], snaps[orig]));
  }
}

static void test_compact_crash_before_rename_p1() {
  std::string root = fresh_root("crash_p1");
  const size_t nfloats = 128 * 1024;  // 512 KiB
  auto cur = gen_fp32(nfloats, 31);
  EngineParams p;
  p.block_size = 128 * 1024;
  p.enable_delta = true;

  std::vector<std::vector<uint8_t>> snaps;
  {
    Engine e(root, p);
    for (int v = 0; v < 6; ++v) {
      if (v > 0) drift_fp32(cur, 400 + v);
      snaps.push_back(cur);
      e.save("v" + std::to_string(v), {make_tensor("w", "float32", {int64_t(nfloats)}, cur)});
    }
  }
  const int segs_orig = count_segments(root + "/blocks") + count_segments(root + "/deltas");

  pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    Engine child(root, p);
    setenv("TD_CRASH_BEFORE_RENAME", "1", 1);
    child.retain_last(2);
    ::_exit(0);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 137);

  // Uncommitted compacted segments exist before reopen.
  const int segs_crashed = count_segments(root + "/blocks") + count_segments(root + "/deltas");
  CHECK(segs_crashed > segs_orig);

  // Reopen: old 6 checkpoints 100% intact, uncommitted compacted segments GC'd!
  Engine e(root, p);
  const int segs_after = count_segments(root + "/blocks") + count_segments(root + "/deltas");
  CHECK_EQ(segs_after, segs_orig);
  auto cps = e.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(6));
  for (size_t i = 0; i < snaps.size(); ++i) {
    CHECK(bytes_equal(e.restore(cps[i].id)[0], snaps[i]));
  }
}

static void test_compact_crash_after_rename_p2() {
  std::string root = fresh_root("crash_p2");
  const size_t nfloats = 128 * 1024;
  auto cur = gen_fp32(nfloats, 41);
  EngineParams p;
  p.block_size = 128 * 1024;
  p.enable_delta = true;

  std::vector<std::vector<uint8_t>> snaps;
  {
    Engine e(root, p);
    for (int v = 0; v < 6; ++v) {
      if (v > 0) drift_fp32(cur, 500 + v);
      snaps.push_back(cur);
      e.save("v" + std::to_string(v), {make_tensor("w", "float32", {int64_t(nfloats)}, cur)});
    }
  }

  pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    Engine child(root, p);
    setenv("TD_CRASH_AFTER_RENAME", "1", 1);
    child.retain_last(2);
    ::_exit(0);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 138);

  // Both old dead segments and new compacted segments are still on disk before reopen.
  const int segs_before = count_segments(root + "/blocks") + count_segments(root + "/deltas");

  // Reopen: new compacted manifest (2 checkpoints) active, old dead segments GC'd!
  Engine e(root, p);
  const int segs_after = count_segments(root + "/blocks") + count_segments(root + "/deltas");
  CHECK_LT(segs_after, segs_before);
  CHECK(segs_after <= 2);

  auto cps = e.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(2));
  CHECK_EQ(cps[0].name, std::string("v4"));
  CHECK_EQ(cps[1].name, std::string("v5"));
  CHECK(bytes_equal(e.restore(cps[0].id)[0], snaps[4]));
  CHECK(bytes_equal(e.restore(cps[1].id)[0], snaps[5]));
}

static void test_compact_compress_full_cross_dtype_promotion() {
  std::string root = fresh_root("cross_dtype");
  auto pattern = gen_fp32(64 * 1024, 51);  // 256 KiB

  EngineParams p;
  p.block_size = 128 * 1024;
  p.enable_delta = true;
  p.compress_full = true;

  {
    Engine e(root, p);
    // v0 stores pattern under float32 (elem_size=4, kFullShuffleZstd).
    e.save("v0", {make_tensor("f32", "float32", {64 * 1024}, pattern)});
    // v1 stores same bytes under uint8 (elem_size=1, kRef -> v0!).
    e.save("v1", {make_tensor("u8", "uint8", {256 * 1024}, pattern)});
    // Delete v0: v1's uint8 kRef MUST be promoted to kFull with elem_size=1!
    CompactResult cr = e.delete_checkpoints({1});
    CHECK_EQ(cr.checkpoints_deleted, uint64_t(1));
    CHECK_EQ(cr.checkpoints_after, uint64_t(1));
  }
  // Reopen and restore v1 bit-exact!
  Engine e2(root, p);
  auto cps = e2.list_checkpoints();
  CHECK_EQ(cps.size(), size_t(1));
  CHECK(bytes_equal(e2.restore(cps[0].id)[0], pattern));
}

static void test_delete_all_and_continue() {
  std::string root = fresh_root("delete_all");
  auto cur = gen_fp32(64 * 1024, 61);
  EngineParams p;
  p.block_size = 128 * 1024;
  p.enable_delta = true;

  uint64_t last_id = 0;
  {
    Engine e(root, p);
    e.save("v0", {make_tensor("w", "float32", {64 * 1024}, cur)});
    drift_fp32(cur, 62);
    last_id = e.save("v1", {make_tensor("w", "float32", {64 * 1024}, cur)}).checkpoint_id;

    CompactResult cr = e.retain_last(0);
    CHECK_EQ(cr.checkpoints_deleted, uint64_t(2));
    CHECK_EQ(cr.checkpoints_after, uint64_t(0));
    CHECK_EQ(cr.bytes_after, uint64_t(0));
    CHECK_EQ(count_segments(root + "/blocks"), 0);
    CHECK_EQ(count_segments(root + "/deltas"), 0);

    // Compacting an already-empty store is a clean no-op.
    CompactResult cr2 = e.compact();
    CHECK_EQ(cr2.checkpoints_after, uint64_t(0));
    CHECK_EQ(cr2.bytes_after, uint64_t(0));

    // Next save succeeds with strictly monotonic ID.
    SaveResult r_next = e.save("fresh", {make_tensor("w", "float32", {64 * 1024}, cur)});
    CHECK(r_next.checkpoint_id > last_id);
    CHECK(bytes_equal(e.restore(r_next.checkpoint_id)[0], cur));
  }
  Engine e2(root, p);
  CHECK_EQ(e2.list_checkpoints().size(), size_t(1));
  CHECK(bytes_equal(e2.restore(e2.list_checkpoints()[0].id)[0], cur));
}

int main() {
  int rc = 0;
  rc |= run_suite("test_compaction", [] {
    test_delete_middle_rebases_chain();
    test_retain_last_rolling_window_reclaims_space();
    test_compact_crash_before_rename_p1();
    test_compact_crash_after_rename_p2();
    test_compact_compress_full_cross_dtype_promotion();
    test_delete_all_and_continue();
  });
  return rc;
}
