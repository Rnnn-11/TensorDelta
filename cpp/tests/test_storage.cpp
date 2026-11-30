#include "storage.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <random>
#include <string>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

static std::string fresh_root(const std::string& tag) {
  std::string root = "/data5/ddong/TensorDelta/data/td_test_storage_" + tag;
  std::string cmd = "rm -rf " + root;
  if (system(cmd.c_str()) != 0) {
    // best-effort cleanup; mkdir below will still fail if this matters
  }
  return root;
}

static std::vector<uint8_t> gen(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  return v;
}

static void test_put_get_roundtrip() {
  std::string root = fresh_root("rt");
  BlockStore store(root);

  auto data = gen(4096, 1);
  BlockId id = hash_block(data.data(), data.size());
  auto stats = store.put_blocks({id}, {data.data()}, {data.size()});
  CHECK_EQ(stats.blocks_new, uint64_t(1));
  CHECK_EQ(stats.blocks_dedup, uint64_t(0));

  const BlockLocation* loc = store.find(id);
  CHECK(loc != nullptr);
  std::vector<uint8_t> out;
  store.get_block(id, *loc, out);
  CHECK_EQ(out.size(), data.size());
  CHECK(std::memcmp(out.data(), data.data(), data.size()) == 0);
}

static void test_dedup_and_verify() {
  std::string root = fresh_root("dedup");
  BlockStore store(root);

  auto a = gen(1000, 7);
  BlockId ia = hash_block(a.data(), a.size());
  auto s1 = store.put_blocks({ia}, {a.data()}, {a.size()});
  CHECK_EQ(s1.blocks_new, uint64_t(1));
  auto s2 = store.put_blocks({ia}, {a.data()}, {a.size()});
  CHECK_EQ(s2.blocks_new, uint64_t(0));
  CHECK_EQ(s2.blocks_dedup, uint64_t(1));
  CHECK_EQ(s2.bytes_written, uint64_t(0));
}

static void test_reopen_rebuilds_index() {
  std::string root = fresh_root("reopen");

  auto a = gen(2048, 11);
  auto b = gen(2048, 12);
  BlockId ia = hash_block(a.data(), a.size());
  BlockId ib = hash_block(b.data(), b.size());
  {
    BlockStore store(root);
    store.put_blocks({ia, ib}, {a.data(), b.data()}, {a.size(), b.size()});
    store.seal_segment();
    // Write into a second segment.
    auto c = gen(512, 13);
    BlockId ic = hash_block(c.data(), c.size());
    store.put_blocks({ic}, {c.data()}, {c.size()});
  }
  {
    BlockStore store(root);
    const BlockLocation* la = store.find(ia);
    const BlockLocation* lb = store.find(ib);
    const BlockLocation* lc = store.find(hash_block(gen(512, 13).data(), 512));
    CHECK(la != nullptr);
    CHECK(lb != nullptr);
    CHECK(lc != nullptr);
    std::vector<uint8_t> out;
    store.get_block(ia, *la, out);
    CHECK(std::memcmp(out.data(), a.data(), a.size()) == 0);
    CHECK_NE(la->segment_id, lc->segment_id);  // seal created a new segment
  }
}

static void test_torn_tail_truncated_on_reopen() {
  std::string root = fresh_root("torn");

  auto a = gen(1024, 21);
  BlockId ia = hash_block(a.data(), a.size());
  {
    BlockStore store(root);
    store.put_blocks({ia}, {a.data()}, {a.size()});
  }
  // Simulate a crash mid-append: append garbage (partial entry header) to the
  // segment file behind the store's back.
  std::string seg = root + "/blocks/seg_00000000.tds";
  int fd = ::open(seg.c_str(), O_WRONLY | O_APPEND);
  CHECK(fd >= 0);
  const char garbage[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  ssize_t w = ::write(fd, garbage, sizeof(garbage));
  CHECK_EQ(w, ssize_t(sizeof(garbage)));
  ::close(fd);

  BlockStore reopened(root);
  const BlockLocation* la = reopened.find(ia);
  CHECK(la != nullptr);
  std::vector<uint8_t> out;
  reopened.get_block(ia, *la, out);
  CHECK(std::memcmp(out.data(), a.data(), a.size()) == 0);
  // The torn bytes must have been truncated away: a fresh write starts clean.
  auto b = gen(64, 22);
  BlockId ib = hash_block(b.data(), b.size());
  reopened.put_blocks({ib}, {b.data()}, {b.size()});
  const BlockLocation* lb = reopened.find(ib);
  CHECK(lb != nullptr);
  reopened.get_block(ib, *lb, out);
  CHECK(std::memcmp(out.data(), b.data(), b.size()) == 0);
}

static void test_integrity_check_on_corrupt_read() {
  std::string root = fresh_root("corrupt");
  BlockStore store(root);

  auto a = gen(1024, 31);
  BlockId ia = hash_block(a.data(), a.size());
  auto st = store.put_blocks({ia}, {a.data()}, {a.size()});
  CHECK_EQ(st.blocks_new, uint64_t(1));
  BlockLocation loc = *store.find(ia);

  // Corrupt the stored payload on disk.
  std::string seg = root + "/blocks/seg_00000000.tds";
  int fd = ::open(seg.c_str(), O_WRONLY);
  CHECK(fd >= 0);
  uint8_t bad = 0xFF ^ a[0];
  ssize_t w = ::pwrite(fd, &bad, 1, static_cast<off_t>(loc.offset));
  CHECK_EQ(w, ssize_t(1));
  ::fsync(fd);
  ::close(fd);

  std::vector<uint8_t> out;
  CHECK_THROWS(store.get_block(ia, loc, out));
}

static void test_wrong_bytes_same_hash_throws() {
  // Guard the collision path: put id X, then put different bytes claiming id X.
  std::string root = fresh_root("coll");
  BlockStore store(root);
  auto a = gen(256, 41);
  auto b = gen(256, 42);  // different bytes
  BlockId ia = hash_block(a.data(), a.size());
  auto s = store.put_blocks({ia}, {a.data()}, {a.size()});
  CHECK_EQ(s.blocks_new, uint64_t(1));
  // Asserting different bytes under the same id must be rejected.
  CHECK_THROWS(store.put_blocks({ia}, {b.data()}, {b.size()}));
}

int main() {
  int rc = 0;
  rc |= run_suite("test_storage", [] {
    test_put_get_roundtrip();
    test_dedup_and_verify();
    test_reopen_rebuilds_index();
    test_torn_tail_truncated_on_reopen();
    test_integrity_check_on_corrupt_read();
    test_wrong_bytes_same_hash_throws();
  });
  return rc;
}
