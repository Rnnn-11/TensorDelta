#include "manifest.hpp"

#include <sys/stat.h>

#include <cstdio>
#include <fstream>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

static CheckpointEntry make_sample() {
  CheckpointEntry cp;
  cp.id = 7;
  cp.created_unix_sec = 1700000000;
  cp.name = "step_000007";

  TensorEntry t;
  t.meta.name = "layer0.weight";
  t.meta.dtype = "float32";
  t.meta.shape = {128, 64};
  t.meta.nbytes = 128 * 64 * 4;

  // block 0: Full, block 1: Ref, block 2: Delta
  BlockEntry b0;
  b0.kind = BlockEntry::kFull;
  b0.content_id = BlockId{0x1000, 0xAAAA};
  b0.loc = BlockLocation{1, 0, 4096};
  b0.raw_size = 4096;
  BlockEntry b1;
  b1.kind = BlockEntry::kRef;
  b1.content_id = BlockId{0x2000, 0xBBBB};
  b1.raw_size = 4096;
  BlockEntry b2;
  b2.kind = BlockEntry::kDelta;
  b2.strategy = 2;  // kSparse
  b2.content_id = BlockId{0x3000, 0xCCCC};
  b2.loc = BlockLocation{3, 777, 120};
  b2.payload_id = BlockId{0x4000, 0xDDDD};
  b2.base_id = BlockId{0x1000, 0xAAAA};
  b2.chain_depth = 2;
  b2.raw_size = 4096;
  t.blocks = {b0, b1, b2};
  cp.tensors.push_back(t);
  return cp;
}

static void test_roundtrip() {
  Manifest m;
  m.seq = 7;
  m.block_size = 1 << 20;
  m.next_segment_id = 2;
  m.next_delta_segment_id = 5;
  m.checkpoints.push_back(make_sample());

  std::string bytes = m.serialize();
  Manifest back = Manifest::deserialize(bytes);
  CHECK_EQ(back.seq, m.seq);
  CHECK_EQ(back.block_size, m.block_size);
  CHECK_EQ(back.next_segment_id, m.next_segment_id);
  CHECK_EQ(back.next_delta_segment_id, m.next_delta_segment_id);
  CHECK_EQ(back.checkpoints.size(), size_t(1));
  const auto& bs = back.checkpoints[0].tensors[0].blocks;
  CHECK_EQ(bs.size(), size_t(3));
  CHECK_EQ(int(bs[0].kind), int(BlockEntry::kFull));
  CHECK_EQ(bs[0].content_id.hi, uint64_t(0xAAAA));
  CHECK_EQ(bs[0].loc.offset, uint64_t(0));
  CHECK_EQ(bs[0].raw_size, uint64_t(4096));
  CHECK_EQ(int(bs[1].kind), int(BlockEntry::kRef));
  CHECK_EQ(int(bs[2].kind), int(BlockEntry::kDelta));
  CHECK_EQ(bs[2].strategy, uint8_t(2));
  CHECK_EQ(bs[2].loc.offset, uint64_t(777));
  CHECK_EQ(bs[2].loc.size, uint64_t(120));
  CHECK_EQ(bs[2].payload_id.lo, uint64_t(0x4000));
  CHECK_EQ(bs[2].base_id.lo, uint64_t(0x1000));
  CHECK_EQ(bs[2].chain_depth, uint32_t(2));
  const auto& meta = back.checkpoints[0].tensors[0].meta;
  CHECK_EQ(meta.name, std::string("layer0.weight"));
  CHECK_EQ(meta.dtype, std::string("float32"));
  CHECK_EQ(meta.nbytes, uint64_t(128 * 64 * 4));
  CHECK_EQ(meta.shape.size(), size_t(2));
}

static void test_corruption_detected() {
  Manifest m;
  m.seq = 1;
  m.block_size = 1024;
  m.checkpoints.push_back(make_sample());
  std::string bytes = m.serialize();
  CHECK(bytes.size() > 40);
  // Flip a byte deep in the body (past the header).
  bytes[bytes.size() - 5] ^= 0xFF;
  CHECK_THROWS(Manifest::deserialize(bytes));
  // Truncation must also be detected.
  std::string trunc = bytes.substr(0, bytes.size() - 3);
  CHECK_THROWS(Manifest::deserialize(trunc));
  // Bad magic.
  bytes[0] = 'X';
  CHECK_THROWS(Manifest::deserialize(bytes));
}

static void test_version_refused() {
  Manifest m;
  m.block_size = 1024;
  std::string bytes = m.serialize();
  bytes[4] = 99;  // corrupt format version
  CHECK_THROWS(Manifest::deserialize(bytes));
}

static void test_commit_and_load() {
  std::string root = "/data5/ddong/TensorDelta/data/td_test_manifest";
  ::mkdir(root.c_str(), 0755);
  std::string path = root + "/manifest.bin";
  ::remove(path.c_str());

  Manifest fresh;
  bool existed = Manifest::load(path, fresh);
  CHECK(!existed);

  Manifest m;
  m.seq = 3;
  m.block_size = 1 << 20;
  m.next_segment_id = 4;
  m.next_delta_segment_id = 1;
  m.checkpoints.push_back(make_sample());
  m.commit(path);

  Manifest loaded;
  CHECK(Manifest::load(path, loaded));
  CHECK_EQ(loaded.seq, uint64_t(3));
  CHECK_EQ(loaded.checkpoints.size(), size_t(1));
  CHECK_EQ(loaded.checkpoints[0].name, std::string("step_000007"));
  // No leftover temp file.
  std::ifstream tmp(path + ".tmp");
  CHECK(!tmp.good());
}

int main() {
  int rc = 0;
  rc |= run_suite("test_manifest", [] {
    test_roundtrip();
    test_corruption_detected();
    test_version_refused();
    test_commit_and_load();
  });
  return rc;
}
