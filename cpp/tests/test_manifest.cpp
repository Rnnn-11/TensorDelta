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
  for (uint64_t i = 0; i < 3; ++i) {
    BlockId id{0x1234 + i, 0xABCD0000 + i};
    t.block_ids.push_back(id);
    t.locations.push_back(BlockLocation{1, i * 4096, 4096});
  }
  cp.tensors.push_back(t);
  return cp;
}

static void test_roundtrip() {
  Manifest m;
  m.seq = 7;
  m.block_size = 1 << 20;
  m.next_segment_id = 2;
  m.checkpoints.push_back(make_sample());

  std::string bytes = m.serialize();
  Manifest back = Manifest::deserialize(bytes);
  CHECK_EQ(back.seq, m.seq);
  CHECK_EQ(back.block_size, m.block_size);
  CHECK_EQ(back.next_segment_id, m.next_segment_id);
  CHECK_EQ(back.checkpoints.size(), size_t(1));
  const auto& t = back.checkpoints[0].tensors[0];
  CHECK_EQ(t.meta.name, std::string("layer0.weight"));
  CHECK_EQ(t.meta.dtype, std::string("float32"));
  CHECK_EQ(t.meta.nbytes, uint64_t(128 * 64 * 4));
  CHECK_EQ(t.meta.shape.size(), size_t(2));
  CHECK_EQ(t.block_ids.size(), size_t(3));
  CHECK_EQ(t.block_ids[2].hi, uint64_t(0xABCD0002));
  CHECK_EQ(t.locations[1].offset, uint64_t(4096));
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
  // Note: CRC now also mismatches; magic check may fire first - either way throws.
  CHECK_THROWS(Manifest::deserialize(bytes));
}

static void test_commit_and_load() {
  std::string root = "/tmp/td_test_manifest";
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
    test_commit_and_load();
  });
  return rc;
}
