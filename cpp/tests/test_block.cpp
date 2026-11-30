#include "block.hpp"

#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

static void test_exact_multiple() {
  std::vector<uint8_t> data(3 * 100, 0);
  auto refs = split_into_blocks(data.data(), data.size(), 100);
  CHECK_EQ(refs.size(), size_t(3));
  for (size_t i = 0; i < refs.size(); ++i) {
    CHECK_EQ(refs[i].offset, i * 100);
    CHECK_EQ(refs[i].size, uint32_t(100));
  }
}

static void test_remainder() {
  std::vector<uint8_t> data(250, 0);
  auto refs = split_into_blocks(data.data(), data.size(), 100);
  CHECK_EQ(refs.size(), size_t(3));
  CHECK_EQ(refs[0].size, uint32_t(100));
  CHECK_EQ(refs[1].size, uint32_t(100));
  CHECK_EQ(refs[2].size, uint32_t(50));
  CHECK_EQ(refs[2].offset, uint64_t(200));
}

static void test_empty() {
  std::vector<uint8_t> data(10, 0);
  auto refs = split_into_blocks(data.data(), 0, 100);
  CHECK_EQ(refs.size(), size_t(0));
}

static void test_smaller_than_block() {
  std::vector<uint8_t> data(7, 0);
  auto refs = split_into_blocks(data.data(), 7, 1024);
  CHECK_EQ(refs.size(), size_t(1));
  CHECK_EQ(refs[0].size, uint32_t(7));
}

static void test_zero_block_size_throws() {
  std::vector<uint8_t> data(10, 0);
  CHECK_THROWS(split_into_blocks(data.data(), 10, 0));
}

static void test_blocks_for_size() {
  CHECK_EQ(blocks_for_size(0, 100), uint64_t(0));
  CHECK_EQ(blocks_for_size(1, 100), uint64_t(1));
  CHECK_EQ(blocks_for_size(100, 100), uint64_t(1));
  CHECK_EQ(blocks_for_size(101, 100), uint64_t(2));
}

int main() {
  int rc = 0;
  rc |= run_suite("test_block", [] {
    test_exact_multiple();
    test_remainder();
    test_empty();
    test_smaller_than_block();
    test_zero_block_size_throws();
    test_blocks_for_size();
  });
  return rc;
}
