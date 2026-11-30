#include "hash.hpp"

#include <string>
#include <vector>

#include "test_util.hpp"

using namespace td;
using namespace tdtest;

static void test_deterministic() {
  const char* a = "hello world";
  BlockId h1 = hash_block(a, 11);
  BlockId h2 = hash_block(a, 11);
  CHECK_EQ(h1, h2);
}

static void test_different_inputs() {
  BlockId h1 = hash_block("abc", 3);
  BlockId h2 = hash_block("abd", 3);
  CHECK(h1 != h2);
  std::vector<uint8_t> big(1 << 20, 0xAB);
  BlockId h3 = hash_block(big.data(), big.size());
  BlockId h4 = hash_block(big.data(), big.size() - 1);
  CHECK(h3 != h4);
  // 1MB of 0xAB vs 1MB of 0xCD must differ
  std::vector<uint8_t> big2(1 << 20, 0xCD);
  BlockId h5 = hash_block(big2.data(), big2.size());
  CHECK(h3 != h5);
}

static void test_hex_roundtrip() {
  BlockId h = hash_block("roundtrip", 9);
  std::string s = h.hex();
  CHECK_EQ(s.size(), size_t(32));
  BlockId back = BlockId::from_hex(s);
  CHECK_EQ(back, h);
}

static void test_empty() {
  BlockId h1 = hash_block("", 0);
  BlockId h2 = hash_block("", 0);
  CHECK_EQ(h1, h2);
}

int main() {
  int rc = 0;
  rc |= run_suite("test_hash", [] {
    test_deterministic();
    test_different_inputs();
    test_hex_roundtrip();
    test_empty();
  });
  return rc;
}
