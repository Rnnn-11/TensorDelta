#include "delta.hpp"
#include "codec.hpp"
#include <iostream>
#include <random>
#include <vector>

using namespace td;

static std::vector<uint8_t> gen(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  return v;
}

int main() {
  auto A = gen(1 << 18, 11);
  auto B = gen(1 << 18, 12);
  std::vector<uint8_t> d(A.size());
  for (size_t i = 0; i < A.size(); ++i) d[i] = A[i] ^ B[i];
  std::cout << "n=" << A.size() << " nonzero=" << count_nonzero(d.data(), d.size()) << "\n";
  auto z = zstd_compress(d.data(), d.size(), 3);
  std::cout << "zstd=" << z.size() << " ratio=" << (double)z.size() / d.size() << "\n";
  auto sp = sparse_encode(d.data(), d.size(), {16});
  std::cout << "sparse=" << sp.size() << "\n";
  auto sz = zstd_compress(sp.data(), sp.size(), 3);
  std::cout << "sparse+zstd=" << sz.size() << "\n";
  // also check mt19937 raw compressibility
  auto zA = zstd_compress(A.data(), A.size(), 3);
  std::cout << "zstd(A)=" << zA.size() << " ratio=" << (double)zA.size() / A.size() << "\n";
  return 0;
}
