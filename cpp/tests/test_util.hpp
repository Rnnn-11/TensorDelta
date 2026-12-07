// TensorDelta - test_util.hpp
// Minimal assertion framework (no external deps).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace tdtest {

inline std::string test_data_root() {
  if (const char* env = std::getenv("TD_TEST_ROOT"); env && *env) {
    std::error_code ec;
    std::filesystem::create_directories(env, ec);
    return env;
  }
  const std::string server_dir = "/data5/ddong/TensorDelta/data";
  std::error_code ec;
  if (std::filesystem::is_directory(server_dir, ec)) return server_dir;
  const std::string fallback = "/tmp/tensordelta_tests";
  std::filesystem::create_directories(fallback, ec);
  return fallback;
}

inline std::string test_results_root() {
  if (const char* env = std::getenv("TD_TEST_RESULTS"); env && *env) {
    std::error_code ec;
    std::filesystem::create_directories(env, ec);
    return env;
  }
  const std::string server_dir = "/data5/ddong/TensorDelta/results";
  std::error_code ec;
  if (std::filesystem::is_directory(server_dir, ec)) return server_dir;
  const std::string fallback = "/tmp/tensordelta_tests/results";
  std::filesystem::create_directories(fallback, ec);
  return fallback;
}

struct Failure {
  std::string expr;
  std::string file;
  int line;
};

inline std::vector<Failure>& failures() {
  static std::vector<Failure> f;
  return f;
}

inline int& checks_run() {
  static int n = 0;
  return n;
}

#define CHECK(cond)                                                            \
  do {                                                                         \
    ::tdtest::checks_run()++;                                                  \
    if (!(cond)) ::tdtest::failures().push_back({#cond, __FILE__, __LINE__});   \
  } while (0)

#define CHECK_EQ(a, b)                                                         \
  do {                                                                         \
    ::tdtest::checks_run()++;                                                  \
    auto va_ = (a);                                                            \
    auto vb_ = (b);                                                            \
    if (!(va_ == vb_))                                                         \
      ::tdtest::failures().push_back({#a " == " #b, __FILE__, __LINE__});      \
  } while (0)

#define CHECK_NE(a, b)                                                         \
  do {                                                                         \
    ::tdtest::checks_run()++;                                                  \
    auto va_ = (a);                                                            \
    auto vb_ = (b);                                                            \
    if (!(va_ != vb_))                                                         \
      ::tdtest::failures().push_back({#a " != " #b, __FILE__, __LINE__});      \
  } while (0)

#define CHECK_LT(a, b)                                                         \
  do {                                                                         \
    ::tdtest::checks_run()++;                                                  \
    auto va_ = (a);                                                            \
    auto vb_ = (b);                                                            \
    if (!(va_ < vb_))                                                          \
      ::tdtest::failures().push_back({#a " < " #b, __FILE__, __LINE__});       \
  } while (0)

#define CHECK_THROWS(stmt)                                                     \
  do {                                                                         \
    ::tdtest::checks_run()++;                                                  \
    bool threw_ = false;                                                       \
    try {                                                                      \
      stmt;                                                                    \
    } catch (const std::exception&) {                                          \
      threw_ = true;                                                           \
    } catch (...) {                                                            \
      threw_ = true;                                                           \
    }                                                                          \
    if (!threw_) ::tdtest::failures().push_back({#stmt " throws", __FILE__, __LINE__}); \
  } while (0)

template <typename Fn>
int run_suite(const char* name, Fn&& fn) {
  std::printf("[%s] running...\n", name);
  fn();
  const auto& f = ::tdtest::failures();
  if (f.empty()) {
    std::printf("[%s] PASS (%d checks)\n", name, ::tdtest::checks_run());
    return 0;
  }
  for (const auto& fail : f)
    std::printf("[%s] FAIL: %s at %s:%d\n", name, fail.expr.c_str(), fail.file.c_str(), fail.line);
  std::printf("[%s] FAILED (%zu failures / %d checks)\n", name, f.size(), ::tdtest::checks_run());
  return 1;
}

}  // namespace tdtest
