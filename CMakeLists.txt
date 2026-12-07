cmake_minimum_required(VERSION 3.16)
project(TensorDelta CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(ZSTD IMPORTED_TARGET libzstd)
endif()
if(NOT ZSTD_FOUND)
  # Fallback: system zstd headers/lib are known to exist at /usr/include.
  add_library(zstd_fallback INTERFACE)
  target_include_directories(zstd_fallback INTERFACE /usr/include)
  target_link_libraries(zstd_fallback INTERFACE /usr/lib/x86_64-linux-gnu/libzstd.so)
  set(ZSTD_TARGET zstd_fallback)
else()
  set(ZSTD_TARGET PkgConfig::ZSTD)
endif()

# Vendored xxHash (single header, XXH_INLINE_ALL)
add_library(xxhash INTERFACE)
target_include_directories(xxhash INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/third_party/xxhash)
target_compile_definitions(xxhash INTERFACE XXH_INLINE_ALL)

add_library(tensordelta_core STATIC
  cpp/src/hash.cpp
  cpp/src/block.cpp
  cpp/src/codec.cpp
  cpp/src/delta.cpp
  cpp/src/manifest.cpp
  cpp/src/storage.cpp
  cpp/src/engine.cpp
  cpp/src/async_writer.cpp
)
set_property(TARGET tensordelta_core PROPERTY POSITION_INDEPENDENT_CODE ON)
target_include_directories(tensordelta_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_link_libraries(tensordelta_core PUBLIC xxhash ${ZSTD_TARGET} Threads::Threads)

# C ABI shared library consumed by the Python SDK via ctypes.
add_library(tensordelta SHARED cpp/src/c_api.cpp)
target_link_libraries(tensordelta PRIVATE tensordelta_core)
set_target_properties(tensordelta PROPERTIES OUTPUT_NAME tensordelta)

# --- Tests (lightweight assertion framework, no external deps) ---
add_executable(td_test_hash cpp/tests/test_hash.cpp)
target_link_libraries(td_test_hash PRIVATE tensordelta_core)

add_executable(td_test_block cpp/tests/test_block.cpp)
target_link_libraries(td_test_block PRIVATE tensordelta_core)

add_executable(td_test_manifest cpp/tests/test_manifest.cpp)
target_link_libraries(td_test_manifest PRIVATE tensordelta_core)

add_executable(td_test_storage cpp/tests/test_storage.cpp)
target_link_libraries(td_test_storage PRIVATE tensordelta_core)

add_executable(td_test_engine cpp/tests/test_engine.cpp)
target_link_libraries(td_test_engine PRIVATE tensordelta_core)

add_executable(td_test_codec cpp/tests/test_codec.cpp)
target_link_libraries(td_test_codec PRIVATE tensordelta_core)

add_executable(td_test_delta cpp/tests/test_delta.cpp)
target_link_libraries(td_test_delta PRIVATE tensordelta_core)

add_executable(td_test_delta_engine cpp/tests/test_delta_engine.cpp)
target_link_libraries(td_test_delta_engine PRIVATE tensordelta_core)

add_executable(td_test_async cpp/tests/test_async.cpp)
target_link_libraries(td_test_async PRIVATE tensordelta_core)

add_executable(td_test_crash_inject cpp/tests/test_crash_inject.cpp)
target_link_libraries(td_test_crash_inject PRIVATE tensordelta_core)

add_executable(td_test_thread_consistency cpp/tests/test_thread_consistency.cpp)
target_link_libraries(td_test_thread_consistency PRIVATE tensordelta_core)

add_executable(td_test_longrun_memory cpp/tests/test_longrun_memory.cpp)
target_link_libraries(td_test_longrun_memory PRIVATE tensordelta_core)

add_executable(td_test_eintr cpp/tests/test_eintr.cpp)
target_link_libraries(td_test_eintr PRIVATE tensordelta_core)

add_executable(td_test_full_compress cpp/tests/test_full_compress.cpp)
target_link_libraries(td_test_full_compress PRIVATE tensordelta_core)

add_executable(td_test_compaction cpp/tests/test_compaction.cpp)
target_link_libraries(td_test_compaction PRIVATE tensordelta_core)

add_executable(td_test_ordsub cpp/tests/test_ordsub.cpp)
target_link_libraries(td_test_ordsub PRIVATE tensordelta_core)

# --- Demo ---
add_executable(demo_mvp cpp/tests/demo_mvp.cpp)
target_link_libraries(demo_mvp PRIVATE tensordelta_core)

add_executable(demo_delta cpp/tests/demo_delta.cpp)
target_link_libraries(demo_delta PRIVATE tensordelta_core)

# --- Benchmarks ---
add_executable(bench_baseline benchmarks/baseline.cpp)
target_link_libraries(bench_baseline PRIVATE tensordelta_core)

add_executable(bench_delta benchmarks/bench_delta.cpp)
target_link_libraries(bench_delta PRIVATE tensordelta_core)

add_executable(bench_async benchmarks/bench_async.cpp)
target_link_libraries(bench_async PRIVATE tensordelta_core)

add_executable(bench_workload benchmarks/bench_workload.cpp)
target_link_libraries(bench_workload PRIVATE tensordelta_core)

add_executable(bench_compaction benchmarks/bench_compaction.cpp)
target_link_libraries(bench_compaction PRIVATE tensordelta_core)
