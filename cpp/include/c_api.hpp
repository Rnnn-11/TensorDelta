// TensorDelta - c_api.hpp
// Stable C ABI for the Python SDK (ctypes). No C++ types cross the boundary.
//
// Conventions:
//  - Every function returns 0 / a non-negative value on success, -1 on error.
//  - On error, td_last_error() returns the message (thread-local).
//  - Tensor metadata wire format (one record per tensor, '\n' separated):
//      name \t dtype \t shape \t nbytes
//    where shape is comma-separated dims (may be empty) and nbytes is the
//    payload size in bytes (ignored on save input, filled on restore info).
//    Tensor names must not contain '\t' or '\n' (validated).
//  - Payloads travel as parallel arrays: const void** datas, uint64_t* nbytes.
//  - Strings returned by td_* functions are freed with td_free_str.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* td_handle;
typedef void* td_async_handle;

typedef struct {
  uint64_t block_size;
  int enable_delta;         // 0 = dedup-only, 1 = adaptive deltas
  int disable_dedup;        // 1 = true full rewrite baseline
  int enable_shuffle;       // 1 = dtype-aware float byte-plane shuffle
  int predict_mode;         // 1 = sample-based candidate gating
  int verify_dedup_bytes;   // 1 = full read-back verify, 0 = trust 128-bit hash
  int zstd_level;           // default 3
  uint64_t max_chain_depth; // default 10
  int encode_threads;       // >= 1 (0 = hardware_concurrency)
  int restore_threads;      // 0 = follow encode_threads
  uint64_t base_cache_bytes;// 0 = disable cache
  int force_strategy;       // -1 = adaptive (default); else a DeltaStrategy
                            // value (1=xor+zstd, 2=xor+sparse, 3=xor+sparse
                            // +zstd, 4=xor+wordvarint, 5=xor+shuffle+zstd,
                            // 6=sub+shuffle+zstd)
  int compress_full;        // 1 = lossless compression for Full/Rebase blocks (v3)
} td_engine_config;

// enable_delta: 0 = dedup-only, 1 = adaptive deltas.
td_handle td_engine_open(const char* root, uint64_t block_size, int enable_delta,
                         int zstd_level, uint64_t max_chain_depth);
td_handle td_engine_open_ex(const char* root, const td_engine_config* cfg);
void td_engine_close(td_handle h);

// Async writer C ABI (mirrors td::AsyncWriter).
td_async_handle td_async_open(td_handle engine, uint64_t queue_depth);
void td_async_close(td_async_handle ah);
// Returns job_seq >= 1 on success, -1 on error.
int64_t td_async_stage(td_async_handle ah, const char* name, const char* tensors_meta,
                       const void* const* datas, const uint64_t* nbytes,
                       int timeout_ms, double* stage_ms_out);
// Blocks until durable/failed; returns checkpoint_id >= 1 on success, -1 on error.
int64_t td_async_await(td_async_handle ah, int64_t job_seq);
// Returns 1 if durable, 0 if pending/failed, -1 on invalid handle/seq.
int td_async_durable(td_async_handle ah, int64_t job_seq);
int td_async_drain(td_async_handle ah);
int64_t td_async_in_flight(td_async_handle ah);

// Deep-copies inside the engine (safe: caller may free buffers on return).
int64_t td_save(td_handle h, const char* name, const char* tensors_meta,
                const void* const* datas, const uint64_t* nbytes);

// Save with per-phase timing/cost stats (algorithm-effectiveness benches).
// All fields are zeroed then filled on success; timing granularity is ms.
typedef struct {
  double encode_ms;      // candidate encoding (parallel phase, cumulative CPU)
  double encode_wall_ms; // wall time of the encode phase
  double probe_ms;       // dedup probes
  double base_ms;        // delta base materialization (cache/chain walk)
  double batch_put_ms;   // content+delta batch writes incl. fsync
  double manifest_ms;    // manifest serialize + fsync + rename
  uint64_t logical_bytes;
  uint64_t content_bytes;
  uint64_t delta_bytes;
  uint64_t blocks_ref;
  uint64_t blocks_delta;
  uint64_t blocks_full;
} td_save_stats;
int64_t td_save_ex(td_handle h, const char* name, const char* tensors_meta,
                   const void* const* datas, const uint64_t* nbytes,
                   td_save_stats* stats_out);

// Resolve a checkpoint name to its latest committed ID, or -1 if missing.
int64_t td_checkpoint_id_by_name(td_handle h, const char* name);

// Returns metadata (wire format above, with nbytes filled) for a stored
// checkpoint. Caller frees with td_free_str.
char* td_restore_info(td_handle h, uint64_t checkpoint_id);
char* td_restore_info_by_name(td_handle h, const char* name);

// Fills caller-allocated buffers for the given checkpoint. tensors_meta must
// describe the same tensors in the same order as td_restore_info returned.
// bufs[i] must have nbytes[i] writable bytes.
int td_restore(td_handle h, uint64_t checkpoint_id, const char* tensors_meta,
               void* const* bufs, const uint64_t* nbytes);
int td_restore_by_name(td_handle h, const char* name, const char* tensors_meta,
                       void* const* bufs, const uint64_t* nbytes);

// Returns one checkpoint per line: id \t name \t created_sec \t n_tensors.
char* td_list_checkpoints(td_handle h);

// Checkpoint lifecycle management & crash-safe block-level compaction (v3).
typedef struct {
  uint64_t checkpoints_before;
  uint64_t checkpoints_after;
  uint64_t checkpoints_deleted;
  uint64_t blocks_rebased;
  uint64_t blocks_copied_full;
  uint64_t blocks_dedup_ref;
  uint64_t blocks_copied_delta;
  uint64_t bytes_before;
  uint64_t bytes_after;
  uint64_t bytes_reclaimed;
  double elapsed_ms;
} td_compact_stats;

int td_delete_checkpoints(td_handle h, const uint64_t* ids, uint64_t count,
                          td_compact_stats* stats_out);
int td_retain_last(td_handle h, uint64_t keep_count, td_compact_stats* stats_out);
int td_compact(td_handle h, td_compact_stats* stats_out);

const char* td_last_error();
void td_free_str(char* s);

// Library version string (static storage, do not free).
const char* td_version();

#ifdef __cplusplus
}
#endif
