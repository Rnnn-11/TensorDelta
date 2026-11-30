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

// enable_delta: 0 = dedup-only, 1 = adaptive deltas.
td_handle td_engine_open(const char* root, uint64_t block_size, int enable_delta,
                         int zstd_level, uint64_t max_chain_depth);
void td_engine_close(td_handle h);

// Deep-copies inside the engine (safe: caller may free buffers on return).
int64_t td_save(td_handle h, const char* name, const char* tensors_meta,
                const void* const* datas, const uint64_t* nbytes);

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

const char* td_last_error();
void td_free_str(char* s);

// Library version string (static storage, do not free).
const char* td_version();

#ifdef __cplusplus
}
#endif
