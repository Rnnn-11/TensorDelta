// TensorDelta - c_api.cpp
#include "c_api.hpp"

#include "async_writer.hpp"
#include "engine.hpp"

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace td;

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }

struct WireTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t nbytes = 0;
};

bool parse_meta(const char* meta, std::vector<WireTensor>& out, std::string& err) {
  out.clear();
  std::istringstream ss(meta ? meta : "");
  std::string line;
  while (std::getline(ss, line)) {
    if (line.empty()) continue;
    // name \t dtype \t shape \t nbytes
    size_t p1 = line.find('\t');
    size_t p2 = line.find('\t', p1 == std::string::npos ? 0 : p1 + 1);
    size_t p3 = line.find('\t', p2 == std::string::npos ? 0 : p2 + 1);
    if (p1 == std::string::npos || p2 == std::string::npos) {
      err = "malformed tensor meta line: " + line;
      return false;
    }
    WireTensor t;
    t.name = line.substr(0, p1);
    t.dtype = line.substr(p1 + 1, p2 - p1 - 1);
    std::string shape_str = p3 == std::string::npos ? line.substr(p2 + 1)
                                                    : line.substr(p2 + 1, p3 - p2 - 1);
    if (!shape_str.empty()) {
      std::stringstream sh(shape_str);
      std::string dim;
      while (std::getline(sh, dim, ',')) {
        try {
          t.shape.push_back(std::stoll(dim));
        } catch (...) {
          err = "bad dim in shape: " + dim;
          return false;
        }
      }
    }
    if (p3 != std::string::npos) {
      try {
        t.nbytes = std::stoull(line.substr(p3 + 1));
      } catch (...) {
        err = "bad nbytes in meta line: " + line;
        return false;
      }
    }
    if (t.name.find('\t') != std::string::npos || t.name.find('\n') != std::string::npos) {
      err = "tensor name contains tab/newline: " + t.name;
      return false;
    }
    out.push_back(std::move(t));
  }
  return true;
}

std::string emit_meta(const std::vector<TensorMeta>& metas) {
  std::ostringstream ss;
  for (const auto& m : metas) {
    ss << m.name << '\t' << m.dtype << '\t';
    for (size_t i = 0; i < m.shape.size(); ++i) {
      if (i) ss << ',';
      ss << m.shape[i];
    }
    ss << '\t' << m.nbytes << '\n';
  }
  return ss.str();
}

struct CAsyncWriter {
  AsyncWriter writer;
  std::mutex mu;
  std::unordered_map<int64_t, AsyncWriter::Handle> handles;

  CAsyncWriter(Engine& e, AsyncConfig cfg) : writer(e, cfg) {}
};

bool build_tensors(const char* tensors_meta, const void* const* datas, const uint64_t* nbytes,
                   std::vector<TensorData>& tensors, std::string& err) {
  std::vector<WireTensor> wt;
  if (!parse_meta(tensors_meta, wt, err)) return false;
  tensors.clear();
  tensors.reserve(wt.size());
  for (size_t i = 0; i < wt.size(); ++i) {
    TensorData t;
    t.meta.name = wt[i].name;
    t.meta.dtype = wt[i].dtype;
    t.meta.shape = wt[i].shape;
    uint64_t expected = 1;
    for (int64_t d : wt[i].shape) expected *= static_cast<uint64_t>(d);
    uint64_t n = nbytes ? nbytes[i] : 0;
    if (n == 0) n = expected * dtype_size(wt[i].dtype);
    if (n != expected * dtype_size(wt[i].dtype) && expected > 0) {
      err = "tensor '" + wt[i].name + "': payload " + std::to_string(n) +
            " bytes != shape/dtype size " + std::to_string(expected * dtype_size(wt[i].dtype));
      return false;
    }
    t.meta.nbytes = n;
    t.data = static_cast<const uint8_t*>(datas ? datas[i] : nullptr);
    tensors.push_back(t);
  }
  return true;
}

}  // namespace

extern "C" {

td_handle td_engine_open(const char* root, uint64_t block_size, int enable_delta,
                         int zstd_level, uint64_t max_chain_depth) {
  try {
    EngineParams p;
    p.block_size = block_size;
    p.enable_delta = enable_delta != 0;
    p.zstd_level = zstd_level;
    p.max_chain_depth = static_cast<uint32_t>(max_chain_depth);
    return static_cast<td_handle>(new Engine(root ? root : "", p));
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

td_handle td_engine_open_ex(const char* root, const td_engine_config* cfg) {
  try {
    EngineParams p;
    if (cfg) {
      if (cfg->block_size > 0) p.block_size = cfg->block_size;
      p.enable_delta = cfg->enable_delta != 0;
      p.disable_dedup = cfg->disable_dedup != 0;
      p.enable_shuffle = cfg->enable_shuffle != 0;
      p.predict_mode = cfg->predict_mode != 0;
      p.verify_dedup_bytes = cfg->verify_dedup_bytes != 0;
      if (cfg->zstd_level > 0) p.zstd_level = cfg->zstd_level;
      if (cfg->max_chain_depth > 0) p.max_chain_depth = static_cast<uint32_t>(cfg->max_chain_depth);
      p.encode_threads = cfg->encode_threads;
      p.restore_threads = cfg->restore_threads;
      p.base_cache_budget = cfg->base_cache_bytes;
      p.force_strategy = cfg->force_strategy;
      p.compress_full = cfg->compress_full != 0;
    }
    return static_cast<td_handle>(new Engine(root ? root : "", p));
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void td_engine_close(td_handle h) { delete static_cast<Engine*>(h); }

td_async_handle td_async_open(td_handle engine, uint64_t queue_depth) {
  try {
    if (!engine) {
      set_error("td_async_open: null engine handle");
      return nullptr;
    }
    AsyncConfig cfg;
    cfg.queue_depth = queue_depth > 0 ? static_cast<size_t>(queue_depth) : 2;
    return static_cast<td_async_handle>(new CAsyncWriter(*static_cast<Engine*>(engine), cfg));
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void td_async_close(td_async_handle ah) { delete static_cast<CAsyncWriter*>(ah); }

int64_t td_async_stage(td_async_handle ah, const char* name, const char* tensors_meta,
                       const void* const* datas, const uint64_t* nbytes,
                       int timeout_ms, double* stage_ms_out) {
  try {
    if (!ah) {
      set_error("td_async_stage: null async handle");
      return -1;
    }
    std::vector<TensorData> tensors;
    std::string err;
    if (!build_tensors(tensors_meta, datas, nbytes, tensors, err)) {
      set_error(err);
      return -1;
    }
    auto* aw = static_cast<CAsyncWriter*>(ah);
    AsyncWriter::Handle h =
        aw->writer.stage(name ? name : "", tensors, timeout_ms, stage_ms_out);
    int64_t seq = static_cast<int64_t>(h.seq());
    {
      std::lock_guard<std::mutex> lk(aw->mu);
      aw->handles.emplace(seq, std::move(h));
    }
    return seq;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int64_t td_async_await(td_async_handle ah, int64_t job_seq) {
  try {
    if (!ah) {
      set_error("td_async_await: null async handle");
      return -1;
    }
    auto* aw = static_cast<CAsyncWriter*>(ah);
    std::unique_ptr<AsyncWriter::Handle> hptr;
    {
      std::lock_guard<std::mutex> lk(aw->mu);
      auto it = aw->handles.find(job_seq);
      if (it == aw->handles.end()) {
        set_error("td_async_await: unknown job seq " + std::to_string(job_seq));
        return -1;
      }
      hptr = std::make_unique<AsyncWriter::Handle>(it->second);
      aw->handles.erase(it);
    }
    SaveResult r = aw->writer.await(*hptr);
    return static_cast<int64_t>(r.checkpoint_id);
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int td_async_durable(td_async_handle ah, int64_t job_seq) {
  try {
    if (!ah) {
      set_error("td_async_durable: null async handle");
      return -1;
    }
    auto* aw = static_cast<CAsyncWriter*>(ah);
    std::lock_guard<std::mutex> lk(aw->mu);
    auto it = aw->handles.find(job_seq);
    if (it == aw->handles.end()) {
      set_error("td_async_durable: unknown job seq " + std::to_string(job_seq));
      return -1;
    }
    return aw->writer.durable(it->second) ? 1 : 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int td_async_drain(td_async_handle ah) {
  try {
    if (!ah) {
      set_error("td_async_drain: null async handle");
      return -1;
    }
    auto* aw = static_cast<CAsyncWriter*>(ah);
    aw->writer.drain();
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int64_t td_async_in_flight(td_async_handle ah) {
  if (!ah) {
    set_error("td_async_in_flight: null async handle");
    return -1;
  }
  return static_cast<int64_t>(static_cast<CAsyncWriter*>(ah)->writer.in_flight());
}

namespace {
int64_t save_impl(td_handle h, const char* name, const char* tensors_meta,
                  const void* const* datas, const uint64_t* nbytes,
                  td_save_stats* stats_out) {
  std::vector<TensorData> tensors;
  std::string err;
  if (!build_tensors(tensors_meta, datas, nbytes, tensors, err)) {
    set_error(err);
    return -1;
  }
  SaveResult r = static_cast<Engine*>(h)->save(name ? name : "", tensors);
  if (stats_out) {
    stats_out->encode_ms = r.delta.encode_ms;
    stats_out->encode_wall_ms = r.delta.encode_wall_ms;
    stats_out->probe_ms = r.delta.probe_ms;
    stats_out->base_ms = r.delta.base_ms;
    stats_out->batch_put_ms = r.delta.batch_put_ms;
    stats_out->manifest_ms = r.delta.manifest_ms;
    stats_out->logical_bytes = r.logical_bytes;
    stats_out->content_bytes = r.bytes_written;
    stats_out->delta_bytes = r.delta.delta_bytes_written;
    stats_out->blocks_ref = r.blocks_dedup;
    stats_out->blocks_delta = r.delta.blocks_delta;
    stats_out->blocks_full = r.delta.blocks_full_new;
  }
  return static_cast<int64_t>(r.checkpoint_id);
}
}  // namespace

int64_t td_save(td_handle h, const char* name, const char* tensors_meta,
                const void* const* datas, const uint64_t* nbytes) {
  try {
    return save_impl(h, name, tensors_meta, datas, nbytes, nullptr);
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int64_t td_save_ex(td_handle h, const char* name, const char* tensors_meta,
                   const void* const* datas, const uint64_t* nbytes,
                   td_save_stats* stats_out) {
  try {
    if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
    return save_impl(h, name, tensors_meta, datas, nbytes, stats_out);
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int64_t td_checkpoint_id_by_name(td_handle h, const char* name) {
  try {
    return static_cast<int64_t>(static_cast<Engine*>(h)->latest_checkpoint_id(name ? name : ""));
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

static char* restore_info_impl(Engine* e, uint64_t id) {
  try {
    std::vector<CheckpointEntry> cps = e->list_checkpoints();
    const CheckpointEntry* found = nullptr;
    for (const auto& cp : cps)
      if (cp.id == id) found = &cp;
    if (!found) {
      set_error("checkpoint id " + std::to_string(id) + " not found");
      return nullptr;
    }
    std::vector<TensorMeta> metas;
    metas.reserve(found->tensors.size());
    for (const auto& t : found->tensors) metas.push_back(t.meta);
    std::string out = emit_meta(metas);
    char* buf = static_cast<char*>(std::malloc(out.size() + 1));
    if (!buf) {
      set_error("oom");
      return nullptr;
    }
    std::memcpy(buf, out.c_str(), out.size() + 1);
    return buf;
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

char* td_restore_info(td_handle h, uint64_t checkpoint_id) {
  return restore_info_impl(static_cast<Engine*>(h), checkpoint_id);
}

char* td_restore_info_by_name(td_handle h, const char* name) {
  const int64_t id = td_checkpoint_id_by_name(h, name);
  return id < 0 ? nullptr : td_restore_info(h, static_cast<uint64_t>(id));
}

int td_restore(td_handle h, uint64_t checkpoint_id, const char* tensors_meta,
               void* const* bufs, const uint64_t* nbytes) {
  try {
    Engine* e = static_cast<Engine*>(h);
    std::vector<WireTensor> wt;
    std::string err;
    if (!parse_meta(tensors_meta, wt, err)) {
      set_error(err);
      return -1;
    }
    auto restored = e->restore(checkpoint_id);
    if (restored.size() != wt.size()) {
      set_error("restore: tensor count mismatch (" + std::to_string(restored.size()) + " vs " +
                std::to_string(wt.size()) + ")");
      return -1;
    }
    if (!restored.empty() && (!bufs || !nbytes)) {
      set_error("restore: missing buffer array");
      return -1;
    }
    for (size_t i = 0; i < restored.size(); ++i) {
      const auto& meta = restored[i].meta;
      if (wt[i].name != meta.name || wt[i].dtype != meta.dtype || wt[i].shape != meta.shape) {
        set_error("restore: metadata mismatch for tensor '" + wt[i].name + "'");
        return -1;
      }
      if (nbytes[i] != restored[i].bytes.size()) {
        set_error("restore: buffer size mismatch for tensor '" + wt[i].name + "'");
        return -1;
      }
      if (restored[i].bytes.empty()) continue;
      if (!bufs[i]) {
        set_error("restore: null buffer for tensor '" + wt[i].name + "'");
        return -1;
      }
    }
    for (size_t i = 0; i < restored.size(); ++i) {
      if (!restored[i].bytes.empty())
        std::memcpy(bufs[i], restored[i].bytes.data(), restored[i].bytes.size());
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int td_restore_by_name(td_handle h, const char* name, const char* tensors_meta,
                       void* const* bufs, const uint64_t* nbytes) {
  const int64_t id = td_checkpoint_id_by_name(h, name);
  return id < 0 ? -1 : td_restore(h, static_cast<uint64_t>(id), tensors_meta, bufs, nbytes);
}

char* td_list_checkpoints(td_handle h) {
  try {
    auto cps = static_cast<Engine*>(h)->list_checkpoints();
    std::ostringstream ss;
    for (const auto& cp : cps)
      ss << cp.id << '\t' << cp.name << '\t' << cp.created_unix_sec << '\t'
         << cp.tensors.size() << '\n';
    std::string out = ss.str();
    char* buf = static_cast<char*>(std::malloc(out.size() + 1));
    if (!buf) {
      set_error("oom");
      return nullptr;
    }
    std::memcpy(buf, out.c_str(), out.size() + 1);
    return buf;
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

const char* td_last_error() { return g_last_error.c_str(); }

static void fill_compact_stats(const CompactResult& r, td_compact_stats* out) {
  if (!out) return;
  out->checkpoints_before = r.checkpoints_before;
  out->checkpoints_after = r.checkpoints_after;
  out->checkpoints_deleted = r.checkpoints_deleted;
  out->blocks_rebased = r.blocks_rebased;
  out->blocks_copied_full = r.blocks_copied_full;
  out->blocks_dedup_ref = r.blocks_dedup_ref;
  out->blocks_copied_delta = r.blocks_copied_delta;
  out->bytes_before = r.bytes_before;
  out->bytes_after = r.bytes_after;
  out->bytes_reclaimed = r.bytes_reclaimed;
  out->elapsed_ms = r.elapsed_ms;
}

int td_delete_checkpoints(td_handle h, const uint64_t* ids, uint64_t count,
                          td_compact_stats* stats_out) {
  try {
    if (!h) {
      set_error("td_delete_checkpoints: null engine handle");
      return -1;
    }
    if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
    std::vector<uint64_t> vec;
    if (ids && count > 0) vec.assign(ids, ids + count);
    CompactResult r = static_cast<Engine*>(h)->delete_checkpoints(vec);
    fill_compact_stats(r, stats_out);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int td_retain_last(td_handle h, uint64_t keep_count, td_compact_stats* stats_out) {
  try {
    if (!h) {
      set_error("td_retain_last: null engine handle");
      return -1;
    }
    if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
    CompactResult r = static_cast<Engine*>(h)->retain_last(static_cast<size_t>(keep_count));
    fill_compact_stats(r, stats_out);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int td_compact(td_handle h, td_compact_stats* stats_out) {
  try {
    if (!h) {
      set_error("td_compact: null engine handle");
      return -1;
    }
    if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
    CompactResult r = static_cast<Engine*>(h)->compact();
    fill_compact_stats(r, stats_out);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

void td_free_str(char* s) { std::free(s); }

const char* td_version() { return "tensordelta 0.6.0"; }

}  // extern "C"
