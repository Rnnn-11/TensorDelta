// TensorDelta - c_api.cpp
#include "c_api.hpp"

#include "engine.hpp"

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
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

void td_engine_close(td_handle h) { delete static_cast<Engine*>(h); }

int64_t td_save(td_handle h, const char* name, const char* tensors_meta,
                const void* const* datas, const uint64_t* nbytes) {
  try {
    std::vector<WireTensor> wt;
    std::string err;
    if (!parse_meta(tensors_meta, wt, err)) {
      set_error(err);
      return -1;
    }
    std::vector<TensorData> tensors;
    tensors.reserve(wt.size());
    for (size_t i = 0; i < wt.size(); ++i) {
      TensorData t;
      t.meta.name = wt[i].name;
      t.meta.dtype = wt[i].dtype;
      t.meta.shape = wt[i].shape;
      uint64_t expected = 1;
      for (int64_t d : wt[i].shape) expected *= static_cast<uint64_t>(d);
      // nbytes may be 0 in the meta line; trust the array and fill back.
      uint64_t n = nbytes ? nbytes[i] : 0;
      if (n == 0) n = expected * dtype_size(wt[i].dtype);
      if (n != expected * dtype_size(wt[i].dtype) && expected > 0) {
        set_error("tensor '" + wt[i].name + "': payload " + std::to_string(n) +
                  " bytes != shape/dtype size " + std::to_string(expected * dtype_size(wt[i].dtype)));
        return -1;
      }
      t.meta.nbytes = n;
      t.data = static_cast<const uint8_t*>(datas ? datas[i] : nullptr);
      tensors.push_back(t);
    }
    SaveResult r = static_cast<Engine*>(h)->save(name ? name : "", tensors);
    return static_cast<int64_t>(r.checkpoint_id);
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

static char* restore_info_impl(Engine* e, bool by_name, uint64_t id, const char* name) {
  try {
    std::vector<CheckpointEntry> cps = e->list_checkpoints();
    const CheckpointEntry* found = nullptr;
    if (by_name) {
      for (const auto& cp : cps)
        if (cp.name == (name ? name : "")) found = &cp;  // keep last match
    } else {
      for (const auto& cp : cps)
        if (cp.id == id) found = &cp;
    }
    if (!found) {
      set_error(by_name ? "checkpoint not found: " + std::string(name ? name : "")
                        : "checkpoint id " + std::to_string(id) + " not found");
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
  return restore_info_impl(static_cast<Engine*>(h), false, checkpoint_id, nullptr);
}

char* td_restore_info_by_name(td_handle h, const char* name) {
  return restore_info_impl(static_cast<Engine*>(h), true, 0, name);
}

static int restore_impl(td_handle h, bool by_name, uint64_t id, const char* name,
                        const char* tensors_meta, void* const* bufs, const uint64_t* nbytes) {
  try {
    Engine* e = static_cast<Engine*>(h);
    std::vector<WireTensor> wt;
    std::string err;
    if (!parse_meta(tensors_meta, wt, err)) {
      set_error(err);
      return -1;
    }
    // Resolve id.
    uint64_t target = id;
    if (by_name) {
      std::string want(name ? name : "");
      auto cps = e->list_checkpoints();
      bool hit = false;
      for (const auto& cp : cps)
        if (cp.name == want) {
          target = cp.id;
          hit = true;
        }
      if (!hit) {
        set_error("checkpoint not found: " + want);
        return -1;
      }
    }
    auto restored = e->restore(target);
    if (restored.size() != wt.size()) {
      set_error("restore: tensor count mismatch (" + std::to_string(restored.size()) + " vs " +
                std::to_string(wt.size()) + ")");
      return -1;
    }
    for (size_t i = 0; i < restored.size(); ++i) {
      if (nbytes[i] != restored[i].bytes.size()) {
        set_error("restore: buffer size mismatch for tensor '" + wt[i].name + "'");
        return -1;
      }
      if (restored[i].bytes.empty()) continue;
      if (!bufs[i]) {
        set_error("restore: null buffer for tensor '" + wt[i].name + "'");
        return -1;
      }
      std::memcpy(bufs[i], restored[i].bytes.data(), restored[i].bytes.size());
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int td_restore(td_handle h, uint64_t checkpoint_id, const char* tensors_meta,
               void* const* bufs, const uint64_t* nbytes) {
  return restore_impl(h, false, checkpoint_id, nullptr, tensors_meta, bufs, nbytes);
}

int td_restore_by_name(td_handle h, const char* name, const char* tensors_meta,
                       void* const* bufs, const uint64_t* nbytes) {
  return restore_impl(h, true, 0, name, tensors_meta, bufs, nbytes);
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

void td_free_str(char* s) { std::free(s); }

const char* td_version() { return "tensordelta 0.3.0 (phase 4)"; }

}  // extern "C"
