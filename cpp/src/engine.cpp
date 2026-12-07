// TensorDelta - engine.cpp
#include "engine.hpp"

#include "block.hpp"
#include "codec.hpp"
#include "file_io.hpp"

#include <sys/file.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <map>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace td {

namespace {

void ensure_store_directory(const std::filesystem::path& path) {
  if (std::filesystem::is_directory(path)) return;
  const auto parent = path.parent_path();
  ensure_store_directory(parent);
  const bool created = std::filesystem::create_directory(path);
  try {
    file_io::sync_directory(parent.string());
  } catch (...) {
    if (created) ::rmdir(path.c_str());
    throw;
  }
}

uint64_t unix_now() {
  struct timeval tv;
  ::gettimeofday(&tv, nullptr);
  return static_cast<uint64_t>(tv.tv_sec);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct CompressedFull {
  uint8_t strategy = BlockEntry::kFullRaw;
  std::vector<uint8_t> encoded;  // empty when strategy == kFullRaw
  BlockId payload_id;            // hash of encoded when compressed, else raw content_id
};

CompressedFull maybe_compress_full_block(const uint8_t* raw, uint64_t sz,
                                         const BlockId& raw_id, uint8_t elem_size,
                                         const EngineParams& params) {
  CompressedFull out;
  out.strategy = BlockEntry::kFullRaw;
  out.payload_id = raw_id;
  if (!params.compress_full || params.disable_dedup || sz == 0) return out;

  const size_t threshold =
      static_cast<size_t>(static_cast<double>(sz) * (1.0 - params.min_gain));
  std::vector<uint8_t> cand;
  uint8_t cand_strategy = BlockEntry::kFullRaw;
  if (params.enable_shuffle && elem_size >= 2 && sz >= elem_size) {
    auto shuf = byte_shuffle_rotl1(raw, static_cast<size_t>(sz), elem_size);
    cand = zstd_compress(shuf.data(), shuf.size(), params.zstd_level);
    cand_strategy = BlockEntry::kFullRotShuffleZstd;
  } else {
    cand = zstd_compress(raw, static_cast<size_t>(sz), params.zstd_level);
    cand_strategy = BlockEntry::kFullZstd;
  }
  if (cand.size() <= threshold) {
    out.payload_id = hash_block(cand.data(), cand.size());
    out.encoded = std::move(cand);
    out.strategy = cand_strategy;
  }
  return out;
}

}  // namespace

struct Engine::StoreLock {
  file_io::FdGuard directory;
  explicit StoreLock(const std::string& root) : directory(-1) {
    if (root.empty()) throw std::invalid_argument("store directory must not be empty");
    ensure_store_directory(std::filesystem::absolute(root));
    do {
      directory.fd = ::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    } while (directory.fd < 0 && errno == EINTR);
    if (directory.fd < 0) file_io::throw_errno("open store directory " + root, errno);
    while (::flock(directory.fd, LOCK_EX | LOCK_NB) != 0) {
      if (errno != EINTR) file_io::throw_errno("acquire exclusive store lock " + root, errno);
    }
  }
};

Engine::Engine(std::string root, const EngineParams& params)
    : root_(std::move(root)), params_(params), store_lock_(std::make_unique<StoreLock>(root_)),
      store_(root_, "blocks", false), delta_store_(root_, "deltas", false) {
  if (params_.block_size == 0) throw std::invalid_argument("Engine: block_size must be > 0");
  if (Manifest::load(manifest_path(root_), manifest_)) {
    if (manifest_.block_size != 0 && manifest_.block_size != params_.block_size)
      throw std::runtime_error(
          "Engine: store '" + root_ + "' was created with block_size=" +
          std::to_string(manifest_.block_size) + ", requested " + std::to_string(params_.block_size));
  } else {
    manifest_.block_size = params_.block_size;
  }

  // An absent manifest means there are no committed payloads.
  std::set<std::pair<uint32_t, uint64_t>> ref_content, ref_delta;
  for (const auto& cp : manifest_.checkpoints) {
    for (const auto& t : cp.tensors) {
      const uint8_t elem_size = float_elem_size(t.meta.dtype);
      for (const auto& b : t.blocks) {
        if (b.kind == BlockEntry::kFull) {
          ref_content.emplace(b.loc.segment_id, b.loc.offset);
          const BlockId stored_id =
              (b.strategy == BlockEntry::kFullRaw) ? b.content_id : b.payload_id;
          store_.register_location(stored_id, b.loc);
          content_meta_.emplace(
              b.content_id,
              ContentMeta{b.loc, b.strategy, elem_size, stored_id, b.raw_size});
        } else if (b.kind == BlockEntry::kDelta) {
          ref_delta.emplace(b.loc.segment_id, b.loc.offset);
          delta_store_.register_location(b.payload_id, b.loc);
        }
      }
    }
  }
  for (const auto& cp : manifest_.checkpoints) {
    for (const auto& t : cp.tensors) {
      for (const auto& b : t.blocks) {
        if (b.kind == BlockEntry::kRef && !content_meta_.count(b.content_id))
          throw std::runtime_error("manifest: Ref has no committed Full block: " + b.content_id.hex());
      }
    }
  }
  store_.gc_unreferenced(ref_content);
  delta_store_.gc_unreferenced(ref_delta);
  ::unlink((manifest_path(root_) + ".tmp").c_str());
  // Build O(1) per-checkpoint tensor lookup maps for resolve_block().
  cp_tensor_index_.resize(manifest_.checkpoints.size());
  for (size_t ci = 0; ci < manifest_.checkpoints.size(); ++ci) {
    auto& tmap = cp_tensor_index_[ci];
    const auto& tensors = manifest_.checkpoints[ci].tensors;
    tmap.reserve(tensors.size());
    for (size_t ti = 0; ti < tensors.size(); ++ti) tmap.emplace(tensors[ti].meta.name, ti);
  }
}

void Engine::rebuild_content_meta_locked() {
  content_meta_.clear();
  cp_tensor_index_.clear();
  cp_tensor_index_.resize(manifest_.checkpoints.size());
  for (size_t ci = 0; ci < manifest_.checkpoints.size(); ++ci) {
    const auto& cp = manifest_.checkpoints[ci];
    auto& tmap = cp_tensor_index_[ci];
    tmap.reserve(cp.tensors.size());
    for (size_t ti = 0; ti < cp.tensors.size(); ++ti) {
      const auto& t = cp.tensors[ti];
      tmap.emplace(t.meta.name, ti);
      const uint8_t elem_size = float_elem_size(t.meta.dtype);
      for (const auto& b : t.blocks) {
        if (b.kind == BlockEntry::kFull) {
          const BlockId stored_id =
              (b.strategy == BlockEntry::kFullRaw) ? b.content_id : b.payload_id;
          content_meta_.emplace(
              b.content_id,
              ContentMeta{b.loc, b.strategy, elem_size, stored_id, b.raw_size});
        }
      }
    }
  }
}

void Engine::decode_full_content(const ContentMeta& cm, const BlockId& expected_content_id,
                                 std::vector<uint8_t>& out) const {
  if (cm.full_strategy == BlockEntry::kFullRaw) {
    store_.get_block(expected_content_id, cm.loc, out);
    return;
  }
  std::vector<uint8_t> enc;
  store_.get_block(cm.payload_id, cm.loc, enc);
  if (cm.full_strategy == BlockEntry::kFullZstd) {
    out = zstd_decompress(enc.data(), enc.size(), static_cast<size_t>(cm.raw_size));
  } else if (cm.full_strategy == BlockEntry::kFullShuffleZstd) {
    auto shuf = zstd_decompress(enc.data(), enc.size(), static_cast<size_t>(cm.raw_size));
    out = byte_unshuffle(shuf.data(), shuf.size(), cm.elem_size);
  } else if (cm.full_strategy == BlockEntry::kFullRotShuffleZstd) {
    auto shuf = zstd_decompress(enc.data(), enc.size(), static_cast<size_t>(cm.raw_size));
    out = byte_unshuffle_rotr1(shuf.data(), shuf.size(), cm.elem_size);
  } else {
    throw std::runtime_error("decode_full_content: unsupported full strategy " +
                             std::to_string(cm.full_strategy));
  }
  if (out.size() != cm.raw_size)
    throw std::runtime_error("decode_full_content: size mismatch for id " +
                             expected_content_id.hex());
  BlockId actual = hash_block(out.data(), out.size());
  if (!(actual == expected_content_id))
    throw std::runtime_error("decode_full_content: raw content hash mismatch for id " +
                             expected_content_id.hex());
}

bool Engine::probe_content(const BlockId& content_id, const uint8_t* payload,
                           uint64_t size, bool verify_bytes) const {
  auto it = content_meta_.find(content_id);
  if (it == content_meta_.end()) return false;
  if (!verify_bytes) return true;
  const ContentMeta& cm = it->second;
  if (cm.raw_size != size)
    throw std::runtime_error("probe: 128-bit hash collision suspected for id " +
                             content_id.hex() + " (size mismatch)");
  std::vector<uint8_t> stored;
  decode_full_content(cm, content_id, stored);
  if (stored.size() != size ||
      (size > 0 && std::memcmp(stored.data(), payload, static_cast<size_t>(size)) != 0))
    throw std::runtime_error("probe: 128-bit hash collision suspected for id " +
                             content_id.hex() + " (bytes differ but hashes match)");
  return true;
}

Engine::Engine(std::string root, uint64_t block_size) : Engine(std::move(root), [block_size] {
  EngineParams p;
  p.block_size = block_size;
  return p;
}()) {}

Engine::~Engine() = default;

SaveResult Engine::save(const std::string& checkpoint_name,
                        const std::vector<TensorData>& tensors) {
  std::lock_guard<std::mutex> lk(state_mu_);
  if (write_requires_reopen_)
    throw std::runtime_error("previous manifest publication has uncertain durability; reopen the store before saving");
  SaveResult result;

  // --- Split and hash all blocks ---
  std::vector<std::vector<BlockRef>> per_tensor_refs(tensors.size());
  std::vector<BlockId> ids;
  std::vector<const uint8_t*> payloads;
  std::vector<uint64_t> sizes;
  std::vector<uint8_t> elem_sizes;
  size_t total_blocks = 0;
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    const auto& t = tensors[ti];
    if (t.meta.nbytes > 0 && t.data == nullptr)
      throw std::invalid_argument("save: tensor '" + t.meta.name + "' has null data");
    per_tensor_refs[ti] = split_into_blocks(t.data, t.meta.nbytes, params_.block_size);
    total_blocks += per_tensor_refs[ti].size();
    result.logical_bytes += t.meta.nbytes;
  }
  ids.resize(total_blocks);
  payloads.reserve(total_blocks);
  sizes.reserve(total_blocks);
  elem_sizes.reserve(total_blocks);
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    const uint8_t es = float_elem_size(tensors[ti].meta.dtype);
    for (const auto& r : per_tensor_refs[ti]) {
      payloads.push_back(tensors[ti].data + r.offset);
      sizes.push_back(r.size);
      elem_sizes.push_back(es);
    }
  }
  {
    int hash_nt = params_.encode_threads;
    if (hash_nt <= 0) hash_nt = static_cast<int>(std::thread::hardware_concurrency());
    hash_nt = std::max(1, std::min<int>(hash_nt, static_cast<int>(total_blocks / 16)));
    if (hash_nt <= 1 || total_blocks < 32) {
      for (size_t k = 0; k < total_blocks; ++k) ids[k] = hash_block(payloads[k], sizes[k]);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(hash_nt - 1));
      for (int tid = 1; tid < hash_nt; ++tid) {
        pool.emplace_back([&, tid] {
          for (size_t k = static_cast<size_t>(tid); k < total_blocks;
               k += static_cast<size_t>(hash_nt))
            ids[k] = hash_block(payloads[k], sizes[k]);
        });
      }
      for (size_t k = 0; k < total_blocks; k += static_cast<size_t>(hash_nt))
        ids[k] = hash_block(payloads[k], sizes[k]);
      for (auto& th : pool) th.join();
    }
  }

  // --- Previous checkpoint's tensor index (delta bases) ---
  const CheckpointEntry* prev_cp =
      manifest_.checkpoints.empty() ? nullptr : &manifest_.checkpoints.back();
  int prev_pos = static_cast<int>(manifest_.checkpoints.size()) - 1;
  std::map<std::string, size_t> prev_tensor_by_name;
  if (prev_cp) {
    for (size_t i = 0; i < prev_cp->tensors.size(); ++i)
      prev_tensor_by_name.emplace(prev_cp->tensors[i].meta.name, i);
  }

  // --- Classify every block BEFORE writing anything ---
  // Representation order of preference:
  //   1. Ref     : content already stored (probe = hash hit + byte compare)
  //   2. Delta   : adaptive XOR encoding against previous checkpoint wins
  //   3. Full    : new content block (batched into one put at the end)
  CheckpointEntry cp;
  cp.id = manifest_.seq + 1;
  cp.created_unix_sec = unix_now();
  cp.name = checkpoint_name;
  cp.tensors.resize(tensors.size());

  std::vector<BlockEntry> entries(total_blocks);
  std::vector<size_t> pending_full;      // indices to batch-write as Full
  std::vector<std::vector<uint8_t>> pending_delta_payloads;  // batched delta writes
  std::vector<BlockId> pending_delta_ids;
  std::vector<size_t> pending_delta_slots;

  // Deferred delta decisions (parallel encode phase). decided[k]:
  // 0 = needs finalization, 1 = task created, 2 = finalized.
  struct EncodeTask {
    size_t k = 0;
    std::shared_ptr<const std::vector<uint8_t>> base;  // non-null on base_cache hit
    // Populated on base_cache miss so workers resolve from disk in parallel
    // (freeing each resolved buffer right after encoding to cap peak RSS).
    uint32_t miss_cp_pos = 0;
    const std::string* miss_tensor_name = nullptr;
    uint32_t miss_bidx = 0;
    uint64_t size = 0;
    uint32_t chain = 0;
    uint8_t elem_size = 1;
    BlockId base_content_id;
    DeltaParams dp;
    bool has_force = false;
    DeltaStrategy forced = DeltaStrategy::kFull;
    double base_ms = 0.0;
    double dec_ms = 0.0;
    DeltaDecision dec;
  };
  // --- Parallel dedup probe (v4.1: base_cache fast-path + parallel cold verify) ---
  // Uses in-memory base_cache_ (immutable shared_ptr validated by content_id) to
  // avoid disk read + Zstd decompress on frozen/repeated blocks (e.g. LoRA base)
  // while keeping 100% full byte-for-byte memcmp verification when enabled.
  std::vector<uint8_t> dedup_hits(total_blocks, 0);
  if (!params_.disable_dedup && !content_meta_.empty() && total_blocks > 0) {
    auto t_probe = std::chrono::steady_clock::now();
    struct ProbeTask {
      size_t k = 0;
      std::shared_ptr<const std::vector<uint8_t>> cached;  // non-null -> in-RAM memcmp
    };
    std::vector<ProbeTask> probe_tasks;
    probe_tasks.reserve(total_blocks);
    size_t pk = 0;
    for (size_t ti = 0; ti < tensors.size(); ++ti) {
      const std::string& tname = tensors[ti].meta.name;
      for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++pk) {
        if (!content_meta_.count(ids[pk])) continue;
        if (!params_.verify_dedup_bytes) {
          dedup_hits[pk] = 1;
          continue;
        }
        ProbeTask pt;
        pt.k = pk;
        auto cit = base_cache_.find(BaseKey{tname, static_cast<uint32_t>(bi)});
        if (cit != base_cache_.end() && cit->second.content_id == ids[pk]) {
          pt.cached = cit->second.bytes;
        }
        probe_tasks.push_back(std::move(pt));
      }
    }
    if (!probe_tasks.empty()) {
      auto verify_one = [&](const ProbeTask& pt) {
        const size_t k = pt.k;
        if (pt.cached) {
          if (pt.cached->size() != sizes[k] ||
              (sizes[k] > 0 &&
               std::memcmp(pt.cached->data(), payloads[k], static_cast<size_t>(sizes[k])) != 0))
            throw std::runtime_error("probe: 128-bit hash collision suspected for id " +
                                     ids[k].hex() + " (bytes differ against base_cache)");
        } else {
          if (!probe_content(ids[k], payloads[k], sizes[k], true))
            throw std::runtime_error("probe: missing content_meta entry for id " + ids[k].hex());
        }
        dedup_hits[k] = 1;
      };
      int pnt = params_.encode_threads;
      if (pnt <= 0) pnt = static_cast<int>(std::thread::hardware_concurrency());
      pnt = std::max(1, std::min<int>(pnt, static_cast<int>(probe_tasks.size())));
      if (pnt <= 1 || probe_tasks.size() < 4) {
        for (const auto& pt : probe_tasks) verify_one(pt);
      } else {
        std::vector<std::thread> pool;
        std::exception_ptr eptr;
        std::mutex err_mu;
        for (int tid = 1; tid < pnt; ++tid) {
          pool.emplace_back([&, tid] {
            try {
              for (size_t i = static_cast<size_t>(tid); i < probe_tasks.size();
                   i += static_cast<size_t>(pnt))
                verify_one(probe_tasks[i]);
            } catch (...) {
              std::lock_guard<std::mutex> el(err_mu);
              if (!eptr) eptr = std::current_exception();
            }
          });
        }
        try {
          for (size_t i = 0; i < probe_tasks.size(); i += static_cast<size_t>(pnt))
            verify_one(probe_tasks[i]);
        } catch (...) {
          std::lock_guard<std::mutex> el(err_mu);
          if (!eptr) eptr = std::current_exception();
        }
        for (auto& th : pool) th.join();
        if (eptr) std::rethrow_exception(eptr);
      }
    }
    result.delta.probe_ms += ms_since(t_probe);
  }

  std::vector<EncodeTask> tasks;
  std::vector<uint8_t> decided(total_blocks, 0);
  {
    size_t k = 0;
    for (size_t ti = 0; ti < tensors.size(); ++ti) {
      TensorEntry& te = cp.tensors[ti];
      te.meta = tensors[ti].meta;
      te.blocks.resize(per_tensor_refs[ti].size());
      const uint8_t elem_size = float_elem_size(te.meta.dtype);
      for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++k) {
        BlockEntry& be = entries[k];
        be.content_id = ids[k];
        be.raw_size = sizes[k];

        if (dedup_hits[k]) {
          be.kind = BlockEntry::kRef;
          ++result.blocks_dedup;
          decided[k] = 2;  // finalized as Ref (not a Full candidate)
          continue;
        }

        // Delta candidate decisions are deferred to the parallel encode phase.
        // Short-circuit Rebase BEFORE base lookup / encoding when chain depth
        // already exceeds max_chain_depth (avoids wasted disk walk + zstd).
        if (params_.enable_delta && !params_.disable_dedup && prev_cp) {
          auto it = prev_tensor_by_name.find(te.meta.name);
          const BlockEntry* prev_be = nullptr;
          if (it != prev_tensor_by_name.end() && bi < prev_cp->tensors[it->second].blocks.size())
            prev_be = &prev_cp->tensors[it->second].blocks[bi];

          const uint32_t next_chain =
              (prev_be && prev_be->kind == BlockEntry::kDelta) ? prev_be->chain_depth + 1 : 1;
          if (prev_be && prev_be->raw_size == be.raw_size &&
              next_chain <= params_.max_chain_depth) {
            EncodeTask task;
            task.k = k;
            auto t_base = std::chrono::steady_clock::now();
            BaseKey key{te.meta.name, static_cast<uint32_t>(bi)};
            auto cit = base_cache_.find(key);
            if (cit != base_cache_.end() && cit->second.content_id == prev_be->content_id) {
              ++result.delta.base_cache_hits;
              task.base = cit->second.bytes;  // zero-copy: immutable shared buffer
            } else {
              ++result.delta.base_cache_misses;
              task.miss_cp_pos = static_cast<uint32_t>(prev_pos);
              task.miss_tensor_name = &tensors[ti].meta.name;
              task.miss_bidx = static_cast<uint32_t>(bi);
            }
            result.delta.base_ms += ms_since(t_base);

            task.size = be.raw_size;
            task.chain = next_chain;
            task.elem_size = elem_size;
            task.base_content_id = prev_be->content_id;
            task.dp.zstd_level = params_.zstd_level;
            task.dp.min_gain = params_.min_gain;
            task.dp.sparse_gap = params_.sparse_gap;
            task.dp.restore_weight = params_.restore_weight;
            task.dp.cpu_weight = params_.cpu_weight;
            task.dp.predict = params_.predict_mode;
            task.dp.elem_size = elem_size;
            task.dp.enable_shuffle = params_.enable_shuffle;
            task.has_force = params_.force_strategy >= 0;
            task.forced = params_.force_strategy >= 0
                              ? static_cast<DeltaStrategy>(params_.force_strategy)
                              : DeltaStrategy::kFull;
            tasks.push_back(std::move(task));
            decided[k] = 1;
            continue;
          }
        }
        // No delta candidate possible (or Rebase due to max_chain_depth): store as Full.
        be.kind = BlockEntry::kFull;
        ++result.delta.blocks_full_new;
        ++result.delta.strategy_counts[static_cast<size_t>(DeltaStrategy::kFull)];
        pending_full.push_back(k);
        decided[k] = 2;  // finalized inline
      }
    }
  }

  // --- Parallel candidate encoding (blocks are independent) ---
  {
    auto t_enc_wall = std::chrono::steady_clock::now();
    int nt = params_.encode_threads;
    if (nt <= 0) nt = static_cast<int>(std::thread::hardware_concurrency());
    nt = std::max(1, std::min<int>(nt, static_cast<int>(tasks.size())));
    auto encode_one = [&](EncodeTask& t) {
      std::vector<uint8_t> resolved_local;
      const uint8_t* base_ptr = nullptr;
      if (t.base) {
        base_ptr = t.base->data();
      } else {
        auto tb0 = std::chrono::steady_clock::now();
        uint32_t walk = 0;
        resolve_block(t.miss_cp_pos, *t.miss_tensor_name, t.miss_bidx, resolved_local, walk);
        t.base_ms = ms_since(tb0);
        base_ptr = resolved_local.data();
      }
      auto t0 = std::chrono::steady_clock::now();
      if (t.has_force) {
        t.dec = encode_delta_forced(t.forced, base_ptr, payloads[t.k], t.size, t.dp);
      } else {
        t.dec = encode_delta(base_ptr, payloads[t.k], t.size, t.dp);
      }
      t.dec_ms = ms_since(t0);
    };
    if (nt <= 1 || tasks.empty()) {
      for (auto& t : tasks) encode_one(t);
    } else {
      std::vector<std::thread> pool;
      std::exception_ptr eptr;
      std::mutex err_mu;
      for (int tid = 1; tid < nt; ++tid) {
        pool.emplace_back([&, tid] {
          try {
            for (size_t i = static_cast<size_t>(tid); i < tasks.size();
                 i += static_cast<size_t>(nt))
              encode_one(tasks[i]);
          } catch (...) {
            std::lock_guard<std::mutex> el(err_mu);
            if (!eptr) eptr = std::current_exception();
          }
        });
      }
      try {
        for (size_t i = 0; i < tasks.size(); i += static_cast<size_t>(nt))
          encode_one(tasks[i]);
      } catch (...) {
        std::lock_guard<std::mutex> el(err_mu);
        if (!eptr) eptr = std::current_exception();
      }
      for (auto& th : pool) th.join();
      if (eptr) std::rethrow_exception(eptr);
    }
    for (const auto& t : tasks) {
      result.delta.base_ms += t.base_ms;
      result.delta.encode_ms += t.dec_ms;
    }
    result.delta.encode_wall_ms += ms_since(t_enc_wall);
  }

  // --- Finalize decisions (serial) ---
  for (auto& t : tasks) {
    BlockEntry& be = entries[t.k];
    DeltaStrategy s = t.dec.strategy;
    if (s != DeltaStrategy::kFull && t.chain <= params_.max_chain_depth) {
      BlockId payload_id = hash_block(t.dec.encoded.data(), t.dec.encoded.size());
      pending_delta_payloads.push_back(std::move(t.dec.encoded));
      pending_delta_ids.push_back(payload_id);
      pending_delta_slots.push_back(t.k);
      result.delta.delta_bytes_written += t.dec.encoded_size;
      be.kind = BlockEntry::kDelta;
      be.strategy = static_cast<uint8_t>(s);
      be.payload_id = payload_id;
      be.base_id = t.base_content_id;
      be.chain_depth = t.chain;
      ++result.delta.blocks_delta;
      ++result.delta.strategy_counts[static_cast<size_t>(s)];
      result.delta.max_chain_depth = std::max(result.delta.max_chain_depth, t.chain);
    } else {
      // Forced full or over-deep chain: store as Full.
      be.kind = BlockEntry::kFull;
      ++result.delta.blocks_full_new;
      ++result.delta.strategy_counts[static_cast<size_t>(DeltaStrategy::kFull)];
      pending_full.push_back(t.k);
    }
    decided[t.k] = 2;
  }
  for (size_t k = 0; k < total_blocks; ++k) {
    if (!decided[k]) {
      // Defensive: blocks skipped above (no delta path) were already handled;
      // anything left goes to Full.
      entries[k].kind = BlockEntry::kFull;
      ++result.delta.blocks_full_new;
      ++result.delta.strategy_counts[static_cast<size_t>(DeltaStrategy::kFull)];
      pending_full.push_back(k);
      decided[k] = 2;
    }
  }

  const uint64_t saved_id = cp.id;
  const uint64_t previous_seq = manifest_.seq;
  const uint32_t previous_next_segment = manifest_.next_segment_id;
  const uint32_t previous_next_delta_segment = manifest_.next_delta_segment_id;
  bool checkpoint_added = false;
  bool published = false;
  std::vector<std::pair<BlockId, ContentMeta>> new_content_metas;
  try {
    // --- Optional parallel lossless Full-block compression (v3) ---
    struct FullTask {
      size_t k = 0;
      uint8_t elem_size = 1;
      double enc_ms = 0.0;
      CompressedFull cf;
    };
    std::vector<FullTask> full_tasks;
    std::vector<std::pair<size_t, size_t>> dup_full_slots;  // (k, first_task_idx)
    if (!pending_full.empty()) {
      full_tasks.reserve(pending_full.size());
      std::unordered_map<BlockId, size_t, BlockIdHasher> seen_full;
      for (size_t k : pending_full) {
        if (!params_.disable_dedup) {
          auto it = seen_full.find(ids[k]);
          if (it != seen_full.end()) {
            const size_t first_k = full_tasks[it->second].k;
            if (params_.verify_dedup_bytes) {
              if (sizes[k] != sizes[first_k] ||
                  (sizes[k] > 0 &&
                   std::memcmp(payloads[k], payloads[first_k], static_cast<size_t>(sizes[k])) != 0))
                throw std::runtime_error("save: 128-bit hash collision suspected for id " +
                                         ids[k].hex() + " (intra-checkpoint bytes differ)");
            }
            dup_full_slots.emplace_back(k, it->second);
            continue;
          }
          seen_full.emplace(ids[k], full_tasks.size());
        }
        FullTask ft;
        ft.k = k;
        ft.elem_size = elem_sizes[k];
        ft.cf.strategy = BlockEntry::kFullRaw;
        ft.cf.payload_id = ids[k];
        full_tasks.push_back(std::move(ft));
      }

      if (params_.compress_full && !params_.disable_dedup && !full_tasks.empty()) {
        auto t_fc_wall = std::chrono::steady_clock::now();
        int fnt = params_.encode_threads;
        if (fnt <= 0) fnt = static_cast<int>(std::thread::hardware_concurrency());
        fnt = std::max(1, std::min<int>(fnt, static_cast<int>(full_tasks.size())));
        auto compress_one = [&](FullTask& ft) {
          auto t0 = std::chrono::steady_clock::now();
          ft.cf = maybe_compress_full_block(payloads[ft.k], sizes[ft.k], ids[ft.k],
                                            ft.elem_size, params_);
          ft.enc_ms = ms_since(t0);
        };
        if (fnt <= 1) {
          for (auto& ft : full_tasks) compress_one(ft);
        } else {
          std::vector<std::thread> pool;
          std::exception_ptr eptr;
          std::mutex err_mu;
          for (int tid = 1; tid < fnt; ++tid) {
            pool.emplace_back([&, tid] {
              try {
                for (size_t i = static_cast<size_t>(tid); i < full_tasks.size();
                     i += static_cast<size_t>(fnt))
                  compress_one(full_tasks[i]);
              } catch (...) {
                std::lock_guard<std::mutex> el(err_mu);
                if (!eptr) eptr = std::current_exception();
              }
            });
          }
          try {
            for (size_t i = 0; i < full_tasks.size(); i += static_cast<size_t>(fnt))
              compress_one(full_tasks[i]);
          } catch (...) {
            std::lock_guard<std::mutex> el(err_mu);
            if (!eptr) eptr = std::current_exception();
          }
          for (auto& th : pool) th.join();
          if (eptr) std::rethrow_exception(eptr);
        }
        for (const auto& ft : full_tasks) result.delta.encode_ms += ft.enc_ms;
        result.delta.encode_wall_ms += ms_since(t_fc_wall);
      }
    }

    // --- Batch-write Full blocks ---
    auto t_put = std::chrono::steady_clock::now();
    if (!full_tasks.empty()) {
      std::vector<BlockId> pids;
      std::vector<const uint8_t*> ppay;
      std::vector<uint64_t> psz;
      pids.reserve(full_tasks.size());
      ppay.reserve(full_tasks.size());
      psz.reserve(full_tasks.size());
      for (const auto& ft : full_tasks) {
        if (ft.cf.strategy == BlockEntry::kFullRaw) {
          pids.push_back(ids[ft.k]);
          ppay.push_back(payloads[ft.k]);
          psz.push_back(sizes[ft.k]);
        } else {
          pids.push_back(ft.cf.payload_id);
          ppay.push_back(ft.cf.encoded.data());
          psz.push_back(ft.cf.encoded.size());
        }
      }
      BlockStore::PutStats ps =
          store_.put_blocks(pids, ppay, psz, !params_.disable_dedup, params_.verify_dedup_bytes);
      result.blocks_new = ps.blocks_new;
      result.bytes_written = ps.bytes_written;
      new_content_metas.reserve(full_tasks.size());
      for (size_t i = 0; i < full_tasks.size(); ++i) {
        const auto& ft = full_tasks[i];
        BlockEntry& be = entries[ft.k];
        be.strategy = ft.cf.strategy;
        be.payload_id = (ft.cf.strategy == BlockEntry::kFullRaw) ? BlockId{} : ft.cf.payload_id;
        be.loc = ps.locations[i];
        if (ft.cf.strategy != BlockEntry::kFullRaw) ++result.delta.blocks_full_compressed;
        if (!params_.disable_dedup) {
          const BlockId stored_id =
              (ft.cf.strategy == BlockEntry::kFullRaw) ? ids[ft.k] : ft.cf.payload_id;
          new_content_metas.emplace_back(
              ids[ft.k],
              ContentMeta{ps.locations[i], ft.cf.strategy, ft.elem_size, stored_id, sizes[ft.k]});
        }
      }
      // Link intra-checkpoint duplicate Full blocks.
      for (const auto& dup : dup_full_slots) {
        const size_t k = dup.first;
        const size_t first_k = full_tasks[dup.second].k;
        const BlockEntry& src_be = entries[first_k];
        const bool is_shuffled_full =
            (src_be.strategy == BlockEntry::kFullShuffleZstd ||
             src_be.strategy == BlockEntry::kFullRotShuffleZstd);
        if (is_shuffled_full && elem_sizes[k] != elem_sizes[first_k]) {
          // Cross-dtype duplicate of a shuffled compressed Full block: emit Ref so
          // restore decodes via content_meta_[content_id] with the canonical elem_size.
          entries[k].kind = BlockEntry::kRef;
          entries[k].strategy = 0;
          entries[k].payload_id = BlockId{};
          entries[k].loc = BlockLocation{};
          --result.delta.blocks_full_new;
          --result.delta.strategy_counts[static_cast<size_t>(DeltaStrategy::kFull)];
          ++result.blocks_dedup;
        } else {
          entries[k].strategy = src_be.strategy;
          entries[k].payload_id = src_be.payload_id;
          entries[k].loc = src_be.loc;
          if (src_be.strategy != BlockEntry::kFullRaw) ++result.delta.blocks_full_compressed;
        }
      }
    }

    // --- Batch-write Delta payloads (one put + fdatasync per checkpoint) ---
    if (!pending_delta_ids.empty()) {
      std::vector<const uint8_t*> dpay;
      std::vector<uint64_t> dsz;
      dpay.reserve(pending_delta_payloads.size());
      for (const auto& pay : pending_delta_payloads) {
        dpay.push_back(pay.data());
        dsz.push_back(pay.size());
      }
      (void)delta_store_.put_blocks(pending_delta_ids, dpay, dsz, true, params_.verify_dedup_bytes);
      for (size_t i = 0; i < pending_delta_slots.size(); ++i) {
        const BlockLocation* dloc = delta_store_.find(pending_delta_ids[i]);
        if (!dloc) throw std::runtime_error("save: missing delta payload location");
        entries[pending_delta_slots[i]].loc = *dloc;
      }
    }
    result.delta.batch_put_ms += ms_since(t_put);

    // --- Link entries into the checkpoint ---
    size_t k = 0;
    for (size_t ti = 0; ti < tensors.size(); ++ti) {
      TensorEntry& te = cp.tensors[ti];
      for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++k)
        te.blocks[bi] = entries[k];
    }

    // --- Commit atomically ---
    auto t_manifest = std::chrono::steady_clock::now();
    std::unordered_map<std::string, size_t> new_tmap;
    new_tmap.reserve(cp.tensors.size());
    for (size_t ti = 0; ti < cp.tensors.size(); ++ti)
      new_tmap.emplace(cp.tensors[ti].meta.name, ti);
    manifest_.checkpoints.push_back(std::move(cp));
    cp_tensor_index_.push_back(std::move(new_tmap));
    checkpoint_added = true;
    manifest_.next_segment_id = store_.segment_count();
    manifest_.next_delta_segment_id = delta_store_.segment_count();
    manifest_.seq = saved_id;
    manifest_.commit(manifest_path(root_), &published);
    result.delta.manifest_ms += ms_since(t_manifest);
  } catch (...) {
    if (published) {
      // Rename succeeded. Keep its payloads until recovery can observe the
      // manifest that survived, and refuse further writes on this handle.
      for (auto& kv : new_content_metas) content_meta_.emplace(kv.first, kv.second);
      write_requires_reopen_ = true;
    } else {
      if (checkpoint_added) {
        manifest_.checkpoints.pop_back();
        cp_tensor_index_.pop_back();
      }
      manifest_.seq = previous_seq;
      manifest_.next_segment_id = previous_next_segment;
      manifest_.next_delta_segment_id = previous_next_delta_segment;
      store_.discard_current_segment();
      delta_store_.discard_current_segment();
    }
    throw;
  }
  for (auto& kv : new_content_metas) content_meta_.emplace(kv.first, kv.second);
  store_.seal_segment();
  delta_store_.seal_segment();

  // --- Refresh in-memory base cache with the JUST-COMMITTED checkpoint ---
  // The next save computes deltas against `manifest_.checkpoints.back()`,
  // so caching the current checkpoint's blocks turns consecutive saves from
  // 0% hit rate (repeated disk chain walks) into 100% cache hits within budget.
  // v4.1: reuse unchanged immutable shared_ptr entries zero-copy (eliminates
  // ~474 MiB/step realloc+memcpy on LoRA frozen bases).
  try {
    if (params_.enable_delta && !params_.disable_dedup && params_.base_cache_budget > 0) {
      std::unordered_map<BaseKey, BaseEntry, BaseKeyHash> next_cache;
      next_cache.reserve(total_blocks);
      uint64_t next_bytes = 0;
      size_t ck = 0;
      for (size_t ti = 0; ti < tensors.size(); ++ti) {
        const std::string& tname = tensors[ti].meta.name;
        for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++ck) {
          uint64_t sz = sizes[ck];
          if (sz == 0 || next_bytes + sz > params_.base_cache_budget) continue;
          BaseKey key{tname, static_cast<uint32_t>(bi)};
          auto old_it = base_cache_.find(key);
          if (old_it != base_cache_.end() && old_it->second.content_id == ids[ck] &&
              old_it->second.bytes && old_it->second.bytes->size() == sz) {
            next_cache.emplace(std::move(key), std::move(old_it->second));
          } else {
            auto buf = std::make_shared<const std::vector<uint8_t>>(payloads[ck], payloads[ck] + sz);
            next_cache.emplace(std::move(key), BaseEntry{ids[ck], std::move(buf)});
          }
          next_bytes += sz;
        }
      }
      base_cache_.swap(next_cache);
      base_cache_bytes_ = next_bytes;
    }
  } catch (const std::bad_alloc&) {
    // Cache allocation is optional once the checkpoint is durable.
    base_cache_.clear();
    base_cache_bytes_ = 0;
  }

  result.checkpoint_id = saved_id;
  return result;
}

std::vector<CheckpointEntry> Engine::list_checkpoints() const {
  std::lock_guard<std::mutex> lk(state_mu_);
  return manifest_.checkpoints;
}

uint64_t Engine::latest_checkpoint_id(const std::string& name) const {
  std::lock_guard<std::mutex> lk(state_mu_);
  const auto& checkpoints = manifest_.checkpoints;
  auto it = std::find_if(checkpoints.rbegin(), checkpoints.rend(),
                         [&](const CheckpointEntry& cp) { return cp.name == name; });
  if (it == checkpoints.rend()) throw std::runtime_error("checkpoint not found: " + name);
  return it->id;
}

const uint8_t* Engine::resolve_block(uint32_t cp_pos, const std::string& tensor_name,
                                     uint32_t bidx, std::vector<uint8_t>& out,
                                     uint32_t& chain_walk,
                                     BlockId* verified_id_out) const {
  if (cp_pos >= manifest_.checkpoints.size())
    throw std::runtime_error("resolve_block: checkpoint position out of range");
  const CheckpointEntry& cp = manifest_.checkpoints[cp_pos];
  const TensorEntry* te = nullptr;
  if (cp_pos < cp_tensor_index_.size()) {
    const auto& tmap = cp_tensor_index_[cp_pos];
    auto tit = tmap.find(tensor_name);
    if (tit != tmap.end() && tit->second < cp.tensors.size()) te = &cp.tensors[tit->second];
  } else {
    for (const auto& t : cp.tensors)
      if (t.meta.name == tensor_name) {
        te = &t;
        break;
      }
  }
  if (!te || bidx >= te->blocks.size())
    throw std::runtime_error("resolve_block: base block not found for tensor '" + tensor_name +
                             "' block " + std::to_string(bidx) + " at checkpoint " + cp.name);
  const BlockEntry& be = te->blocks[bidx];

  ++chain_walk;
  if (be.kind == BlockEntry::kFull) {
    ContentMeta cm;
    cm.loc = be.loc;
    cm.full_strategy = be.strategy;
    cm.elem_size = float_elem_size(te->meta.dtype);
    cm.payload_id = (be.strategy == BlockEntry::kFullRaw) ? be.content_id : be.payload_id;
    cm.raw_size = be.raw_size;
    // decode_full_content already verifies hash_block(out) == be.content_id.
    decode_full_content(cm, be.content_id, out);
    if (verified_id_out) *verified_id_out = be.content_id;
    return out.data();
  }
  if (be.kind == BlockEntry::kRef) {
    auto it = content_meta_.find(be.content_id);
    if (it == content_meta_.end())
      throw std::runtime_error("resolve_block: Ref target missing from content index: " +
                               be.content_id.hex());
    // decode_full_content already verifies hash_block(out) == be.content_id.
    decode_full_content(it->second, be.content_id, out);
    if (verified_id_out) *verified_id_out = be.content_id;
    return out.data();
  }
  // kDelta
  if (cp_pos == 0)
    throw std::runtime_error("resolve_block: delta at first checkpoint (corrupt manifest)");
  std::vector<uint8_t> base;
  BlockId verified_base_id;
  resolve_block(cp_pos - 1, tensor_name, bidx, base, chain_walk, &verified_base_id);
  // Base content was already cryptographically verified against verified_base_id
  // by the recursive resolve_block call above.
  if (base.size() != be.raw_size)
    throw std::runtime_error("resolve_block: base size mismatch for tensor '" + tensor_name + "'");
  if (!(verified_base_id == be.base_id))
    throw std::runtime_error("resolve_block: base content hash mismatch (store drift)");
  // Read + verify the delta payload.
  std::vector<uint8_t> enc;
  delta_store_.get_block(be.payload_id, be.loc, enc);
  out = decode_delta(static_cast<DeltaStrategy>(be.strategy), base.data(), base.size(),
                     enc.data(), enc.size(), float_elem_size(te->meta.dtype));
  if (out.size() != be.raw_size)
    throw std::runtime_error("resolve_block: decoded size mismatch");
  // Final integrity gate: reconstructed bytes must hash to content_id.
  BlockId actual = hash_block(out.data(), out.size());
  if (!(actual == be.content_id))
    throw std::runtime_error("resolve_block: content hash mismatch for tensor '" + tensor_name +
                             "' block " + std::to_string(bidx));
  if (verified_id_out) *verified_id_out = be.content_id;
  return out.data();
}

std::vector<TensorBuffer> Engine::restore(uint64_t checkpoint_id) const {
  std::lock_guard<std::mutex> lk(state_mu_);
  auto it = std::find_if(manifest_.checkpoints.begin(), manifest_.checkpoints.end(),
                         [checkpoint_id](const CheckpointEntry& c) { return c.id == checkpoint_id; });
  if (it == manifest_.checkpoints.end())
    throw std::runtime_error("restore: checkpoint id " + std::to_string(checkpoint_id) +
                             " not found");
  uint32_t cp_pos = static_cast<uint32_t>(it - manifest_.checkpoints.begin());

  struct RestoreTask {
    size_t ti = 0;
    uint32_t bi = 0;
    uint64_t offset = 0;
    uint64_t expected_size = 0;
  };
  std::vector<TensorBuffer> out;
  out.resize(it->tensors.size());
  std::vector<RestoreTask> tasks;
  for (size_t ti = 0; ti < it->tensors.size(); ++ti) {
    const auto& t = it->tensors[ti];
    out[ti].meta = t.meta;
    out[ti].bytes.resize(static_cast<size_t>(t.meta.nbytes));
    uint64_t pos = 0;
    for (uint32_t bi = 0; bi < t.blocks.size(); ++bi) {
      uint64_t sz = t.blocks[bi].raw_size;
      if (pos + sz > out[ti].bytes.size())
        throw std::runtime_error("restore: blocks overflow tensor '" + t.meta.name + "'");
      tasks.push_back({ti, bi, pos, sz});
      pos += sz;
    }
    if (pos != out[ti].bytes.size())
      throw std::runtime_error("restore: blocks underfill tensor '" + t.meta.name + "'");
  }

  auto restore_one = [&](const RestoreTask& task, std::vector<uint8_t>& blk) {
    const auto& t = it->tensors[task.ti];
    uint32_t walk = 0;
    resolve_block(cp_pos, t.meta.name, task.bi, blk, walk);
    if (blk.size() != task.expected_size)
      throw std::runtime_error("restore: block size mismatch for tensor '" + t.meta.name + "'");
    if (!blk.empty())
      std::memcpy(out[task.ti].bytes.data() + task.offset, blk.data(), blk.size());
  };

  int nt = params_.restore_threads > 0 ? params_.restore_threads : params_.encode_threads;
  if (nt <= 0) nt = static_cast<int>(std::thread::hardware_concurrency());
  nt = std::max(1, std::min<int>(nt, static_cast<int>(tasks.size())));

  if (nt <= 1 || tasks.empty()) {
    std::vector<uint8_t> blk;
    for (const auto& task : tasks) restore_one(task, blk);
  } else {
    std::vector<std::thread> pool;
    std::exception_ptr eptr;
    std::mutex err_mu;
    for (int tid = 1; tid < nt; ++tid) {
      pool.emplace_back([&, tid] {
        try {
          std::vector<uint8_t> blk;
          for (size_t i = static_cast<size_t>(tid); i < tasks.size(); i += static_cast<size_t>(nt))
            restore_one(tasks[i], blk);
        } catch (...) {
          std::lock_guard<std::mutex> el(err_mu);
          if (!eptr) eptr = std::current_exception();
        }
      });
    }
    try {
      std::vector<uint8_t> blk;
      for (size_t i = 0; i < tasks.size(); i += static_cast<size_t>(nt))
        restore_one(tasks[i], blk);
    } catch (...) {
      std::lock_guard<std::mutex> el(err_mu);
      if (!eptr) eptr = std::current_exception();
    }
    for (auto& th : pool) th.join();
    if (eptr) std::rethrow_exception(eptr);
  }
  return out;
}

CompactResult Engine::delete_checkpoints(const std::vector<uint64_t>& checkpoint_ids) {
  std::lock_guard<std::mutex> lk(state_mu_);
  if (write_requires_reopen_)
    throw std::runtime_error(
        "previous manifest publication has uncertain durability; reopen the store before deleting");
  std::unordered_set<uint64_t> drop_ids(checkpoint_ids.begin(), checkpoint_ids.end());
  return compact_with_drop_set_locked(drop_ids, false);
}

CompactResult Engine::retain_last(size_t keep_count) {
  std::lock_guard<std::mutex> lk(state_mu_);
  if (write_requires_reopen_)
    throw std::runtime_error(
        "previous manifest publication has uncertain durability; reopen the store before retaining");
  std::unordered_set<uint64_t> drop_ids;
  if (manifest_.checkpoints.size() > keep_count) {
    const size_t n_drop = manifest_.checkpoints.size() - keep_count;
    for (size_t i = 0; i < n_drop; ++i) drop_ids.insert(manifest_.checkpoints[i].id);
  }
  return compact_with_drop_set_locked(drop_ids, false);
}

CompactResult Engine::compact() {
  std::lock_guard<std::mutex> lk(state_mu_);
  if (write_requires_reopen_)
    throw std::runtime_error(
        "previous manifest publication has uncertain durability; reopen the store before compacting");
  std::unordered_set<uint64_t> empty_drop;
  return compact_with_drop_set_locked(empty_drop, true);
}

CompactResult Engine::compact_with_drop_set_locked(
    const std::unordered_set<uint64_t>& drop_ids, bool force_rewrite) {
  auto t0 = std::chrono::steady_clock::now();
  CompactResult res;
  res.checkpoints_before = manifest_.checkpoints.size();
  res.bytes_before = store_.total_segment_bytes() + delta_store_.total_segment_bytes();

  std::vector<size_t> kept_old_indices;
  kept_old_indices.reserve(manifest_.checkpoints.size());
  for (size_t i = 0; i < manifest_.checkpoints.size(); ++i) {
    if (!drop_ids.count(manifest_.checkpoints[i].id)) kept_old_indices.push_back(i);
  }
  res.checkpoints_after = kept_old_indices.size();
  res.checkpoints_deleted = res.checkpoints_before - res.checkpoints_after;

  if (res.checkpoints_deleted == 0 && (!force_rewrite || (res.checkpoints_before == 0 && res.bytes_before == 0))) {
    res.bytes_after = res.bytes_before;
    res.bytes_reclaimed = 0;
    res.elapsed_ms = ms_since(t0);
    return res;
  }

  // Build compacted manifest + staged live payloads while leaving the old
  // manifest and old segment files 100% untouched until atomic rename.
  Manifest new_manifest;
  new_manifest.block_size = manifest_.block_size;
  new_manifest.seq = manifest_.seq + 1;
  new_manifest.checkpoints.reserve(kept_old_indices.size());

  struct BlockSlot {
    size_t cp_idx = 0;
    size_t tensor_idx = 0;
    size_t block_idx = 0;
    size_t payload_idx = 0;
  };
  std::vector<BlockId> new_c_ids;
  std::vector<std::vector<uint8_t>> new_c_payloads;
  std::vector<BlockSlot> c_slots;
  std::unordered_map<BlockId, size_t, BlockIdHasher> live_content_idx;

  std::vector<BlockId> new_d_ids;
  std::vector<std::vector<uint8_t>> new_d_payloads;
  std::vector<BlockSlot> d_slots;
  std::unordered_map<BlockId, size_t, BlockIdHasher> live_delta_idx;

  auto stage_full_raw = [&](size_t new_cp_idx, size_t ti, size_t bi,
                            const BlockId& content_id, const std::vector<uint8_t>& raw,
                            uint8_t elem_size, BlockEntry& dst) {
    if (!params_.disable_dedup && live_content_idx.count(content_id)) {
      dst.kind = BlockEntry::kRef;
      dst.strategy = 0;
      dst.content_id = content_id;
      dst.loc = BlockLocation{};
      dst.payload_id = BlockId{};
      dst.base_id = BlockId{};
      dst.chain_depth = 0;
      dst.raw_size = raw.size();
      ++res.blocks_dedup_ref;
      return;
    }
    CompressedFull cf =
        maybe_compress_full_block(raw.data(), raw.size(), content_id, elem_size, params_);
    const size_t pidx = new_c_payloads.size();
    if (cf.strategy == BlockEntry::kFullRaw) {
      new_c_ids.push_back(content_id);
      new_c_payloads.push_back(raw);
      dst.strategy = BlockEntry::kFullRaw;
      dst.payload_id = BlockId{};
    } else {
      new_c_ids.push_back(cf.payload_id);
      new_c_payloads.push_back(std::move(cf.encoded));
      dst.strategy = cf.strategy;
      dst.payload_id = cf.payload_id;
    }
    dst.kind = BlockEntry::kFull;
    dst.content_id = content_id;
    dst.loc = BlockLocation{};
    dst.base_id = BlockId{};
    dst.chain_depth = 0;
    dst.raw_size = raw.size();
    c_slots.push_back({new_cp_idx, ti, bi, pidx});
    if (!params_.disable_dedup) live_content_idx.emplace(content_id, pidx);
    ++res.blocks_copied_full;
  };

  size_t prev_kept_old_idx = static_cast<size_t>(-1);
  for (size_t new_cp_idx = 0; new_cp_idx < kept_old_indices.size(); ++new_cp_idx) {
    const size_t old_idx = kept_old_indices[new_cp_idx];
    const CheckpointEntry& old_cp = manifest_.checkpoints[old_idx];
    const bool pred_preserved =
        (new_cp_idx > 0 && old_idx > 0 && prev_kept_old_idx == old_idx - 1);

    std::unordered_map<std::string, size_t> prev_new_tensor_map;
    if (pred_preserved) {
      const CheckpointEntry& prev_new_cp = new_manifest.checkpoints[new_cp_idx - 1];
      for (size_t pti = 0; pti < prev_new_cp.tensors.size(); ++pti)
        prev_new_tensor_map.emplace(prev_new_cp.tensors[pti].meta.name, pti);
    }

    CheckpointEntry next_cp;
    next_cp.id = old_cp.id;
    next_cp.created_unix_sec = old_cp.created_unix_sec;
    next_cp.name = old_cp.name;
    next_cp.tensors.resize(old_cp.tensors.size());

    for (size_t ti = 0; ti < old_cp.tensors.size(); ++ti) {
      const TensorEntry& old_te = old_cp.tensors[ti];
      TensorEntry& new_te = next_cp.tensors[ti];
      new_te.meta = old_te.meta;
      new_te.blocks.resize(old_te.blocks.size());
      const uint8_t elem_size = float_elem_size(old_te.meta.dtype);

      const TensorEntry* prev_new_te = nullptr;
      if (pred_preserved) {
        auto pit = prev_new_tensor_map.find(old_te.meta.name);
        if (pit != prev_new_tensor_map.end())
          prev_new_te = &new_manifest.checkpoints[new_cp_idx - 1].tensors[pit->second];
      }

      for (size_t bi = 0; bi < old_te.blocks.size(); ++bi) {
        const BlockEntry& ob = old_te.blocks[bi];
        BlockEntry& nb = new_te.blocks[bi];

        if (ob.kind == BlockEntry::kDelta) {
          // Keep delta verbatim ONLY if its exact base checkpoint immediately
          // precedes this checkpoint in the compacted manifest and chain depth
          // remains within max_chain_depth.
          bool can_keep_delta = false;
          uint32_t next_chain = 1;
          if (pred_preserved && prev_new_te && bi < prev_new_te->blocks.size()) {
            const BlockEntry& prev_b = prev_new_te->blocks[bi];
            next_chain = (prev_b.kind == BlockEntry::kDelta) ? prev_b.chain_depth + 1 : 1;
            if (prev_b.content_id == ob.base_id && prev_b.raw_size == ob.raw_size &&
                next_chain <= params_.max_chain_depth) {
              can_keep_delta = true;
            }
          }

          if (can_keep_delta) {
            size_t d_idx = 0;
            auto dit = live_delta_idx.find(ob.payload_id);
            if (dit != live_delta_idx.end()) {
              d_idx = dit->second;
            } else {
              std::vector<uint8_t> dpay;
              delta_store_.get_block(ob.payload_id, ob.loc, dpay);
              d_idx = new_d_payloads.size();
              new_d_ids.push_back(ob.payload_id);
              new_d_payloads.push_back(std::move(dpay));
              live_delta_idx.emplace(ob.payload_id, d_idx);
            }
            nb = ob;
            nb.loc = BlockLocation{};
            nb.chain_depth = next_chain;
            d_slots.push_back({new_cp_idx, ti, bi, d_idx});
            ++res.blocks_copied_delta;
          } else {
            // Broken delta chain (deleted predecessor) or chain cap exceeded:
            // materialize raw block against the untouched old store and rebase.
            std::vector<uint8_t> raw;
            uint32_t walk = 0;
            resolve_block(static_cast<uint32_t>(old_idx), old_te.meta.name,
                          static_cast<uint32_t>(bi), raw, walk);
            stage_full_raw(new_cp_idx, ti, bi, ob.content_id, raw, elem_size, nb);
            ++res.blocks_rebased;
          }
        } else {
          // kFull or kRef
          if (!params_.disable_dedup && live_content_idx.count(ob.content_id)) {
            nb.kind = BlockEntry::kRef;
            nb.strategy = 0;
            nb.content_id = ob.content_id;
            nb.loc = BlockLocation{};
            nb.payload_id = BlockId{};
            nb.base_id = BlockId{};
            nb.chain_depth = 0;
            nb.raw_size = ob.raw_size;
            ++res.blocks_dedup_ref;
            continue;
          }

          // Resolve canonical source ContentMeta.
          ContentMeta cm;
          if (ob.kind == BlockEntry::kFull) {
            cm.loc = ob.loc;
            cm.full_strategy = ob.strategy;
            cm.elem_size = elem_size;
            cm.payload_id = (ob.strategy == BlockEntry::kFullRaw) ? ob.content_id : ob.payload_id;
            cm.raw_size = ob.raw_size;
          } else {
            auto cit = content_meta_.find(ob.content_id);
            if (cit == content_meta_.end())
              throw std::runtime_error("compact: Ref target missing from content index: " +
                                       ob.content_id.hex());
            cm = cit->second;
          }

          const bool is_shuffled_full =
              (cm.full_strategy == BlockEntry::kFullShuffleZstd ||
               cm.full_strategy == BlockEntry::kFullRotShuffleZstd);
          const bool can_copy_compressed_verbatim =
              (cm.full_strategy == BlockEntry::kFullZstd) ||
              (is_shuffled_full && cm.elem_size == elem_size);

          if (can_copy_compressed_verbatim) {
            std::vector<uint8_t> enc;
            store_.get_block(cm.payload_id, cm.loc, enc);
            const size_t pidx = new_c_payloads.size();
            new_c_ids.push_back(cm.payload_id);
            new_c_payloads.push_back(std::move(enc));
            nb.kind = BlockEntry::kFull;
            nb.strategy = cm.full_strategy;
            nb.content_id = ob.content_id;
            nb.loc = BlockLocation{};
            nb.payload_id = cm.payload_id;
            nb.base_id = BlockId{};
            nb.chain_depth = 0;
            nb.raw_size = ob.raw_size;
            c_slots.push_back({new_cp_idx, ti, bi, pidx});
            if (!params_.disable_dedup) live_content_idx.emplace(ob.content_id, pidx);
            ++res.blocks_copied_full;
          } else if (cm.full_strategy == BlockEntry::kFullRaw && !params_.compress_full) {
            // Fast raw copy (verified by store_.get_block).
            std::vector<uint8_t> raw;
            store_.get_block(ob.content_id, cm.loc, raw);
            const size_t pidx = new_c_payloads.size();
            new_c_ids.push_back(ob.content_id);
            new_c_payloads.push_back(std::move(raw));
            nb.kind = BlockEntry::kFull;
            nb.strategy = BlockEntry::kFullRaw;
            nb.content_id = ob.content_id;
            nb.loc = BlockLocation{};
            nb.payload_id = BlockId{};
            nb.base_id = BlockId{};
            nb.chain_depth = 0;
            nb.raw_size = ob.raw_size;
            c_slots.push_back({new_cp_idx, ti, bi, pidx});
            if (!params_.disable_dedup) live_content_idx.emplace(ob.content_id, pidx);
            ++res.blocks_copied_full;
          } else {
            // Decode (e.g. cross-dtype Ref promotion or v2->v3 compress_full upgrade)
            // and re-stage with canonical elem_size.
            std::vector<uint8_t> raw;
            decode_full_content(cm, ob.content_id, raw);
            stage_full_raw(new_cp_idx, ti, bi, ob.content_id, raw, elem_size, nb);
          }
        }
      }
    }
    new_manifest.checkpoints.push_back(std::move(next_cp));
    prev_kept_old_idx = old_idx;
  }

  // Write compacted payloads ONLY to fresh segments (never mutating old segments).
  store_.seal_segment();
  delta_store_.seal_segment();

  std::set<std::pair<uint32_t, uint64_t>> new_ref_content, new_ref_delta;
  std::unordered_map<BlockId, BlockLocation, BlockIdHasher> new_store_index, new_delta_index;
  bool published = false;
  try {
    if (!new_c_ids.empty()) {
      std::vector<const uint8_t*> cpay;
      std::vector<uint64_t> csz;
      cpay.reserve(new_c_payloads.size());
      csz.reserve(new_c_payloads.size());
      for (const auto& p : new_c_payloads) {
        cpay.push_back(p.data());
        csz.push_back(p.size());
      }
      // dedup=false: compaction already deduplicated live payloads and must write
      // them into the brand-new segment rather than referencing doomed old segments.
      BlockStore::PutStats cps = store_.put_blocks(new_c_ids, cpay, csz, false, false);
      for (const auto& slot : c_slots) {
        BlockEntry& be = new_manifest.checkpoints[slot.cp_idx]
                             .tensors[slot.tensor_idx]
                             .blocks[slot.block_idx];
        be.loc = cps.locations[slot.payload_idx];
        new_ref_content.emplace(be.loc.segment_id, be.loc.offset);
        if (!params_.disable_dedup) {
          const BlockId stored_id =
              (be.strategy == BlockEntry::kFullRaw) ? be.content_id : be.payload_id;
          new_store_index.emplace(stored_id, be.loc);
        }
      }
    }
    if (!new_d_ids.empty()) {
      std::vector<const uint8_t*> dpay;
      std::vector<uint64_t> dsz;
      dpay.reserve(new_d_payloads.size());
      dsz.reserve(new_d_payloads.size());
      for (const auto& p : new_d_payloads) {
        dpay.push_back(p.data());
        dsz.push_back(p.size());
      }
      BlockStore::PutStats dps = delta_store_.put_blocks(new_d_ids, dpay, dsz, false, false);
      for (const auto& slot : d_slots) {
        BlockEntry& be = new_manifest.checkpoints[slot.cp_idx]
                             .tensors[slot.tensor_idx]
                             .blocks[slot.block_idx];
        be.loc = dps.locations[slot.payload_idx];
        new_ref_delta.emplace(be.loc.segment_id, be.loc.offset);
        new_delta_index.emplace(be.payload_id, be.loc);
      }
    }

    new_manifest.next_segment_id = store_.segment_count();
    new_manifest.next_delta_segment_id = delta_store_.segment_count();
    new_manifest.commit(manifest_path(root_), &published);
  } catch (...) {
    if (published) {
      manifest_ = std::move(new_manifest);
      store_.replace_index(std::move(new_store_index));
      delta_store_.replace_index(std::move(new_delta_index));
      rebuild_content_meta_locked();
      base_cache_.clear();
      base_cache_bytes_ = 0;
      write_requires_reopen_ = true;
    } else {
      store_.discard_current_segment();
      delta_store_.discard_current_segment();
    }
    throw;
  }

  // Atomic rename succeeded: switch live state and reclaim 100% of dead old segments.
  manifest_ = std::move(new_manifest);
  store_.replace_index(std::move(new_store_index));
  delta_store_.replace_index(std::move(new_delta_index));
  store_.gc_unreferenced(new_ref_content);
  delta_store_.gc_unreferenced(new_ref_delta);
  store_.seal_segment();
  delta_store_.seal_segment();
  rebuild_content_meta_locked();
  base_cache_.clear();
  base_cache_bytes_ = 0;

  res.bytes_after = store_.total_segment_bytes() + delta_store_.total_segment_bytes();
  res.bytes_reclaimed =
      res.bytes_before > res.bytes_after ? (res.bytes_before - res.bytes_after) : 0;
  res.elapsed_ms = ms_since(t0);
  return res;
}

}  // namespace td
