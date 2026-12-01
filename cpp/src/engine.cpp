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

}  // namespace

struct Engine::StoreLock {
  file_io::FdGuard directory;
  explicit StoreLock(const std::string& root) : directory(-1) {
    if (root.empty()) throw std::invalid_argument("store directory must not be empty");
    ensure_store_directory(std::filesystem::absolute(root));
    directory.fd = ::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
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
      for (const auto& b : t.blocks) {
        if (b.kind == BlockEntry::kFull) {
          ref_content.emplace(b.loc.segment_id, b.loc.offset);
          store_.register_location(b.content_id, b.loc);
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
        if (b.kind == BlockEntry::kRef && !store_.find(b.content_id))
          throw std::runtime_error("manifest: Ref has no committed Full block: " + b.content_id.hex());
      }
    }
  }
  store_.gc_unreferenced(ref_content);
  delta_store_.gc_unreferenced(ref_delta);
  ::unlink((manifest_path(root_) + ".tmp").c_str());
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
  size_t total_blocks = 0;
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    const auto& t = tensors[ti];
    if (t.meta.nbytes > 0 && t.data == nullptr)
      throw std::invalid_argument("save: tensor '" + t.meta.name + "' has null data");
    per_tensor_refs[ti] = split_into_blocks(t.data, t.meta.nbytes, params_.block_size);
    total_blocks += per_tensor_refs[ti].size();
    result.logical_bytes += t.meta.nbytes;
  }
  ids.reserve(total_blocks);
  payloads.reserve(total_blocks);
  sizes.reserve(total_blocks);
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    for (const auto& r : per_tensor_refs[ti]) {
      const uint8_t* p = tensors[ti].data + r.offset;
      ids.push_back(hash_block(p, r.size));
      payloads.push_back(p);
      sizes.push_back(r.size);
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
    std::shared_ptr<const std::vector<uint8_t>> base;  // immutable shared base
    uint64_t size = 0;
    uint32_t chain = 0;
    uint8_t elem_size = 1;
    BlockId base_content_id;
    DeltaParams dp;
    bool has_force = false;
    DeltaStrategy forced = DeltaStrategy::kFull;
    double dec_ms = 0.0;
    DeltaDecision dec;
    const uint8_t* base_data() const { return base->data(); }
  };
  std::vector<EncodeTask> tasks;
  std::vector<uint8_t> decided(total_blocks, 0);
  std::shared_ptr<const std::vector<uint8_t>> base_shared;  // per-block base buffer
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

        auto t_probe = std::chrono::steady_clock::now();
        bool dedup_hit = !params_.disable_dedup &&
                         store_.probe(ids[k], payloads[k], sizes[k], params_.verify_dedup_bytes);
        result.delta.probe_ms += ms_since(t_probe);
        if (dedup_hit) {
          be.kind = BlockEntry::kRef;
          ++result.blocks_dedup;
          decided[k] = 2;  // finalized as Ref (not a Full candidate)
          continue;
        }

        // Delta candidate decisions are deferred to the parallel encode
        // phase; collect tasks here (serial: probe + base materialization).
        if (params_.enable_delta && !params_.disable_dedup && prev_cp) {
          auto it = prev_tensor_by_name.find(te.meta.name);
          const BlockEntry* prev_be = nullptr;
          if (it != prev_tensor_by_name.end() && bi < prev_cp->tensors[it->second].blocks.size())
            prev_be = &prev_cp->tensors[it->second].blocks[bi];

          if (prev_be && prev_be->raw_size == be.raw_size) {
            // Materialize the base: hit the base cache (validated by
            // content_id, so a stale entry can never be used), otherwise
            // walk the chain.
            auto t_base = std::chrono::steady_clock::now();
            BaseKey key{te.meta.name, static_cast<uint32_t>(bi)};
            auto cit = base_cache_.find(key);
            if (cit != base_cache_.end() && cit->second.content_id == prev_be->content_id) {
              ++result.delta.base_cache_hits;
              base_shared = cit->second.bytes;  // zero-copy: immutable shared buffer
            } else {
              ++result.delta.base_cache_misses;
              uint32_t walk = 0;
              std::vector<uint8_t> resolved;
              resolve_block(static_cast<uint32_t>(prev_pos), te.meta.name,
                            static_cast<uint32_t>(bi), resolved, walk);
              base_shared = std::make_shared<const std::vector<uint8_t>>(std::move(resolved));
            }
            result.delta.base_ms += ms_since(t_base);

            EncodeTask task;
            task.k = k;
            task.base = base_shared;  // immutable shared buffer, zero-copy
            task.size = be.raw_size;
            task.chain = prev_be->kind == BlockEntry::kDelta ? prev_be->chain_depth + 1 : 1;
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
        // No delta candidate possible: store as Full.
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
      auto t0 = std::chrono::steady_clock::now();
      t.dec = encode_delta(t.base_data(), payloads[t.k], t.size, t.dp);
      if (t.has_force && t.forced != t.dec.strategy) {
        // Experiment mode: force a strategy regardless of the decision.
        std::vector<uint8_t> delta_raw(t.size);
        for (uint64_t i = 0; i < t.size; ++i)
          delta_raw[i] = t.base_data()[i] ^ payloads[t.k][i];
        if (t.forced == DeltaStrategy::kZstd) {
          t.dec.encoded = zstd_compress(delta_raw.data(), t.size, t.dp.zstd_level);
        } else if (t.forced == DeltaStrategy::kSparse) {
          t.dec.encoded = sparse_encode(delta_raw.data(), t.size, {t.dp.sparse_gap});
        } else if (t.forced == DeltaStrategy::kWordVarint) {
          t.dec.encoded = wordvarint_encode(delta_raw.data(), t.size);
        } else if (t.forced == DeltaStrategy::kSparseZstd) {
          auto sp = sparse_encode(delta_raw.data(), t.size, {t.dp.sparse_gap});
          t.dec.encoded = zstd_compress(sp.data(), sp.size(), t.dp.zstd_level);
        } else if (t.forced == DeltaStrategy::kShuffleZstd) {
          auto sh = byte_shuffle(delta_raw.data(), t.size, t.elem_size);
          t.dec.encoded = zstd_compress(sh.data(), sh.size(), t.dp.zstd_level);
        } else {
          t.dec.encoded.clear();
        }
        t.dec.strategy = t.forced;
        t.dec.encoded_size =
            t.forced == DeltaStrategy::kFull ? t.size : t.dec.encoded.size();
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
    for (const auto& t : tasks) result.delta.encode_ms += t.dec_ms;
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
  try {
    // --- Batch-write Full blocks ---
    auto t_put = std::chrono::steady_clock::now();
    if (!pending_full.empty()) {
      std::vector<BlockId> pids;
      std::vector<const uint8_t*> ppay;
      std::vector<uint64_t> psz;
      pids.reserve(pending_full.size());
      for (size_t k : pending_full) {
        pids.push_back(ids[k]);
        ppay.push_back(payloads[k]);
        psz.push_back(sizes[k]);
      }
      BlockStore::PutStats ps =
          store_.put_blocks(pids, ppay, psz, !params_.disable_dedup, params_.verify_dedup_bytes);
      result.blocks_new = ps.blocks_new;
      result.bytes_written = ps.bytes_written;
      for (size_t i = 0; i < pending_full.size(); ++i) {
        const BlockLocation* loc = store_.find(ids[pending_full[i]]);
        if (!loc && !params_.disable_dedup)
          throw std::runtime_error("save: missing location for new block");
        // With dedup disabled the index is bypassed; the written location comes
        // straight from PutStats.
        entries[pending_full[i]].loc = params_.disable_dedup ? ps.locations[i] : *loc;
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
    manifest_.checkpoints.push_back(std::move(cp));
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
      write_requires_reopen_ = true;
    } else {
      if (checkpoint_added) manifest_.checkpoints.pop_back();
      manifest_.seq = previous_seq;
      manifest_.next_segment_id = previous_next_segment;
      manifest_.next_delta_segment_id = previous_next_delta_segment;
      store_.discard_current_segment();
      delta_store_.discard_current_segment();
    }
    throw;
  }
  store_.seal_segment();
  delta_store_.seal_segment();

  // --- Refresh in-memory base cache with the JUST-COMMITTED checkpoint ---
  // The next save computes deltas against `manifest_.checkpoints.back()`,
  // so caching the current checkpoint's blocks turns consecutive saves from
  // 0% hit rate (repeated disk chain walks) into 100% cache hits within budget.
  try {
    if (params_.enable_delta && !params_.disable_dedup && params_.base_cache_budget > 0) {
      base_cache_.clear();
      base_cache_bytes_ = 0;
      size_t ck = 0;
      for (size_t ti = 0; ti < tensors.size(); ++ti) {
        const std::string& tname = tensors[ti].meta.name;
        for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++ck) {
          uint64_t sz = sizes[ck];
          if (sz == 0 || base_cache_bytes_ + sz > params_.base_cache_budget) continue;
          auto buf = std::make_shared<const std::vector<uint8_t>>(payloads[ck], payloads[ck] + sz);
          base_cache_[BaseKey{tname, static_cast<uint32_t>(bi)}] =
              BaseEntry{ids[ck], std::move(buf)};
          base_cache_bytes_ += sz;
        }
      }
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
                                     uint32_t& chain_walk) const {
  if (cp_pos >= manifest_.checkpoints.size())
    throw std::runtime_error("resolve_block: checkpoint position out of range");
  const CheckpointEntry& cp = manifest_.checkpoints[cp_pos];
  const TensorEntry* te = nullptr;
  for (const auto& t : cp.tensors)
    if (t.meta.name == tensor_name) {
      te = &t;
      break;
    }
  if (!te || bidx >= te->blocks.size())
    throw std::runtime_error("resolve_block: base block not found for tensor '" + tensor_name +
                             "' block " + std::to_string(bidx) + " at checkpoint " + cp.name);
  const BlockEntry& be = te->blocks[bidx];

  ++chain_walk;
  if (be.kind == BlockEntry::kFull) {
    store_.get_block(be.content_id, be.loc, out);
  } else if (be.kind == BlockEntry::kRef) {
    const BlockLocation* loc = store_.find(be.content_id);
    if (!loc)
      throw std::runtime_error("resolve_block: Ref target missing from index: " + be.content_id.hex());
    store_.get_block(be.content_id, *loc, out);
  } else {  // kDelta
    if (cp_pos == 0)
      throw std::runtime_error("resolve_block: delta at first checkpoint (corrupt manifest)");
    std::vector<uint8_t> base;
    resolve_block(cp_pos - 1, tensor_name, bidx, base, chain_walk);
    // Verify base content matches what this delta was computed against.
    if (base.size() != be.raw_size)
      throw std::runtime_error("resolve_block: base size mismatch for tensor '" + tensor_name + "'");
    if (hash_block(base.data(), base.size()) != be.base_id)
      throw std::runtime_error("resolve_block: base content hash mismatch (store drift)");
    // Read + verify the delta payload.
    std::vector<uint8_t> enc;
    delta_store_.get_block(be.payload_id, be.loc, enc);
    out = decode_delta(static_cast<DeltaStrategy>(be.strategy), base.data(), base.size(),
                       enc.data(), enc.size(), float_elem_size(te->meta.dtype));
    if (out.size() != be.raw_size)
      throw std::runtime_error("resolve_block: decoded size mismatch");
  }
  // Final integrity gate: reconstructed bytes must hash to content_id.
  BlockId actual = hash_block(out.data(), out.size());
  if (!(actual == be.content_id))
    throw std::runtime_error("resolve_block: content hash mismatch for tensor '" + tensor_name +
                             "' block " + std::to_string(bidx));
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

}  // namespace td
