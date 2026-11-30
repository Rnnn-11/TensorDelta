// TensorDelta - engine.cpp
#include "engine.hpp"

#include "block.hpp"
#include "codec.hpp"

#include <sys/time.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace td {

namespace {

uint64_t unix_now() {
  struct timeval tv;
  ::gettimeofday(&tv, nullptr);
  return static_cast<uint64_t>(tv.tv_sec);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

Engine::Engine(std::string root, const EngineParams& params)
    : root_(std::move(root)), params_(params), store_(root_, "blocks"), delta_store_(root_, "deltas") {
  if (params_.block_size == 0) throw std::invalid_argument("Engine: block_size must be > 0");
  Manifest loaded;
  if (Manifest::load(manifest_path(root_), loaded)) {
    if (loaded.block_size != 0 && loaded.block_size != params_.block_size)
      throw std::runtime_error(
          "Engine: store '" + root_ + "' was created with block_size=" +
          std::to_string(loaded.block_size) + ", requested " + std::to_string(params_.block_size));
    manifest_ = std::move(loaded);
  } else {
    manifest_.block_size = params_.block_size;
  }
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
  {
    std::vector<uint8_t> base_bytes;
    size_t k = 0;
    for (size_t ti = 0; ti < tensors.size(); ++ti) {
      TensorEntry& te = cp.tensors[ti];
      te.meta = tensors[ti].meta;
      te.blocks.resize(per_tensor_refs[ti].size());
      for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++k) {
        BlockEntry& be = entries[k];
        be.content_id = ids[k];
        be.raw_size = sizes[k];

        if (store_.probe(ids[k], payloads[k], sizes[k])) {
          be.kind = BlockEntry::kRef;
          ++result.blocks_dedup;
          continue;
        }

        bool handled = false;
        if (params_.enable_delta && prev_cp) {
          auto it = prev_tensor_by_name.find(te.meta.name);
          const BlockEntry* prev_be = nullptr;
          if (it != prev_tensor_by_name.end() && bi < prev_cp->tensors[it->second].blocks.size())
            prev_be = &prev_cp->tensors[it->second].blocks[bi];

          if (prev_be && prev_be->raw_size == be.raw_size) {
            uint32_t walk = 0;
            resolve_block(static_cast<uint32_t>(prev_pos), te.meta.name,
                          static_cast<uint32_t>(bi), base_bytes, walk);

            // If B equals its base, encode_delta is undefined; but B may not
            // be in the content store (the base itself was delta-encoded), so
            // probe missed. Represent B as Full so it becomes Ref-able.
            if (std::memcmp(base_bytes.data(), payloads[k], be.raw_size) == 0) {
              // fall through to Full below
            } else {
            DeltaParams dp;
            dp.zstd_level = params_.zstd_level;
            dp.min_gain = params_.min_gain;
            dp.sparse_gap = params_.sparse_gap;
            auto t0 = std::chrono::steady_clock::now();
            DeltaDecision dec = encode_delta(base_bytes.data(), payloads[k], be.raw_size, dp);
            result.delta.encode_ms += ms_since(t0);

            DeltaStrategy s = dec.strategy;
            if (params_.force_strategy >= 0) {
              // Experiment mode: force a strategy regardless of the decision.
              s = static_cast<DeltaStrategy>(params_.force_strategy);
              if (s != DeltaStrategy::kFull) {
                std::vector<uint8_t> delta_raw(be.raw_size);
                for (uint64_t i = 0; i < be.raw_size; ++i)
                  delta_raw[i] = base_bytes[i] ^ payloads[k][i];
                if (s == DeltaStrategy::kZstd) {
                  dec.encoded = zstd_compress(delta_raw.data(), delta_raw.size(),
                                              params_.zstd_level);
                } else if (s == DeltaStrategy::kSparse) {
                  dec.encoded = sparse_encode(delta_raw.data(), delta_raw.size(),
                                              {params_.sparse_gap});
                } else {
                  auto sp = sparse_encode(delta_raw.data(), delta_raw.size(),
                                          {params_.sparse_gap});
                  dec.encoded = zstd_compress(sp.data(), sp.size(), params_.zstd_level);
                }
              }
            }

            uint32_t chain = prev_be->kind == BlockEntry::kDelta ? prev_be->chain_depth + 1 : 1;
            if (s != DeltaStrategy::kFull && chain <= params_.max_chain_depth) {
              BlockId payload_id = hash_block(dec.encoded.data(), dec.encoded.size());
              (void)delta_store_.put_blocks({payload_id}, {dec.encoded.data()},
                                            {dec.encoded.size()});
              const BlockLocation* dloc = delta_store_.find(payload_id);
              if (!dloc) throw std::runtime_error("save: missing delta payload location");
              be.kind = BlockEntry::kDelta;
              be.strategy = static_cast<uint8_t>(s);
              be.loc = *dloc;
              be.payload_id = payload_id;
              be.base_id = prev_be->content_id;
              be.chain_depth = chain;
              ++result.delta.blocks_delta;
              result.delta.delta_bytes_written += dec.encoded.size();
              ++result.delta.strategy_counts[static_cast<size_t>(s)];
              result.delta.max_chain_depth = std::max(result.delta.max_chain_depth, chain);
              handled = true;
            }
            }  // else (base != new block)
          }
        }
        if (!handled) {
          be.kind = BlockEntry::kFull;
          ++result.delta.blocks_full_new;
          ++result.delta.strategy_counts[static_cast<size_t>(DeltaStrategy::kFull)];
          pending_full.push_back(k);
        }
      }
    }
  }

  // --- Batch-write Full blocks ---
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
    BlockStore::PutStats ps = store_.put_blocks(pids, ppay, psz);
    result.blocks_new = ps.blocks_new;
    result.bytes_written = ps.bytes_written;
    for (size_t i = 0; i < pending_full.size(); ++i) {
      const BlockLocation* loc = store_.find(ids[pending_full[i]]);
      if (!loc) throw std::runtime_error("save: missing location for new block");
      entries[pending_full[i]].loc = *loc;
    }
  }

  // --- Link entries into the checkpoint ---
  size_t k = 0;
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    TensorEntry& te = cp.tensors[ti];
    for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++k)
      te.blocks[bi] = entries[k];
  }

  // --- Commit atomically ---
  store_.seal_segment();
  delta_store_.seal_segment();
  manifest_.checkpoints.push_back(std::move(cp));
  manifest_.next_segment_id = store_.segment_count();
  manifest_.next_delta_segment_id = delta_store_.segment_count();
  manifest_.seq = cp.id;
  manifest_.commit(manifest_path(root_));

  result.checkpoint_id = cp.id;
  return result;
}

std::vector<CheckpointEntry> Engine::list_checkpoints() const {
  std::lock_guard<std::mutex> lk(state_mu_);
  return manifest_.checkpoints;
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
                       enc.data(), enc.size());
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

  std::vector<TensorBuffer> out;
  out.reserve(it->tensors.size());
  std::vector<uint8_t> blk;
  for (const auto& t : it->tensors) {
    TensorBuffer buf;
    buf.meta = t.meta;
    buf.bytes.resize(static_cast<size_t>(t.meta.nbytes));
    uint64_t pos = 0;
    for (uint32_t bi = 0; bi < t.blocks.size(); ++bi) {
      uint32_t walk = 0;
      resolve_block(cp_pos, t.meta.name, bi, blk, walk);
      if (pos + blk.size() > buf.bytes.size())
        throw std::runtime_error("restore: blocks overflow tensor '" + t.meta.name + "'");
      std::memcpy(buf.bytes.data() + pos, blk.data(), blk.size());
      pos += blk.size();
    }
    if (pos != buf.bytes.size())
      throw std::runtime_error("restore: blocks underfill tensor '" + t.meta.name + "'");
    out.push_back(std::move(buf));
  }
  return out;
}

}  // namespace td
