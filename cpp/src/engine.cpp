// TensorDelta - engine.cpp
#include "engine.hpp"

#include "block.hpp"

#include <sys/time.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace td {

namespace {

uint64_t unix_now() {
  struct timeval tv;
  ::gettimeofday(&tv, nullptr);
  return static_cast<uint64_t>(tv.tv_sec);
}

}  // namespace

Engine::Engine(std::string root, uint64_t block_size)
    : root_(std::move(root)), block_size_(block_size), store_(root_) {
  if (block_size_ == 0) throw std::invalid_argument("Engine: block_size must be > 0");
  Manifest loaded;
  if (Manifest::load(manifest_path(root_), loaded)) {
    if (loaded.block_size != 0 && loaded.block_size != block_size_)
      throw std::runtime_error(
          "Engine: store '" + root_ + "' was created with block_size=" +
          std::to_string(loaded.block_size) + ", requested " + std::to_string(block_size_));
    manifest_ = std::move(loaded);
  } else {
    manifest_.block_size = block_size_;
  }
}

Engine::~Engine() = default;

SaveResult Engine::save(const std::string& checkpoint_name,
                        const std::vector<TensorData>& tensors) {
  SaveResult result;

  std::vector<BlockId> ids;
  std::vector<const uint8_t*> payloads;
  std::vector<uint64_t> sizes;
  std::vector<std::vector<BlockRef>> per_tensor_refs(tensors.size());
  std::vector<std::vector<BlockLocation>> per_tensor_locs(tensors.size());

  size_t total_blocks = 0;
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    const auto& t = tensors[ti];
    if (t.meta.nbytes > 0 && t.data == nullptr)
      throw std::invalid_argument("save: tensor '" + t.meta.name + "' has null data");
    per_tensor_refs[ti] = split_into_blocks(t.data, t.meta.nbytes, block_size_);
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

  BlockStore::PutStats ps = store_.put_blocks(ids, payloads, sizes);
  result.blocks_new = ps.blocks_new;
  result.blocks_dedup = ps.blocks_dedup;
  result.bytes_written = ps.bytes_written;

  // Resolve locations for the manifest. Every id must now be present; the
  // dedup path reuses the pre-existing location.
  size_t k = 0;
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    per_tensor_locs[ti].reserve(per_tensor_refs[ti].size());
    for (size_t bi = 0; bi < per_tensor_refs[ti].size(); ++bi, ++k) {
      const BlockLocation* loc = store_.find(ids[k]);
      if (!loc)
        throw std::runtime_error("save: internal error, block location missing post-put");
      per_tensor_locs[ti].push_back(*loc);
    }
  }

  CheckpointEntry cp;
  cp.id = manifest_.seq + 1;
  cp.created_unix_sec = unix_now();
  cp.name = checkpoint_name;
  cp.tensors.resize(tensors.size());
  k = 0;
  for (size_t ti = 0; ti < tensors.size(); ++ti) {
    cp.tensors[ti].meta = tensors[ti].meta;
    size_t nb = per_tensor_refs[ti].size();
    cp.tensors[ti].block_ids.assign(ids.begin() + static_cast<long>(k),
                                    ids.begin() + static_cast<long>(k + nb));
    cp.tensors[ti].locations = std::move(per_tensor_locs[ti]);
    k += nb;
  }

  // Commit path: seal the segment so each checkpoint owns its tail segment,
  // then atomically swap in the new manifest. If anything throws before
  // commit, the on-disk manifest still points at the previous checkpoint set
  // and any appended blocks remain valid content-addressed orphans.
  store_.seal_segment();
  manifest_.checkpoints.push_back(std::move(cp));
  manifest_.next_segment_id = store_.segment_count();
  manifest_.seq = cp.id;
  manifest_.commit(manifest_path(root_));

  result.checkpoint_id = cp.id;
  return result;
}

std::vector<CheckpointEntry> Engine::list_checkpoints() const { return manifest_.checkpoints; }

std::vector<TensorBuffer> Engine::restore(uint64_t checkpoint_id) const {
  auto it = std::find_if(manifest_.checkpoints.begin(), manifest_.checkpoints.end(),
                         [checkpoint_id](const CheckpointEntry& c) { return c.id == checkpoint_id; });
  if (it == manifest_.checkpoints.end())
    throw std::runtime_error("restore: checkpoint id " + std::to_string(checkpoint_id) +
                             " not found");

  std::vector<TensorBuffer> out;
  out.reserve(it->tensors.size());
  std::vector<uint8_t> blk;
  for (const auto& t : it->tensors) {
    TensorBuffer buf;
    buf.meta = t.meta;
    buf.bytes.resize(static_cast<size_t>(t.meta.nbytes));
    uint64_t pos = 0;
    for (size_t i = 0; i < t.block_ids.size(); ++i) {
      store_.get_block(t.block_ids[i], t.locations[i], blk);  // verifies hash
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
