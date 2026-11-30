// TensorDelta - engine.hpp
// Phase 1 orchestration: checkpoint save (chunk -> hash -> dedup -> append ->
// manifest commit) and checkpoint restore (read blocks -> verify -> assemble).
#pragma once

#include "manifest.hpp"
#include "storage.hpp"
#include "tensor.hpp"

#include <optional>
#include <string>
#include <vector>

namespace td {

struct SaveResult {
  uint64_t checkpoint_id = 0;
  uint64_t logical_bytes = 0;   // sum of tensor sizes
  uint64_t bytes_written = 0;   // actually appended to segments
  uint64_t blocks_new = 0;
  uint64_t blocks_dedup = 0;
};

class Engine {
 public:
  // Opens (or creates) a store at `root`. block_size must be > 0.
  Engine(std::string root, uint64_t block_size = 1u << 20);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Save one checkpoint. Throws std::runtime_error on failure; on throw the
  // store remains at the last committed manifest state.
  SaveResult save(const std::string& checkpoint_name,
                  const std::vector<TensorData>& tensors);

  // List committed checkpoint ids (ascending).
  std::vector<CheckpointEntry> list_checkpoints() const;

  // Restore a checkpoint by id. Every block is re-hashed and verified;
  // throws on any mismatch, short read, or missing block.
  std::vector<TensorBuffer> restore(uint64_t checkpoint_id) const;

  uint64_t block_size() const { return block_size_; }
  const std::string& root() const { return root_; }

 private:
  std::string root_;
  uint64_t block_size_;
  BlockStore store_;
  Manifest manifest_;
};

}  // namespace td
