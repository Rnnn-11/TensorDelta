// TensorDelta - engine.hpp
// Checkpoint save/restore orchestration.
//
// Phase 2: adaptive delta encoding. Each block of a new checkpoint is either
//   - Ref    : identical to an existing content block (dedup hit),
//   - Delta  : stored as adaptively encoded XOR against the same (tensor,
//              block index) in the previous checkpoint, subject to a chain
//              depth cap (deeper bases are rebased to Full),
//   - Full   : raw content block.
// Restore resolves Delta blocks by walking the chain backwards and verifies
// every block's content hash after reconstruction.
#pragma once

#include "delta.hpp"
#include "manifest.hpp"
#include "storage.hpp"
#include "tensor.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace td {

struct EngineParams {
  uint64_t block_size = 1 << 20;
  bool enable_delta = false;
  int zstd_level = 3;
  double min_gain = 0.02;         // delta payload must be >= 2% smaller than full
  uint32_t max_chain_depth = 10;  // deeper deltas are rebased to Full
  size_t sparse_gap = 16;
  int force_strategy = -1;        // -1 = adaptive; 1..6 = force DeltaStrategy (experiments)
  uint64_t base_cache_budget = 2ull << 30;  // 2 GiB cached delta bases (covers GPT-2 1.57 GiB); 0 disables
  bool disable_dedup = false;     // true-full-rewrite baseline: every block stored,
                                  // duplicates allowed (no Ref, no index entries)
  // Joint-cost decision weights (0 = pure size, the default): the chosen
  // strategy minimizes encoded_size + restore_weight * restore_cost_estimate
  // + cpu_weight * encode_ms_estimate.
  double restore_weight = 0.0;
  double cpu_weight = 0.0;
  bool predict_mode = false;      // sample-based candidate gating before encoding
  int encode_threads = 1;         // threads for parallel candidate encoding of
                                  // independent blocks (1 = serial)
  bool enable_shuffle = true;     // dtype-aware float byte-plane shuffle candidate
  bool verify_dedup_bytes = true; // true = read-back byte compare on hash hit;
                                  // false = trust 128-bit XXH3 hash (zero dedup read I/O)
  int restore_threads = 0;        // 0 = follow encode_threads; >=1 explicit restore threads
  bool compress_full = false;     // v3: lossless compression for Full/Rebase blocks
                                  // (byte-shuffle + zstd for floats, zstd otherwise)
};

struct DeltaSaveStats {
  uint64_t blocks_delta = 0;        // stored as encoded deltas
  uint64_t delta_bytes_written = 0; // encoded delta payload bytes
  uint64_t blocks_full_new = 0;     // non-dedup blocks stored as Full
  uint64_t blocks_full_compressed = 0;  // Full blocks stored compressed (v3)
  double encode_ms = 0.0;           // total time in delta decisions
  uint32_t max_chain_depth = 0;
  uint64_t strategy_counts[kNumDeltaStrategies] = {};  // indexed by DeltaStrategy
  // Phase profiling (save pipeline breakdown, milliseconds):
  double probe_ms = 0.0;            // dedup probes (hash + byte compare)
  double base_ms = 0.0;             // base materialization (cache hit / chain walk)
  double xor_ms = 0.0;              // delta_raw XOR computation
  double batch_put_ms = 0.0;        // content + delta batch writes incl. fsync
  double manifest_ms = 0.0;         // manifest serialize + fsync + rename
  double encode_wall_ms = 0.0;      // WALL time of the parallel encode phase
                                    // (encode_ms is the cumulative per-task sum,
                                    // which exceeds wall time under parallelism)
  uint64_t base_cache_hits = 0;     // delta base materialized from in-memory cache
  uint64_t base_cache_misses = 0;   // delta base materialized from disk chain
};

struct SaveResult {
  uint64_t checkpoint_id = 0;
  uint64_t logical_bytes = 0;
  uint64_t bytes_written = 0;     // new content bytes appended
  uint64_t blocks_new = 0;        // content-store writes (Full blocks)
  uint64_t blocks_dedup = 0;      // Ref blocks
  DeltaSaveStats delta;
};

struct CompactResult {
  uint64_t checkpoints_before = 0;
  uint64_t checkpoints_after = 0;
  uint64_t checkpoints_deleted = 0;
  uint64_t blocks_rebased = 0;       // kDelta blocks materialized & rebased to Full/Ref
  uint64_t blocks_copied_full = 0;   // unique live Full blocks written to compacted blocks/
  uint64_t blocks_dedup_ref = 0;     // live blocks deduplicated as Ref in compacted store
  uint64_t blocks_copied_delta = 0;  // live Delta payloads copied verbatim to compacted deltas/
  uint64_t bytes_before = 0;         // physical segment bytes (blocks/ + deltas/) before GC
  uint64_t bytes_after = 0;          // physical segment bytes (blocks/ + deltas/) after GC
  uint64_t bytes_reclaimed = 0;      // bytes_before > bytes_after ? bytes_before - bytes_after : 0
  double elapsed_ms = 0.0;
};

class Engine {
 public:
  // Opens (or creates) a store at `root`. All params except block_size apply
  // to new saves; existing manifests are read regardless.
  Engine(std::string root, const EngineParams& params);
  // Back-compat constructor: dedup-only store (delta disabled).
  Engine(std::string root, uint64_t block_size = 1u << 20);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  SaveResult save(const std::string& checkpoint_name,
                  const std::vector<TensorData>& tensors);

  std::vector<CheckpointEntry> list_checkpoints() const;
  uint64_t latest_checkpoint_id(const std::string& name) const;

  // Restore a checkpoint by id. Every block is verified against its content
  // hash after reconstruction; throws on any mismatch.
  std::vector<TensorBuffer> restore(uint64_t checkpoint_id) const;

  // Delete the specified checkpoint IDs and run crash-safe block-level
  // compaction to rebase broken delta chains and reclaim dead segments.
  CompactResult delete_checkpoints(const std::vector<uint64_t>& checkpoint_ids);

  // Retain only the latest `keep_count` checkpoints, deleting all older ones
  // and running crash-safe block-level compaction to reclaim disk space.
  CompactResult retain_last(size_t keep_count);

  // Compact all retained checkpoints into freshly deduplicated segments and
  // reclaim any dead/unreferenced segments without deleting checkpoints.
  CompactResult compact();

  uint64_t block_size() const { return params_.block_size; }
  const std::string& root() const { return root_; }

  // Engine state (manifest, stores) is guarded: save may run on a background
  // worker while the training thread restores/lists concurrently.
  mutable std::mutex state_mu_;

 private:
  // Reconstruct the raw bytes of one block of `tensor_name` at manifest
  // position `cp_pos`, block index `bidx`. Memoized across the chain walk.
  // If verified_id_out is non-null, receives the block's verified content_id
  // so callers avoid redundant XXH3-128 re-hashing of intermediate chain bases.
  const uint8_t* resolve_block(uint32_t cp_pos, const std::string& tensor_name,
                               uint32_t bidx, std::vector<uint8_t>& out,
                               uint32_t& chain_walk,
                               BlockId* verified_id_out = nullptr) const;

  // Materialized-base cache: (tensor, bidx) -> bytes of the block whose
  // content_id matches. Entries are validated against content_id on lookup,
  // so staleness is impossible. Guarded by state_mu_ (single save writer).
  // Buffers are IMMUTABLE shared blocks: encode tasks reference them without
  // copying (published-never-mutated, safe across the encode thread pool).
  struct BaseKey {
    std::string tensor;
    uint32_t bidx;
    bool operator==(const BaseKey& o) const { return bidx == o.bidx && tensor == o.tensor; }
  };
  struct BaseKeyHash {
    size_t operator()(const BaseKey& k) const {
      return std::hash<std::string>()(k.tensor) * 1315423911u + k.bidx;
    }
  };
  struct BaseEntry {
    BlockId content_id;
    std::shared_ptr<const std::vector<uint8_t>> bytes;
  };
  mutable std::unordered_map<BaseKey, BaseEntry, BaseKeyHash> base_cache_;
  mutable uint64_t base_cache_bytes_ = 0;

  // Canonical committed Full block metadata indexed by raw content_id.
  // Tracks both raw (v2) and compressed (v3) Full blocks, including the
  // originating elem_size so cross-dtype Ref blocks unshuffle identically.
  struct ContentMeta {
    BlockLocation loc;
    uint8_t full_strategy = BlockEntry::kFullRaw;
    uint8_t elem_size = 1;
    BlockId payload_id;  // stored payload hash (== content_id if kFullRaw)
    uint64_t raw_size = 0;
  };
  std::unordered_map<BlockId, ContentMeta, BlockIdHasher> content_meta_;
  // Per-checkpoint tensor name -> index map for O(1) lookup in resolve_block().
  std::vector<std::unordered_map<std::string, size_t>> cp_tensor_index_;

  void rebuild_content_meta_locked();
  void decode_full_content(const ContentMeta& cm, const BlockId& expected_content_id,
                           std::vector<uint8_t>& out) const;
  bool probe_content(const BlockId& content_id, const uint8_t* payload,
                     uint64_t size, bool verify_bytes) const;
  CompactResult compact_with_drop_set_locked(const std::unordered_set<uint64_t>& drop_ids,
                                             bool force_rewrite);

  struct StoreLock;
  std::string root_;
  EngineParams params_;
  std::unique_ptr<StoreLock> store_lock_;  // held until both stores close
  bool write_requires_reopen_ = false;
  BlockStore store_;        // content segments: <root>/blocks
  BlockStore delta_store_;  // delta payload segments: <root>/deltas
  Manifest manifest_;
};

}  // namespace td
