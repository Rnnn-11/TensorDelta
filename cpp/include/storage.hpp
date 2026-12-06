// TensorDelta - storage.hpp
// Segment files holding block payloads, and the block location index.
//
// On-disk segment format (little-endian, format v1):
//   header: magic "TDSG" | u32 format_version | u32 reserved
//   entries, back to back:
//     u64 id_lo | u64 id_hi | u64 payload_size | payload bytes
//
// Blocks are append-only within a segment. Integrity is verified on read by
// re-hashing the payload and comparing against the stored BlockId.
#pragma once

#include "hash.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace td {

// Where a block lives on disk.
struct BlockLocation {
  uint32_t segment_id = 0;
  uint64_t offset = 0;  // byte offset of the payload within the segment file
  uint64_t size = 0;
};

class BlockStore {
 public:
  // Layout: <root>/<subdir>/seg_%08u.tds
  BlockStore(std::string root, const std::string& subdir = "blocks",
             bool scan_entries = true);
  ~BlockStore();
  BlockStore(const BlockStore&) = delete;
  BlockStore& operator=(const BlockStore&) = delete;

  // Write block payloads (append). Deduplicates via the in-memory index:
  // hash hit is confirmed with a full byte comparison before reusing.
  // status[i] is 0 when block i was newly stored, 1 when deduplicated.
  // locations[i] is the on-disk location of block i (dedup'd or written).
  // With dedup=false (true-full-rewrite baseline), the index is bypassed:
  // every payload is written even if identical content already exists, and
  // entries are not added to the index (locations come from the manifest).
  struct PutStats {
    uint64_t bytes_written = 0;
    uint64_t blocks_new = 0;
    uint64_t blocks_dedup = 0;
    std::vector<uint8_t> status;
    std::vector<BlockLocation> locations;
  };
  PutStats put_blocks(const std::vector<BlockId>& ids,
                      const std::vector<const uint8_t*>& payloads,
                      const std::vector<uint64_t>& sizes,
                      bool dedup = true,
                      bool verify_bytes = true);

  // Read a block by location into `out` (resized). Verifies the payload
  // hashes back to `id`; throws std::runtime_error on mismatch or I/O error.
  void get_block(const BlockId& id, const BlockLocation& loc,
                 std::vector<uint8_t>& out) const;

  // Returns true if the block's content is already stored. When verify_bytes
  // is true (default), hash hits are confirmed by full byte comparison against
  // disk; when false, trusts the 128-bit XXH3 content hash to avoid read I/O.
  bool probe(const BlockId& id, const uint8_t* payload, uint64_t size,
             bool verify_bytes = true);

  // Register a location learned from a manifest (used at recovery).
  void register_location(const BlockId& id, BlockLocation loc);

  const BlockLocation* find(const BlockId& id) const;

  // Roll the current segment so a new save starts a fresh file (called at
  // checkpoint commit time; keeps segments aligned with checkpoints).
  void seal_segment();

  // Drop entries from the current, uncommitted segment and advance to a fresh one.
  void discard_current_segment();

  uint32_t segment_count() const;

  // Atomically replace the in-memory index (used after crash-safe compaction
  // commits a new manifest pointing solely at fresh compacted segments).
  void replace_index(std::unordered_map<BlockId, BlockLocation, BlockIdHasher> next_index);

  // Total physical bytes of all seg_*.tds files currently in this store directory.
  uint64_t total_segment_bytes() const;

  // Orphan GC: delete segment FILES that contain no manifest-referenced
  // entry, and purge unreferenced entries from the in-memory index.
  // `referenced` holds (segment_id, payload_offset) pairs collected from the
  // committed manifest. Called by Engine at open. Files that contain at
  // least one referenced entry are kept (partially-garbled tails inside kept
  // files are harmless; full compaction is future work). Harmless if the
  // store is fully referenced.
  void gc_unreferenced(const std::set<std::pair<uint32_t, uint64_t>>& referenced);

 private:
  struct ReadFd;
  std::shared_ptr<ReadFd> get_read_fd(uint32_t seg) const;

  std::string root_;
  std::string blocks_dir_;
  mutable std::mutex mu_;                 // guards writer state below
  uint32_t next_segment_id_ = 0;
  uint32_t cur_segment_ = 0;
  std::unordered_map<BlockId, BlockLocation, BlockIdHasher> index_;
  // Thread-safe bounded read-only fd cache (pread is offset-atomic).
  mutable std::mutex rd_mu_;
  mutable std::unordered_map<uint32_t, std::shared_ptr<ReadFd>> rd_fds_;
  static constexpr size_t kMaxReadFds = 64;
};

}  // namespace td
