// TensorDelta - manifest.hpp
// Manifest: the single source of truth for checkpoints, their tensors, and
// block locations. Custom binary format, checksummed, committed atomically
// via temp-file + fsync + rename.
//
// File layout (little-endian, format v1):
//   header:  magic "TDMD" | u32 format_version
//            u64 manifest_seq (monotonic) | u64 body_size
//            u64 body_xxh64 (XXH64 checksum of body)
//   body:
//     u64 block_size
//     u32 next_segment_id
//     u32 n_checkpoints
//     per checkpoint:
//       u64 checkpoint_id | u64 created_unix_sec | u32 name_len | name bytes
//       u32 n_tensors
//       per tensor:
//         u32 name_len | name | u32 dtype_len | dtype
//         u64 nbytes | u64 n_dims | dims (i64 each)
//         u64 n_blocks | block ids (u64 lo, u64 hi each)
//         block locations: per block u32 seg | u64 offset | u64 size
//
// Integrity: body_crc detects corruption; readers refuse a bad manifest.
#pragma once

#include "storage.hpp"
#include "tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace td {

struct TensorEntry {
  TensorMeta meta;
  std::vector<BlockId> block_ids;
  std::vector<BlockLocation> locations;
};

struct CheckpointEntry {
  uint64_t id = 0;
  uint64_t created_unix_sec = 0;
  std::string name;
  std::vector<TensorEntry> tensors;
};

class Manifest {
 public:
  static constexpr uint32_t kFormatVersion = 1;
  static constexpr const char* kMagic = "TDMD";

  std::vector<CheckpointEntry> checkpoints;
  uint64_t block_size = 0;
  uint32_t next_segment_id = 0;
  uint64_t seq = 0;

  // Serialize to bytes (header + body).
  std::string serialize() const;

  // Parse and verify CRC; throws std::runtime_error on corruption/bad magic.
  static Manifest deserialize(const std::string& bytes);

  // Atomic load/commit against a file path.
  // load: returns nullopt if the file does not exist (fresh store).
  static bool load(const std::string& path, Manifest& out);
  // commit: write manifest.tmp, fsync file, rename onto `path`, fsync dir.
  void commit(const std::string& path) const;
};

std::string manifest_path(const std::string& root);  // <root>/manifest.bin

}  // namespace td
