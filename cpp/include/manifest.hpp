// TensorDelta - manifest.hpp
// Manifest: the single source of truth for checkpoints, their tensors, and
// block representations. Custom binary format, checksummed, committed
// atomically via temp-file + fsync + rename.
//
// File layout (little-endian, format v2):
//   header:  magic "TDMD" | u32 format_version
//            u64 manifest_seq (monotonic) | u64 body_size
//            u64 body_xxh64 (XXH64 checksum of body)
//   body:
//     u64 block_size
//     u32 next_segment_id        (content segment counter)
//     u32 next_delta_segment_id  (delta payload segment counter)
//     u32 n_checkpoints
//     per checkpoint:
//       u64 checkpoint_id | u64 created_unix_sec | u32 name_len | name
//       u32 n_tensors
//       per tensor:
//         u32 name_len | name | u32 dtype_len | dtype
//         u64 nbytes | u64 n_dims | dims (i64 each)
//         u64 n_blocks
//         per block (uniform record, 84 bytes):
//           u8  kind (0=Full, 1=Ref, 2=Delta)
//           u16 strategy (DeltaStrategy; 0 for non-delta)
//           u64 content_id_lo | u64 content_id_hi
//           u32 loc_seg | u64 loc_off | u64 loc_size
//           u64 payload_id_lo | u64 payload_id_hi   (delta only)
//           u64 base_id_lo | u64 base_id_hi         (delta only)
//           u32 chain_depth                          (delta only)
//           u64 raw_size
//
// Semantics:
//   Full:  raw bytes live at loc in the content segment store.
//   Ref:   raw bytes equal content_id; resolve via the content index.
//   Delta: encoded delta payload lives at loc in the delta segment store;
//          payload hashes to payload_id; base is the previous checkpoint's
//          block with the same (tensor name, block index) and must have
//          content_id == base_id; chain_depth = depth of the base chain.
//
// Integrity: body_xxh64 detects corruption; readers refuse a bad manifest.
#pragma once

#include "storage.hpp"
#include "tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace td {

struct BlockEntry {
  enum Kind : uint8_t { kFull = 0, kRef = 1, kDelta = 2 };
  // Encoding of kFull payloads stored in blocks/ (zero-breaking Manifest v2):
  //   0 = raw bytes (v2 default, payload_id unused/zero)
  //   1 = zstd(raw) (stored in blocks/ under payload_id)
  //   2 = zstd(byte_shuffle(raw, elem_size)) (v3, stored under payload_id)
  //   3 = zstd(byte_shuffle_rotl1(raw, elem_size)) (v4 exponent-aligned, stored under payload_id)
  enum FullEncoding : uint8_t {
    kFullRaw = 0,
    kFullZstd = 1,
    kFullShuffleZstd = 2,
    kFullRotShuffleZstd = 3,
  };
  uint8_t kind = kFull;
  uint8_t strategy = 0;  // DeltaStrategy for kDelta; FullEncoding for kFull
  BlockId content_id;    // hash of the block's raw bytes
  BlockLocation loc;     // Full: content loc; Delta: encoded payload loc
  BlockId payload_id;    // Delta or compressed Full: hash of stored payload
  BlockId base_id;       // Delta: content id of the base block
  uint32_t chain_depth = 0;
  uint64_t raw_size = 0;  // block's raw byte size (last block may be short)
};

struct TensorEntry {
  TensorMeta meta;
  std::vector<BlockEntry> blocks;
};

struct CheckpointEntry {
  uint64_t id = 0;
  uint64_t created_unix_sec = 0;
  std::string name;
  std::vector<TensorEntry> tensors;
};

class Manifest {
 public:
  static constexpr uint32_t kFormatVersion = 2;
  static constexpr const char* kMagic = "TDMD";

  std::vector<CheckpointEntry> checkpoints;
  uint64_t block_size = 0;
  uint32_t next_segment_id = 0;
  uint32_t next_delta_segment_id = 0;
  uint64_t seq = 0;

  // Serialize to bytes (header + body).
  std::string serialize() const;

  // Parse and verify checksum; throws std::runtime_error on corruption/bad
  // magic/unsupported version.
  static Manifest deserialize(const std::string& bytes);

  // Atomic load/commit against a file path.
  static bool load(const std::string& path, Manifest& out);
  // If supplied, published is set once rename succeeds, even if the final
  // directory sync fails and durability is unknown.
  void commit(const std::string& path, bool* published = nullptr) const;
};

std::string manifest_path(const std::string& root);  // <root>/manifest.bin

}  // namespace td
