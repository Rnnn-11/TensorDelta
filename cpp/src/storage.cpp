// TensorDelta - storage.cpp
#include "storage.hpp"

#include "file_io.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace td {

namespace {

constexpr uint32_t kSegmentFormatVersion = 1;
constexpr char kSegmentMagic[4] = {'T', 'D', 'S', 'G'};
constexpr size_t kEntryHeaderSize = 8 + 8 + 8;  // id_lo, id_hi, size

std::string segment_path(const std::string& blocks_dir, uint32_t seg) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "/seg_%08u.tds", static_cast<unsigned>(seg));
  return blocks_dir + buf;
}

void ensure_dir(const std::string& path) {
  ::mkdir(path.c_str(), 0755);  // EEXIST is fine
}

using file_io::FdGuard;
using file_io::throw_errno;

// Reads exactly n bytes; returns false on EOF/short read.
// Reads exactly n bytes. Returns false ONLY for a clean EOF / short read
// (an incomplete trailing write - the "torn tail" the scanner may truncate).
// Signal interruptions (EINTR) are retried; REAL I/O errors THROW so a disk
// failure can never masquerade as a torn tail and trigger ftruncate of
// valid committed data.
bool read_exact(int fd, void* buf, size_t n, uint64_t& off) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < n) {
    ssize_t r = ::pread(fd, p + got, n - got, static_cast<off_t>(off));
    if (r == 0) return false;  // clean EOF: short/torn tail
    if (r < 0) {
      if (errno == EINTR) continue;  // interrupted by a signal: retry
      throw_errno("segment pread", errno);
    }
    got += static_cast<size_t>(r);
    off += static_cast<uint64_t>(r);
  }
  return true;
}

void write_exact(int fd, const void* buf, size_t n, uint64_t& off) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t put = 0;
  while (put < n) {
    ssize_t w = ::pwrite(fd, p + put, n - put, static_cast<off_t>(off));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) throw_errno("segment pwrite", w == 0 ? EIO : errno);
    put += static_cast<size_t>(w);
    off += static_cast<uint64_t>(w);
  }
}

}  // namespace

BlockStore::BlockStore(std::string root, const std::string& subdir, bool scan_entries)
    : root_(std::move(root)), blocks_dir_(root_ + "/" + subdir) {
  ensure_dir(root_);
  ensure_dir(blocks_dir_);

  // Discover existing segments and rebuild the index (self-healing: a torn
  // final entry from a crash is truncated away).
  std::vector<uint32_t> seg_ids;
  DIR* d = ::opendir(blocks_dir_.c_str());
  if (!d) throw_errno("opendir blocks dir", errno);
  while (dirent* e = ::readdir(d)) {
    std::string n = e->d_name;
    if (n.size() == strlen("seg_00000000.tds") &&
        n.compare(0, 4, "seg_") == 0 && n.compare(n.size() - 4, 4, ".tds") == 0) {
      seg_ids.push_back(static_cast<uint32_t>(std::strtoul(n.c_str() + 4, nullptr, 10)));
    }
  }
  ::closedir(d);
  if (!scan_entries) {
    // Engine indexes committed locations from its manifest and starts a fresh
    // segment. A torn orphan never needs to be opened or interpreted.
    if (!seg_ids.empty()) next_segment_id_ = *std::max_element(seg_ids.begin(), seg_ids.end()) + 1;
    cur_segment_ = next_segment_id_++;
    return;
  }
  std::sort(seg_ids.begin(), seg_ids.end());

  for (uint32_t seg : seg_ids) {
    std::string path = segment_path(blocks_dir_, seg);
    int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) throw_errno("open segment " + path, errno);
    uint64_t off = 0;
    uint8_t hdr[4 + 4];
    uint64_t logical_end = 0;
    if (!read_exact(fd, hdr, sizeof(hdr), off)) {
      // Empty file: a segment was created but nothing written yet. Nothing to
      // scan; the write path will lay down the header on first append.
    } else if (std::memcmp(hdr, kSegmentMagic, 4) != 0) {
      ::close(fd);
      throw std::runtime_error("segment " + path + ": bad magic (corrupt)");
    } else {
      uint32_t segver = 0;
      std::memcpy(&segver, hdr + 4, 4);
      if (segver != kSegmentFormatVersion) {
        ::close(fd);
        throw std::runtime_error("segment " + path + ": unsupported version " +
                                 std::to_string(segver));
      }
      while (true) {
        uint8_t eh[kEntryHeaderSize];
        uint64_t entry_off = off;
        if (!read_exact(fd, eh, sizeof(eh), off)) { off = entry_off; break; }
        uint64_t lo, hi, size;
        std::memcpy(&lo, eh, 8);
        std::memcpy(&hi, eh + 8, 8);
        std::memcpy(&size, eh + 16, 8);
        // Header-only scan: payloads are verified against their BlockId at
        // read time (get_block), so corruption surfaces on use, not on open.
        // (pread below ignores the file position; `off` tracks the offset.)
        off += size;
        BlockId id{lo, hi};
        BlockLocation loc;
        loc.segment_id = seg;
        loc.offset = entry_off + kEntryHeaderSize;
        loc.size = size;
        index_.emplace(id, loc);
        logical_end = off;
      }
    }
    // Torn tail (crash mid-append): truncate to last complete entry.
    struct stat st;
    if (::fstat(fd, &st) == 0 && logical_end < static_cast<uint64_t>(st.st_size)) {
      if (::ftruncate(fd, static_cast<off_t>(logical_end)) != 0)
        throw_errno("ftruncate torn segment", errno);
    }
    ::close(fd);

    next_segment_id_ = std::max(next_segment_id_, seg + 1);
    cur_segment_ = seg;
  }
  if (seg_ids.empty()) {
    cur_segment_ = next_segment_id_++;  // 0, next becomes 1
  }
}

struct BlockStore::ReadFd {
  int fd = -1;
  explicit ReadFd(int f) : fd(f) {}
  ~ReadFd() {
    if (fd >= 0) ::close(fd);
  }
  ReadFd(const ReadFd&) = delete;
  ReadFd& operator=(const ReadFd&) = delete;
};

std::shared_ptr<BlockStore::ReadFd> BlockStore::get_read_fd(uint32_t seg) const {
  {
    std::lock_guard<std::mutex> lk(rd_mu_);
    auto it = rd_fds_.find(seg);
    if (it != rd_fds_.end()) return it->second;
  }
  std::string path = segment_path(blocks_dir_, seg);
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw_errno("open segment " + path, errno);
  auto holder = std::make_shared<ReadFd>(fd);
  {
    std::lock_guard<std::mutex> lk(rd_mu_);
    auto it = rd_fds_.find(seg);
    if (it != rd_fds_.end()) return it->second;
    if (rd_fds_.size() >= kMaxReadFds) rd_fds_.erase(rd_fds_.begin());
    rd_fds_.emplace(seg, holder);
  }
  return holder;
}

BlockStore::~BlockStore() = default;

void BlockStore::seal_segment() {
  std::lock_guard<std::mutex> lk(mu_);
  cur_segment_ = next_segment_id_++;
}

void BlockStore::discard_current_segment() {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t discarded = cur_segment_;
  cur_segment_ = next_segment_id_++;
  for (auto it = index_.begin(); it != index_.end();) {
    if (it->second.segment_id == discarded) it = index_.erase(it);
    else ++it;
  }
  {
    std::lock_guard<std::mutex> read_lock(rd_mu_);
    rd_fds_.erase(discarded);
  }
  // A failed unlink leaves an unindexed orphan for the next open.
  ::unlink(segment_path(blocks_dir_, discarded).c_str());
}

uint32_t BlockStore::segment_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return next_segment_id_;
}

void BlockStore::replace_index(
    std::unordered_map<BlockId, BlockLocation, BlockIdHasher> next_index) {
  std::lock_guard<std::mutex> lk(mu_);
  index_ = std::move(next_index);
}

uint64_t BlockStore::total_segment_bytes() const {
  uint64_t total = 0;
  DIR* d = ::opendir(blocks_dir_.c_str());
  if (!d) return 0;
  while (dirent* e = ::readdir(d)) {
    std::string n = e->d_name;
    if (n.size() == 16 && n.compare(0, 4, "seg_") == 0 && n.compare(12, 4, ".tds") == 0) {
      struct stat st;
      if (::stat((blocks_dir_ + "/" + n).c_str(), &st) == 0 && st.st_size > 0)
        total += static_cast<uint64_t>(st.st_size);
    }
  }
  ::closedir(d);
  return total;
}

void BlockStore::gc_unreferenced(const std::set<std::pair<uint32_t, uint64_t>>& referenced) {
  std::lock_guard<std::mutex> lk(mu_);

  // Purge unreferenced index entries; remember segments that still hold at
  // least one referenced entry.
  std::set<uint32_t> referenced_segs;
  for (auto it = index_.begin(); it != index_.end();) {
    std::pair<uint32_t, uint64_t> key{it->second.segment_id, it->second.offset};
    if (referenced.count(key)) {
      referenced_segs.insert(it->second.segment_id);
      ++it;
    } else {
      it = index_.erase(it);
    }
  }
  // Manifest-referenced locations that are not in the index (dedup-disabled
  // full-rewrite stores) still protect their files from deletion.
  for (const auto& r : referenced) referenced_segs.insert(r.first);

  // Delete whole files with no referenced entries.
  std::vector<std::string> doomed;
  DIR* d = ::opendir(blocks_dir_.c_str());
  if (d) {
    while (dirent* e = ::readdir(d)) {
      std::string n = e->d_name;
      if (n.size() == 16 && n.compare(0, 4, "seg_") == 0 && n.compare(12, 4, ".tds") == 0) {
        uint32_t seg = static_cast<uint32_t>(std::strtoul(n.c_str() + 4, nullptr, 10));
        if (!referenced_segs.count(seg)) doomed.push_back(n);
      }
    }
    ::closedir(d);
  }
  for (const auto& n : doomed) {
    uint32_t seg = static_cast<uint32_t>(std::strtoul(n.c_str() + 4, nullptr, 10));
    {
      std::lock_guard<std::mutex> rlk(rd_mu_);
      rd_fds_.erase(seg);
    }
    if (::unlink((blocks_dir_ + "/" + n).c_str()) == 0) {
      // index entries for that file were already purged above
    }
  }
}

BlockStore::PutStats BlockStore::put_blocks(const std::vector<BlockId>& ids,
                                            const std::vector<const uint8_t*>& payloads,
                                            const std::vector<uint64_t>& sizes,
                                            bool dedup,
                                            bool verify_bytes) {
  if (ids.size() != payloads.size() || ids.size() != sizes.size())
    throw std::invalid_argument("put_blocks: array length mismatch");

  PutStats stats;
  stats.status.resize(ids.size(), 0);
  stats.locations.resize(ids.size());
  std::lock_guard<std::mutex> lk(mu_);

  FdGuard file(::open(segment_path(blocks_dir_, cur_segment_).c_str(),
                      O_WRONLY | O_CREAT | O_CLOEXEC, 0644));
  const int fd = file.fd;
  if (fd < 0) throw_errno("open segment for append", errno);

  // Track the file's logical end so pwrite offsets stay exact under mu_.
  struct stat st;
  if (::fstat(fd, &st) != 0) throw_errno("fstat segment", errno);
  uint64_t file_off = static_cast<uint64_t>(st.st_size);

  // Coalesce small entry headers + payloads into 4 MiB sequential writes
  // (reduces ~4,096 pwrite syscalls per 1.5 GiB checkpoint down to ~300).
  constexpr size_t kFlushBytes = 4u << 20;
  constexpr uint64_t kMaxBufferPayload = 2u << 20;
  std::vector<uint8_t> write_buf;
  write_buf.reserve(std::min<size_t>(kFlushBytes, ids.size() * (kEntryHeaderSize + 1024) + 8));

  auto flush_buf = [&]() {
    if (!write_buf.empty()) {
      write_exact(fd, write_buf.data(), write_buf.size(), file_off);
      write_buf.clear();
    }
  };

  if (file_off == 0) {
    // Fresh segment: lay down the file header first.
    uint8_t shdr[8];
    std::memcpy(shdr, kSegmentMagic, 4);
    std::memcpy(shdr + 4, &kSegmentFormatVersion, 4);
    write_buf.insert(write_buf.end(), shdr, shdr + sizeof(shdr));
  }

  for (size_t i = 0; i < ids.size(); ++i) {
    const BlockId& id = ids[i];
    const uint8_t* payload = payloads[i];
    const uint64_t size = sizes[i];

    auto it = dedup ? index_.find(id) : index_.end();
    if (it != index_.end()) {
      if (!verify_bytes) {
        ++stats.blocks_dedup;
        stats.status[i] = 1;
        stats.locations[i] = it->second;
        continue;
      }
      // Flush buffered bytes before reading back from the current segment.
      if (it->second.segment_id == cur_segment_ && !write_buf.empty()) flush_buf();
      // Hash hit: confirm with a full byte comparison against stored data.
      auto rfd = get_read_fd(it->second.segment_id);
      std::vector<uint8_t> stored(static_cast<size_t>(size));
      uint64_t ro = it->second.offset;
      bool ok = read_exact(rfd->fd, stored.data(), static_cast<size_t>(size), ro);
      if (ok && std::memcmp(stored.data(), payload, static_cast<size_t>(size)) == 0) {
        ++stats.blocks_dedup;
        stats.status[i] = 1;
        stats.locations[i] = it->second;
        continue;  // deduplicated, nothing to write
      }
      // Content addressing requires: equal hash <=> equal bytes. If bytes
      // differ (or the stored copy is unreadable) this is a hard error,
      // never a silent fall-through.
      if (!ok) throw_errno("dedup verify read", errno);
      throw std::runtime_error("put_blocks: 128-bit hash collision suspected for id " +
                               id.hex() + " (bytes differ but hashes match)");
    }

    uint8_t eh[kEntryHeaderSize];
    std::memcpy(eh, &id.lo, 8);
    std::memcpy(eh + 8, &id.hi, 8);
    std::memcpy(eh + 16, &size, 8);

    const uint64_t entry_start = file_off + write_buf.size();
    BlockLocation loc;
    loc.segment_id = cur_segment_;
    loc.offset = entry_start + kEntryHeaderSize;  // payload start
    loc.size = size;

    if (size <= kMaxBufferPayload) {
      if (!write_buf.empty() && write_buf.size() + kEntryHeaderSize + size > kFlushBytes)
        flush_buf();
      write_buf.insert(write_buf.end(), eh, eh + sizeof(eh));
      if (size > 0) write_buf.insert(write_buf.end(), payload, payload + size);
      if (write_buf.size() >= kFlushBytes) flush_buf();
    } else {
      write_buf.insert(write_buf.end(), eh, eh + sizeof(eh));
      flush_buf();
      if (size > 0) write_exact(fd, payload, static_cast<size_t>(size), file_off);
    }

    if (dedup) index_.emplace(id, loc);
    // With dedup=false (full-rewrite baseline), locations are recovered from
    // the manifest on restore; the index intentionally stays clean.
    stats.locations[i] = loc;

    ++stats.blocks_new;
    stats.status[i] = 0;
    stats.bytes_written += size + kEntryHeaderSize;
  }

  flush_buf();
  while (::fdatasync(fd) != 0) {
    if (errno != EINTR) throw_errno("fdatasync segment", errno);
  }
  file_io::sync_directory(blocks_dir_);
  return stats;
}

void BlockStore::register_location(const BlockId& id, BlockLocation loc) {
  std::lock_guard<std::mutex> lk(mu_);
  index_.emplace(id, std::move(loc));
}

bool BlockStore::probe(const BlockId& id, const uint8_t* payload, uint64_t size,
                       bool verify_bytes) {
  BlockLocation loc;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(id);
    if (it == index_.end()) return false;
    if (!verify_bytes) return true;
    loc = it->second;
  }
  auto rfd = get_read_fd(loc.segment_id);
  std::vector<uint8_t> stored(static_cast<size_t>(size));
  uint64_t ro = loc.offset;
  bool ok = read_exact(rfd->fd, stored.data(), static_cast<size_t>(size), ro);
  if (!ok) throw_errno("probe read", errno);
  if (std::memcmp(stored.data(), payload, static_cast<size_t>(size)) != 0)
    throw std::runtime_error("probe: 128-bit hash collision suspected for id " + id.hex() +
                             " (bytes differ but hashes match)");
  return true;
}

const BlockLocation* BlockStore::find(const BlockId& id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = index_.find(id);
  return it == index_.end() ? nullptr : &it->second;
}

void BlockStore::get_block(const BlockId& id, const BlockLocation& loc,
                           std::vector<uint8_t>& out) const {
  auto rfd = get_read_fd(loc.segment_id);
  out.resize(static_cast<size_t>(loc.size));
  uint64_t off = loc.offset;
  bool ok = read_exact(rfd->fd, out.data(), static_cast<size_t>(loc.size), off);
  if (!ok) throw std::runtime_error("get_block: short read for id " + id.hex());

  BlockId actual = hash_block(out.data(), out.size());
  if (!(actual == id))
    throw std::runtime_error("get_block: integrity check failed for id " + id.hex());
}

}  // namespace td
