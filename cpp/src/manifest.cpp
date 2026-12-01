// TensorDelta - manifest.cpp
#include "manifest.hpp"

#include "file_io.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#define XXH_INLINE_ALL
#include "xxhash.h"

#include <cstring>
#include <stdexcept>

namespace td {

namespace {

constexpr size_t kHeaderSize = 4 + 4 + 8 + 8 + 8;  // magic, version, seq, body_size, body_xxh64

void put_u32(std::string& s, uint32_t v) {
  s.append(reinterpret_cast<const char*>(&v), 4);
}
void put_u64(std::string& s, uint64_t v) {
  s.append(reinterpret_cast<const char*>(&v), 8);
}
void put_str(std::string& s, const std::string& v) {
  put_u32(s, static_cast<uint32_t>(v.size()));
  s.append(v);
}
void put_i64(std::string& s, int64_t v) {
  s.append(reinterpret_cast<const char*>(&v), 8);
}

struct Reader {
  const uint8_t* p;
  const uint8_t* end;
  void take(void* dst, size_t n) {
    if (static_cast<size_t>(end - p) < n)
      throw std::runtime_error("manifest: truncated body");
    std::memcpy(dst, p, n);
    p += n;
  }
  uint8_t u8() { uint8_t v; take(&v, 1); return v; }
  uint32_t u32() { uint32_t v; take(&v, 4); return v; }
  uint64_t u64() { uint64_t v; take(&v, 8); return v; }
  int64_t i64() { int64_t v; take(&v, 8); return v; }
  std::string str() {
    uint32_t n = u32();
    if (static_cast<size_t>(end - p) < n)
      throw std::runtime_error("manifest: truncated string");
    std::string s(reinterpret_cast<const char*>(p), n);
    p += n;
    return s;
  }
  BlockId block_id() {
    BlockId id;
    id.lo = u64();
    id.hi = u64();
    return id;
  }
};

std::string read_file(const std::string& path, bool& exists) {
  file_io::FdGuard file(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
  exists = file.fd >= 0;
  if (!exists) {
    if (errno == ENOENT) return {};
    file_io::throw_errno("open manifest " + path, errno);
  }
  std::string data;
  char buffer[8192];
  for (;;) {
    ssize_t n = ::read(file.fd, buffer, sizeof(buffer));
    if (n == 0) return data;
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) file_io::throw_errno("read manifest " + path, errno);
    data.append(buffer, static_cast<size_t>(n));
  }
}

}  // namespace

std::string Manifest::serialize() const {
  std::string body;
  put_u64(body, block_size);
  put_u32(body, next_segment_id);
  put_u32(body, next_delta_segment_id);
  put_u32(body, static_cast<uint32_t>(checkpoints.size()));
  for (const auto& cp : checkpoints) {
    put_u64(body, cp.id);
    put_u64(body, cp.created_unix_sec);
    put_str(body, cp.name);
    put_u32(body, static_cast<uint32_t>(cp.tensors.size()));
    for (const auto& t : cp.tensors) {
      put_str(body, t.meta.name);
      put_str(body, t.meta.dtype);
      put_u64(body, t.meta.nbytes);
      put_u64(body, static_cast<uint64_t>(t.meta.shape.size()));
      for (int64_t d : t.meta.shape) put_i64(body, d);
      put_u64(body, static_cast<uint64_t>(t.blocks.size()));
      for (const auto& b : t.blocks) {
        body.push_back(static_cast<char>(b.kind));
        body.push_back(static_cast<char>(b.strategy));
        body.push_back('\0');
        body.push_back('\0');  // pad to 4-byte alignment of the record
        put_u64(body, b.content_id.lo);
        put_u64(body, b.content_id.hi);
        put_u32(body, b.loc.segment_id);
        put_u64(body, b.loc.offset);
        put_u64(body, b.loc.size);
        put_u64(body, b.payload_id.lo);
        put_u64(body, b.payload_id.hi);
        put_u64(body, b.base_id.lo);
        put_u64(body, b.base_id.hi);
        put_u32(body, b.chain_depth);
        put_u64(body, b.raw_size);
      }
    }
  }

  std::string out;
  out.reserve(kHeaderSize + body.size());
  out.append(kMagic, 4);
  put_u32(out, kFormatVersion);
  put_u64(out, seq);
  put_u64(out, body.size());
  put_u64(out, XXH64(body.data(), body.size(), 0));
  out.append(body);
  return out;
}

Manifest Manifest::deserialize(const std::string& bytes) {
  if (bytes.size() < kHeaderSize) throw std::runtime_error("manifest: too small");
  if (std::memcmp(bytes.data(), kMagic, 4) != 0)
    throw std::runtime_error("manifest: bad magic");
  Reader h{reinterpret_cast<const uint8_t*>(bytes.data()) + 4,
           reinterpret_cast<const uint8_t*>(bytes.data()) + kHeaderSize};
  uint32_t version = h.u32();
  if (version != kFormatVersion)
    throw std::runtime_error("manifest: unsupported format version " + std::to_string(version) +
                             " (this build reads v" + std::to_string(kFormatVersion) + ")");
  Manifest m;
  m.seq = h.u64();
  uint64_t body_size = h.u64();
  uint64_t body_crc = h.u64();
  if (bytes.size() != kHeaderSize + body_size)
    throw std::runtime_error("manifest: size mismatch (truncated or corrupt)");
  const uint8_t* body_p = reinterpret_cast<const uint8_t*>(bytes.data()) + kHeaderSize;
  if (XXH64(body_p, static_cast<size_t>(body_size), 0) != body_crc)
    throw std::runtime_error("manifest: checksum mismatch (corrupt)");

  Reader r{body_p, body_p + body_size};
  m.block_size = r.u64();
  m.next_segment_id = r.u32();
  m.next_delta_segment_id = r.u32();
  uint32_t n_cp = r.u32();
  m.checkpoints.resize(n_cp);
  for (auto& cp : m.checkpoints) {
    cp.id = r.u64();
    cp.created_unix_sec = r.u64();
    cp.name = r.str();
    uint32_t n_t = r.u32();
    cp.tensors.resize(n_t);
    for (auto& t : cp.tensors) {
      t.meta.name = r.str();
      t.meta.dtype = r.str();
      t.meta.nbytes = r.u64();
      uint64_t n_dims = r.u64();
      t.meta.shape.resize(n_dims);
      for (uint64_t i = 0; i < n_dims; ++i) t.meta.shape[i] = r.i64();
      uint64_t n_blocks = r.u64();
      t.blocks.resize(n_blocks);
      for (auto& b : t.blocks) {
        b.kind = r.u8();
        b.strategy = r.u8();
        r.p += 2;  // skip 2 padding bytes (part of the uniform record)
        b.content_id = r.block_id();
        b.loc.segment_id = r.u32();
        b.loc.offset = r.u64();
        b.loc.size = r.u64();
        b.payload_id = r.block_id();
        b.base_id = r.block_id();
        b.chain_depth = r.u32();
        b.raw_size = r.u64();
      }
    }
  }
  if (r.p != r.end) throw std::runtime_error("manifest: trailing bytes in body");
  return m;
}

bool Manifest::load(const std::string& path, Manifest& out) {
  bool exists = false;
  std::string bytes = read_file(path, exists);
  if (!exists) return false;
  out = Manifest::deserialize(bytes);
  return true;
}

void Manifest::commit(const std::string& path, bool* published) const {
  if (published) *published = false;
  const std::string tmp = path + ".tmp";
  std::string bytes = serialize();
  {
    file_io::FdGuard file(::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
    if (file.fd < 0) file_io::throw_errno("manifest: cannot create " + tmp, errno);
    size_t put = 0;
    while (put < bytes.size()) {
      ssize_t w = ::write(file.fd, bytes.data() + put, bytes.size() - put);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) file_io::throw_errno("manifest write", w == 0 ? EIO : errno);
      put += static_cast<size_t>(w);
    }
    while (::fsync(file.fd) != 0) {
      if (errno != EINTR) file_io::throw_errno("manifest fsync", errno);
    }
  }
  // ---- crash-injection points (multi-phase crash tests only) ----
  // These process-exits simulate crashes at precise commit stages. They are
  // active only when the corresponding env var is set (set by tests). They do
  // NOT emulate power loss: process exit preserves page-cache contents, so a
  // crash here proves crash-CONSISTENCY, not power-loss durability.
  if (const char* cp = ::getenv("TD_CRASH_BEFORE_RENAME")) {
    (void)cp;
    ::_exit(137);
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    throw std::runtime_error(std::string("manifest: rename failed: ") + std::strerror(errno));
  }
  if (published) *published = true;
  if (const char* cp = ::getenv("TD_CRASH_AFTER_RENAME")) {
    (void)cp;
    ::_exit(138);  // renamed but directory not yet fsynced
  }
  size_t slash = path.find_last_of('/');
  std::string dir = slash == std::string::npos ? "." : path.substr(0, slash == 0 ? 1 : slash);
  file_io::sync_directory(dir);
}

std::string manifest_path(const std::string& root) { return root + "/manifest.bin"; }

}  // namespace td
