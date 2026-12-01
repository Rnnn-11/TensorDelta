#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

namespace td::file_io {

[[noreturn]] inline void throw_errno(const std::string& action, int error) {
  throw std::runtime_error(action + ": " + std::strerror(error));
}

struct FdGuard {
  int fd;
  explicit FdGuard(int fd) : fd(fd) {}
  ~FdGuard() { if (fd >= 0) ::close(fd); }
  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
};

inline void sync_directory(const std::string& path) {
  FdGuard dir(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (dir.fd < 0) throw_errno("open directory " + path, errno);
  while (::fsync(dir.fd) != 0) {
    if (errno != EINTR) throw_errno("fsync directory " + path, errno);
  }
}

}  // namespace td::file_io
