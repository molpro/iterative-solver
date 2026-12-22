#include "DistrArrayMapped.h"

#include <molpro/linalg/array/DistrArrayDisk.h>
#include <molpro/linalg/array/util/fs.h>
#include <molpro/linalg/array/util/temp_file.h>
#include <molpro/mpi.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace molpro::linalg::array {
namespace detail {
namespace {
#ifndef _WIN32
[[noreturn]] void fail(const std::string& what, const fs::path& file, int err) {
  throw std::runtime_error("DistrArrayMapped: failed to " + what + " " + file.string() + ": " + std::strerror(err));
}

//! Gives the file its size, with the disk space reserved if the file system can do that
void size_file(int fd, size_t bytes, const fs::path& file) {
  int err = 0;
#if defined(__linux__)
  err = posix_fallocate(fd, 0, static_cast<off_t>(bytes));
  if (err == EOPNOTSUPP || err == EINVAL || err == ENOSYS)
    err = 0; // the file system cannot reserve space, which is not an error
#elif defined(__APPLE__)
  fstore_t store{F_ALLOCATEALL, F_PEOFPOSMODE, 0, static_cast<off_t>(bytes), 0};
  if (fcntl(fd, F_PREALLOCATE, &store) == -1 && errno == ENOSPC)
    err = ENOSPC;
#endif
  if (err == 0 && ftruncate(fd, static_cast<off_t>(bytes)) == -1)
    err = errno;
  if (err != 0)
    fail("reserve the space for", file, err);
}
#endif
} // namespace

MappedFile::MappedFile(size_t n, const std::string& directory) {
#ifdef _WIN32
  (void)n;
  (void)directory;
  throw std::runtime_error("DistrArrayMapped is not available on Windows");
#else
  if (n == 0)
    return;
  const auto name = util::temp_file_name(
      fs::absolute(fs::path(directory)) / ("DistrArrayMapped-" + std::to_string(molpro::mpi::rank_global())), ".dat");
  const size_t bytes = n * sizeof(double);
  m_fd = open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
  if (m_fd == -1)
    fail("create", name, errno);
  std::error_code ec;
  fs::remove(name, ec); // the file lives until it is unmapped and closed
  try {
    size_file(m_fd, bytes, name);
    void* address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, m_fd, 0);
    if (address == MAP_FAILED)
      fail("map", name, errno);
    m_data = static_cast<double*>(address);
    m_size = n;
  } catch (...) {
    release();
    throw;
  }
#endif
}

MappedFile::MappedFile(MappedFile&& source) noexcept
    : m_data(std::exchange(source.m_data, nullptr)), m_size(std::exchange(source.m_size, 0)),
      m_fd(std::exchange(source.m_fd, -1)) {}

MappedFile& MappedFile::operator=(MappedFile&& source) noexcept {
  if (this != &source) {
    release();
    m_data = std::exchange(source.m_data, nullptr);
    m_size = std::exchange(source.m_size, 0);
    m_fd = std::exchange(source.m_fd, -1);
  }
  return *this;
}

MappedFile::~MappedFile() { release(); }

void MappedFile::release() noexcept {
#ifndef _WIN32
  if (m_data != nullptr)
    munmap(m_data, m_size * sizeof(double));
  if (m_fd != -1)
    close(m_fd);
#endif
  m_data = nullptr;
  m_size = 0;
  m_fd = -1;
}
} // namespace detail

DistrArrayMapped::DistrArrayMapped(const DistrArray& source, const std::string& directory)
    : DistrArrayMapped(source, DistrArrayDisk::temp_copy_directory(source, directory), true) {}

DistrArrayMapped::DistrArrayMapped(const DistrArray& source, std::string directory, bool)
    : detail::MappedFile(source.local_range().second - source.local_range().first, directory),
      DistrArraySpan(std::make_unique<Distribution>(source.distribution()), detail::MappedFile::span(),
                     source.communicator()),
      m_directory(std::move(directory)) {
  copy(source);
}

DistrArrayMapped::DistrArrayMapped(const DistrArrayMapped& source)
    : DistrArrayMapped(static_cast<const DistrArray&>(source), source.m_directory, true) {}

DistrArrayMapped::DistrArrayMapped(DistrArrayMapped&& source) noexcept
    : detail::MappedFile(std::move(static_cast<detail::MappedFile&>(source))), DistrArraySpan(std::move(source)),
      m_directory(std::move(source.m_directory)) {}

DistrArrayMapped& DistrArrayMapped::operator=(DistrArrayMapped&& source) noexcept {
  if (this != &source) {
    DistrArraySpan::operator=(std::move(source));
    detail::MappedFile::operator=(std::move(static_cast<detail::MappedFile&>(source)));
    m_directory = std::move(source.m_directory);
  }
  return *this;
}

} // namespace molpro::linalg::array
