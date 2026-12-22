#ifndef LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYMAPPED_H
#define LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYMAPPED_H
#include <molpro/linalg/array/DistrArraySpan.h>

#include <cstddef>
#include <string>

namespace molpro::linalg::array {
namespace detail {

/*!
 * @brief A temporary file mapped into memory, which is removed from the file system as soon as it has been created and
 * is given back when the object is destroyed
 */
class MappedFile {
public:
  MappedFile() = default;
  /*!
   * @brief Creates the file, in directory, with room for n doubles that are zero to begin with, and maps it
   * @param n number of doubles; nothing is created if it is zero
   * @param directory where to create the file
   * @throws std::runtime_error if the file cannot be created, filled to its size (e.g. because the disk is full) or
   * mapped
   */
  MappedFile(size_t n, const std::string& directory);
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& source) noexcept;
  MappedFile& operator=(MappedFile&& source) noexcept;
  ~MappedFile();
  //! The mapped memory, or an empty span for a file of no size
  [[nodiscard]] Span<double> span() const { return Span<double>(m_data, m_size); }

private:
  void release() noexcept;
  double* m_data = nullptr;
  size_t m_size = 0;
  int m_fd = -1;
};
} // namespace detail

/*!
 * @brief A distributed array whose local section is a temporary file that is mapped into memory
 *
 * The operating system keeps the mapped pages of the file in its page cache and writes them back to the file, or drops
 * them, when it needs the memory. The array is used like one in memory, through local_buffer() and without paging, so
 * that no data are copied between the file and the buffers of the program, which makes it much faster than a
 * DistrArrayFile if there is room for the file in the page cache. The memory of the pages that are mapped is not
 * accounted to the program's own allocations. The file is created in a directory that is on a local disk; mapped files
 * on a network file system are slow, and may not work at all.
 *
 * The file is sized, and its disk space reserved, when the array is created, so that a full disk is reported then and
 * not as a bus error when a page is written. The values are zero to begin with.
 *
 * On Windows the array is not available, see available().
 */
class DistrArrayMapped : private detail::MappedFile, public DistrArraySpan {
public:
  DistrArrayMapped() = delete;
  //! Whether this kind of array is implemented on the platform
  static constexpr bool available() {
#ifdef _WIN32
    return false;
#else
    return true;
#endif
  }
  /*!
   * @brief Creates an array with the distribution and communicator of source, and its values
   * @param source array to copy
   * @param directory where to create the file; if empty, the directory of the file of source if it is one, otherwise
   * the current directory
   * @throws std::runtime_error if the array is not available, or the file cannot be created
   */
  explicit DistrArrayMapped(const DistrArray& source, const std::string& directory = "");
  //! Creates another file, in the same directory, with the same values
  DistrArrayMapped(const DistrArrayMapped& source);
  DistrArrayMapped(DistrArrayMapped&& source) noexcept;
  DistrArrayMapped& operator=(const DistrArrayMapped&) = delete;
  DistrArrayMapped& operator=(DistrArrayMapped&& source) noexcept;
  ~DistrArrayMapped() override = default;

  //! The directory in which the file was created
  [[nodiscard]] const std::string& file_directory() const { return m_directory; }

private:
  DistrArrayMapped(const DistrArray& source, std::string directory, bool);
  std::string m_directory;
};

} // namespace molpro::linalg::array
#endif // LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYMAPPED_H
