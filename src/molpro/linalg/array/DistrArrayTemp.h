#ifndef LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYTEMP_H
#define LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYTEMP_H
#include <molpro/linalg/array/DistrArrayDisk.h>
#include <molpro/linalg/array/DistrArrayFile.h>
#include <molpro/linalg/array/DistrArrayMapped.h>
#include <molpro/linalg/array/DistrArraySlot.h>

#include <memory>
#include <string>

namespace molpro::linalg::array {

/*!
 * @brief A temporary distributed array, whose values are in a file, in memory in a slot of a SlotPool, or in a file
 * that is mapped into memory
 *
 * Which of the three is decided when the array is created, so that code that creates and uses many such arrays, as an
 * iterative solver does, can be given any of them. All operations are those of the array it holds: a file is paged
 * through, and a slot and a mapped file are addressed directly. A copy of the array is kept in the same way as the
 * original.
 *
 * It is a DistrArrayDisk so that algorithms treat it as an array that may be on disk, and use disk_page_size() to
 * find out whether it is.
 */
class DistrArrayTemp : public DistrArrayDisk {
public:
  DistrArrayTemp() = delete;
  //! Creates a copy of source in a file, which is erased on destruction, in the directory of the file of source if it
  //! is a file, otherwise in directory
  explicit DistrArrayTemp(const DistrArray& source, const std::string& directory = "");
  //! Creates a copy of source in a file, in the directory of the file of source if it is one, otherwise the current one
  static DistrArrayTemp CreateTempCopy(const DistrArray& source, const std::string& directory = "") {
    return DistrArrayTemp(source, directory);
  }
  //! Creates a copy of source in a free slot of pool. @copydetails DistrArraySlot::DistrArraySlot
  DistrArrayTemp(std::shared_ptr<SlotPool> pool, const DistrArray& source);
  //! Creates a copy of source in a slot of pool if there is one, otherwise in a file in directory
  static DistrArrayTemp CreateTempCopy(const std::shared_ptr<SlotPool>& pool, const DistrArray& source,
                                       const std::string& directory = "");
  DistrArrayTemp(const DistrArrayTemp& source);
  DistrArrayTemp(DistrArrayTemp&& source) noexcept = default;
  DistrArrayTemp& operator=(const DistrArrayTemp&) = delete;
  DistrArrayTemp& operator=(DistrArrayTemp&& source) noexcept;

  //! Creates a copy of source in a file that is mapped into memory, as DistrArrayMapped, in directory or, if that is
  //! empty, in the directory of the file of source if it is one, otherwise the current one. Where DistrArrayMapped is
  //! not available, the copy is in an ordinary file.
  static DistrArrayTemp CreateMappedCopy(const DistrArray& source, const std::string& directory = "");

  //! Whether the values are in a slot of a pool, rather than in a file
  [[nodiscard]] bool in_slot() const { return dynamic_cast<const DistrArraySlot*>(m_impl.get()) != nullptr; }
  //! Whether the values are in a file that is mapped into memory
  [[nodiscard]] bool in_mapped_file() const { return dynamic_cast<const DistrArrayMapped*>(m_impl.get()) != nullptr; }
  //! The directory of the file holding the array, or an empty string if it is in a slot
  [[nodiscard]] std::string file_directory() const override;
  //! Dummy, as for DistrArrayFile: a file is erased by the destructor
  void erase() override {}

  [[nodiscard]] std::unique_ptr<LocalBuffer> local_buffer() override { return m_impl->local_buffer(); }
  [[nodiscard]] std::unique_ptr<const LocalBuffer> local_buffer() const override {
    return std::as_const(*m_impl).local_buffer();
  }
  [[nodiscard]] const Distribution& distribution() const override { return m_impl->distribution(); }
  [[nodiscard]] size_t disk_page_size() const override { return m_impl->disk_page_size(); }
  [[nodiscard]] value_type at(index_type ind) const override { return m_impl->at(ind); }
  void set(index_type ind, value_type val) override { m_impl->set(ind, val); }
  void get(index_type lo, index_type hi, value_type* buf) const override { m_impl->get(lo, hi, buf); }
  [[nodiscard]] std::vector<value_type> get(index_type lo, index_type hi) const override { return m_impl->get(lo, hi); }
  void put(index_type lo, index_type hi, const value_type* data) override { m_impl->put(lo, hi, data); }
  void acc(index_type lo, index_type hi, const value_type* data) override { m_impl->acc(lo, hi, data); }
  [[nodiscard]] std::vector<value_type> gather(const std::vector<index_type>& indices) const override {
    return m_impl->gather(indices);
  }
  void scatter(const std::vector<index_type>& indices, const std::vector<value_type>& data) override {
    m_impl->scatter(indices, data);
  }
  void scatter_acc(std::vector<index_type>& indices, const std::vector<value_type>& data) override {
    m_impl->scatter_acc(indices, data);
  }
  [[nodiscard]] std::vector<value_type> vec() const override { return m_impl->vec(); }

private:
  explicit DistrArrayTemp(std::unique_ptr<DistrArray> impl);
  std::unique_ptr<DistrArray> m_impl;
};

} // namespace molpro::linalg::array
#endif // LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYTEMP_H
