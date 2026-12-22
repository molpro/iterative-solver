#include "DistrArrayTemp.h"

namespace molpro::linalg::array {

DistrArrayTemp::DistrArrayTemp(std::unique_ptr<DistrArray> impl)
    : DistrArrayDisk(std::make_unique<Distribution>(impl->distribution()), impl->communicator()),
      m_impl(std::move(impl)) {}

DistrArrayTemp::DistrArrayTemp(const DistrArray& source, const std::string& directory)
    : DistrArrayTemp(std::make_unique<DistrArrayFile>(DistrArrayFile::CreateTempCopy(source, directory))) {}

DistrArrayTemp::DistrArrayTemp(std::shared_ptr<SlotPool> pool, const DistrArray& source)
    : DistrArrayTemp(std::make_unique<DistrArraySlot>(std::move(pool), source)) {}

DistrArrayTemp DistrArrayTemp::CreateTempCopy(const std::shared_ptr<SlotPool>& pool, const DistrArray& source,
                                              const std::string& directory) {
  if (pool)
    return DistrArrayTemp(pool, source);
  return DistrArrayTemp(source, directory);
}

DistrArrayTemp DistrArrayTemp::CreateMappedCopy(const DistrArray& source, const std::string& directory) {
  if constexpr (DistrArrayMapped::available())
    return DistrArrayTemp(std::make_unique<DistrArrayMapped>(source, directory));
  else
    return DistrArrayTemp(source, directory);
}

DistrArrayTemp::DistrArrayTemp(const DistrArrayTemp& source)
    : DistrArrayTemp(source.in_slot()
                         ? DistrArrayTemp(static_cast<const DistrArraySlot&>(*source.m_impl).pool(), source)
                     : source.in_mapped_file() ? CreateMappedCopy(source, source.file_directory())
                                               : DistrArrayTemp(source, std::string{})) {}

DistrArrayTemp& DistrArrayTemp::operator=(DistrArrayTemp&& source) noexcept {
  if (this != &source) {
    DistrArray::operator=(std::move(source));
    m_impl = std::move(source.m_impl);
  }
  return *this;
}

std::string DistrArrayTemp::file_directory() const {
  if (const auto* file = dynamic_cast<const DistrArrayFile*>(m_impl.get()))
    return file->file_directory();
  if (const auto* mapped = dynamic_cast<const DistrArrayMapped*>(m_impl.get()))
    return mapped->file_directory();
  return {};
}

} // namespace molpro::linalg::array
