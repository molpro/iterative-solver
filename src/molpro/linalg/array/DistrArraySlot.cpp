#include "DistrArraySlot.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace molpro::linalg::array {

SlotPool::SlotPool(Span<double> buffer, size_t slot_size, size_t nslots)
    : m_buffer(buffer), m_slot_size(slot_size), m_nslots(nslots) {
  if (buffer.size() < slot_size * nslots)
    throw std::invalid_argument("SlotPool: buffer of " + std::to_string(buffer.size()) + " elements is too small for " +
                                std::to_string(nslots) + " slots of " + std::to_string(slot_size));
  m_free.resize(nslots);
  for (size_t i = 0; i < nslots; ++i)
    m_free[i] = nslots - 1 - i; // so that slots are handed out in order
}

size_t SlotPool::acquire() {
  std::lock_guard lock(m_mutex);
  if (m_free.empty())
    throw std::runtime_error("SlotPool: all " + std::to_string(m_nslots) + " slots of the buffer are in use");
  const auto slot = m_free.back();
  m_free.pop_back();
  m_high_water_mark = std::max(m_high_water_mark, m_nslots - m_free.size());
  return slot;
}

void SlotPool::release(size_t slot) noexcept {
  std::lock_guard lock(m_mutex);
  m_free.push_back(slot);
}

Span<double> SlotPool::slot(size_t slot) {
  if (slot >= m_nslots)
    throw std::out_of_range("SlotPool: no slot " + std::to_string(slot));
  return Span<double>(m_buffer.data() + slot * m_slot_size, m_slot_size);
}

size_t SlotPool::in_use() const {
  std::lock_guard lock(m_mutex);
  return m_nslots - m_free.size();
}

size_t SlotPool::high_water_mark() const {
  std::lock_guard lock(m_mutex);
  return m_high_water_mark;
}

size_t DistrArraySlot::acquire_slot(SlotPool& pool, const DistrArray& source) {
  const auto [lo, hi] = source.local_range();
  if (hi - lo != pool.slot_size())
    throw std::invalid_argument("DistrArraySlot: the local section of the array has " + std::to_string(hi - lo) +
                                " elements, but the slots have " + std::to_string(pool.slot_size()));
  return pool.acquire();
}

DistrArraySlot::DistrArraySlot(std::shared_ptr<SlotPool> pool, const DistrArray& source)
    : DistrArraySlot(pool, source, acquire_slot(*pool, source)) {}

// the slot is given back if anything fails, as the destructor does not run for an object that was not constructed
DistrArraySlot::DistrArraySlot(const std::shared_ptr<SlotPool>& pool, const DistrArray& source, size_t slot) try
    : DistrArraySpan(std::make_unique<Distribution>(source.distribution()), pool->slot(slot), source.communicator()),
      m_pool(pool), m_slot(slot) {
  copy(source);
} catch (...) {
  pool->release(slot);
}

DistrArraySlot::DistrArraySlot(const DistrArraySlot& source) : DistrArraySlot(source.m_pool, source) {}

DistrArraySlot::DistrArraySlot(DistrArraySlot&& source) noexcept
    : DistrArraySpan(std::move(source)), m_pool(std::move(source.m_pool)), m_slot(source.m_slot) {}

DistrArraySlot& DistrArraySlot::operator=(DistrArraySlot&& source) noexcept {
  if (this != &source) {
    give_back();
    DistrArraySpan::operator=(std::move(source));
    m_pool = std::move(source.m_pool);
    m_slot = source.m_slot;
  }
  return *this;
}

DistrArraySlot::~DistrArraySlot() { give_back(); }

void DistrArraySlot::give_back() noexcept {
  if (m_pool)
    m_pool->release(m_slot);
  m_pool.reset();
}

} // namespace molpro::linalg::array
