#ifndef LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYSLOT_H
#define LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYSLOT_H
#include <molpro/linalg/array/DistrArraySpan.h>

#include <memory>
#include <mutex>
#include <vector>

namespace molpro::linalg::array {

/*!
 * @brief A fixed number of equally sized slots in a buffer that is owned by the caller, from which arrays take their
 * memory
 *
 * A slot holds the local section of one distributed array. Slots are handed out by acquire() and returned by
 * release(); the buffer must outlive the pool and the arrays that use it.
 */
class SlotPool {
public:
  /*!
   * @param buffer memory for the slots, slot i being elements [i*slot_size, (i+1)*slot_size)
   * @param slot_size number of elements in a slot
   * @param nslots number of slots
   * @throws std::invalid_argument if the buffer holds fewer than slot_size*nslots elements
   */
  SlotPool(Span<double> buffer, size_t slot_size, size_t nslots);
  SlotPool(const SlotPool&) = delete;
  SlotPool& operator=(const SlotPool&) = delete;

  //! @return the index of a slot that nobody is using
  //! @throws std::runtime_error if all the slots are in use
  size_t acquire();
  //! Returns a slot, which has to have been acquired
  void release(size_t slot) noexcept;
  //! The memory of a slot
  Span<double> slot(size_t slot);

  size_t slot_size() const { return m_slot_size; }
  size_t capacity() const { return m_nslots; }
  //! The number of slots that are in use
  size_t in_use() const;
  //! The largest number of slots that have been in use at any time
  size_t high_water_mark() const;

private:
  Span<double> m_buffer;
  size_t m_slot_size;
  size_t m_nslots;
  mutable std::mutex m_mutex;
  std::vector<size_t> m_free; //!< indices of the slots that are not in use
  size_t m_high_water_mark = 0;
};

/*!
 * @brief A distributed array in memory, in a slot of a SlotPool, which it gives back on destruction
 *
 * The slot has to be as large as this process's section of the array. A copy of the array takes another slot.
 */
class DistrArraySlot : public DistrArraySpan {
public:
  DistrArraySlot() = delete;
  //! Creates an array in a free slot of pool, with the distribution and communicator of source, and its values
  //! @throws std::runtime_error if there is no free slot
  //! @throws std::invalid_argument if the slots are not the size of the local section of source
  DistrArraySlot(std::shared_ptr<SlotPool> pool, const DistrArray& source);
  //! Takes another slot of the pool of source, and copies the values
  DistrArraySlot(const DistrArraySlot& source);
  DistrArraySlot(DistrArraySlot&& source) noexcept;
  DistrArraySlot& operator=(const DistrArraySlot&) = delete;
  DistrArraySlot& operator=(DistrArraySlot&& source) noexcept;
  ~DistrArraySlot() override;

  const std::shared_ptr<SlotPool>& pool() const { return m_pool; }

private:
  DistrArraySlot(const std::shared_ptr<SlotPool>& pool, const DistrArray& source, size_t slot);
  static size_t acquire_slot(SlotPool& pool, const DistrArray& source);
  void give_back() noexcept;
  std::shared_ptr<SlotPool> m_pool; //!< null in an array that has been moved from
  size_t m_slot = 0;
};

} // namespace molpro::linalg::array
#endif // LINEARALGEBRA_SRC_MOLPRO_LINALG_ARRAY_DISTRARRAYSLOT_H
