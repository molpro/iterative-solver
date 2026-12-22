#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "parallel_util.h"

#include <molpro/linalg/array/DistrArrayFile.h>
#include <molpro/linalg/array/DistrArrayMapped.h>
#include <molpro/linalg/array/DistrArraySlot.h>
#include <molpro/linalg/array/DistrArraySpan.h>
#include <molpro/linalg/array/DistrArrayTemp.h>
#include <molpro/linalg/array/Span.h>
#include <molpro/linalg/array/util/Distribution.h>

using molpro::linalg::array::DistrArrayFile;
using molpro::linalg::array::DistrArraySlot;
using molpro::linalg::array::DistrArraySpan;
using molpro::linalg::array::DistrArrayTemp;
using molpro::linalg::array::SlotPool;
using molpro::linalg::array::Span;
using molpro::linalg::test::mpi_comm;

TEST(SlotPool, hands_out_every_slot_once_and_takes_them_back) {
  std::vector<double> buffer(12);
  SlotPool pool(Span<double>(buffer.data(), buffer.size()), 3, 4);
  std::vector<size_t> slots;
  for (int i = 0; i < 4; ++i)
    slots.push_back(pool.acquire());
  std::sort(slots.begin(), slots.end());
  EXPECT_EQ(slots, (std::vector<size_t>{0, 1, 2, 3}));
  EXPECT_EQ(pool.in_use(), 4);
  EXPECT_THROW(pool.acquire(), std::runtime_error);
  pool.release(2);
  EXPECT_EQ(pool.in_use(), 3);
  EXPECT_EQ(pool.acquire(), 2);
  EXPECT_EQ(pool.high_water_mark(), 4);
  EXPECT_EQ(pool.slot(1).data(), buffer.data() + 3);
  EXPECT_EQ(pool.slot(1).size(), 3);
}

TEST(SlotPool, buffer_that_is_too_small_is_refused) {
  std::vector<double> buffer(11);
  EXPECT_THROW(SlotPool(Span<double>(buffer.data(), buffer.size()), 3, 4), std::invalid_argument);
}

class DistrArrayTemp_Fixture : public ::testing::Test {
public:
  void SetUp() override {
    MPI_Comm_rank(mpi_comm, &mpi_rank);
    MPI_Comm_size(mpi_comm, &mpi_size);
    source = std::make_unique<DistrArrayFile>(size, mpi_comm);
    std::tie(lo, hi) = source->distribution().range(mpi_rank);
    std::vector<double> values(hi - lo);
    std::iota(values.begin(), values.end(), double(lo) + 1);
    source->put(lo, hi, values.data());
    // slots must fit the largest local section, so sizes are equal only if the dimension divides, and the test
    // dimension is chosen to make that the case on 1, 2, 3 and 4 processes
    buffer.resize(nslots * (hi - lo));
    pool = std::make_shared<SlotPool>(Span<double>(buffer.data(), buffer.size()), hi - lo, nslots);
  }
  const size_t size = 12;
  const size_t nslots = 3;
  int mpi_rank, mpi_size;
  size_t lo, hi;
  std::unique_ptr<DistrArrayFile> source;
  std::vector<double> buffer;
  std::shared_ptr<SlotPool> pool;
};

TEST_F(DistrArrayTemp_Fixture, slot_holds_a_copy_in_the_buffer_and_gives_the_slot_back) {
  {
    DistrArraySlot a(pool, *source);
    EXPECT_EQ(pool->in_use(), 1);
    EXPECT_EQ(a.get(lo, hi), source->get(lo, hi));
    // the copy is held in the buffer
    EXPECT_EQ(std::vector<double>(buffer.begin(), buffer.begin() + (hi - lo)), source->get(lo, hi));
    a.scal(2);
    EXPECT_NE(a.get(lo, hi), source->get(lo, hi));
    DistrArraySlot b(a);
    EXPECT_EQ(pool->in_use(), 2);
    EXPECT_EQ(b.get(lo, hi), a.get(lo, hi));
    DistrArraySlot c(std::move(b));
    EXPECT_EQ(pool->in_use(), 2);
  }
  EXPECT_EQ(pool->in_use(), 0);
}

TEST_F(DistrArrayTemp_Fixture, slot_pool_that_is_full_throws_and_keeps_its_slots) {
  std::vector<DistrArraySlot> arrays;
  for (size_t i = 0; i < nslots; ++i)
    arrays.emplace_back(pool, *source);
  EXPECT_THROW(DistrArraySlot(pool, *source), std::runtime_error);
  EXPECT_EQ(pool->in_use(), nslots);
  arrays.pop_back();
  EXPECT_NO_THROW(DistrArraySlot(pool, *source));
}

TEST_F(DistrArrayTemp_Fixture, slot_of_the_wrong_size_is_refused_without_taking_a_slot) {
  std::vector<double> small(2 * nslots);
  auto other = std::make_shared<SlotPool>(Span<double>(small.data(), small.size()), 2, nslots);
  if (hi - lo != 2)
    EXPECT_THROW(DistrArraySlot(other, *source), std::invalid_argument);
  EXPECT_EQ(other->in_use(), 0);
}

TEST_F(DistrArrayTemp_Fixture, temp_in_a_file_and_in_a_slot_behave_the_same) {
  DistrArrayTemp in_file(*source);
  DistrArrayTemp in_slot(pool, *source);
  EXPECT_FALSE(in_file.in_slot());
  EXPECT_TRUE(in_slot.in_slot());
  EXPECT_EQ(in_file.size(), size);
  EXPECT_EQ(in_slot.size(), size);
  EXPECT_EQ(in_file.get(lo, hi), in_slot.get(lo, hi));
  for (auto* a : {&in_file, &in_slot}) {
    a->axpy(2, *source);
    a->scal(0.5);
  }
  EXPECT_THAT(in_slot.get(lo, hi), ::testing::Pointwise(::testing::DoubleEq(), in_file.get(lo, hi)));
  EXPECT_DOUBLE_EQ(in_file.dot(in_slot), in_slot.dot(in_file));
  EXPECT_DOUBLE_EQ(in_slot.dot(*source), in_file.dot(*source));
  // an array of either kind can be the source of a copy, which is kept in the same way
  DistrArrayTemp copy_of_slot(in_slot);
  DistrArrayTemp copy_of_file(in_file);
  EXPECT_TRUE(copy_of_slot.in_slot());
  EXPECT_FALSE(copy_of_file.in_slot());
  EXPECT_EQ(pool->in_use(), 2);
  EXPECT_EQ(copy_of_slot.get(lo, hi), in_slot.get(lo, hi));
}

TEST_F(DistrArrayTemp_Fixture, create_temp_copy_uses_a_slot_if_there_is_a_pool) {
  EXPECT_TRUE(DistrArrayTemp::CreateTempCopy(pool, *source).in_slot());
  EXPECT_FALSE(DistrArrayTemp::CreateTempCopy(nullptr, *source).in_slot());
}

TEST_F(DistrArrayTemp_Fixture, slot_of_a_temp_gives_its_slot_back_when_the_temp_is_destroyed) {
  {
    DistrArrayTemp a(pool, *source);
    auto b = std::move(a);
    EXPECT_EQ(pool->in_use(), 1);
  }
  EXPECT_EQ(pool->in_use(), 0);
}

TEST_F(DistrArrayTemp_Fixture, temp_in_a_mapped_file_behaves_like_the_others) {
  if (!molpro::linalg::array::DistrArrayMapped::available())
    GTEST_SKIP() << "mapped files are not available on this platform";
  auto mapped = DistrArrayTemp::CreateMappedCopy(*source);
  DistrArrayTemp in_file(*source);
  EXPECT_TRUE(mapped.in_mapped_file());
  EXPECT_FALSE(mapped.in_slot());
  EXPECT_FALSE(in_file.in_mapped_file());
  EXPECT_EQ(mapped.disk_page_size(), 0);
  EXPECT_EQ(mapped.get(lo, hi), in_file.get(lo, hi));
  for (auto* a : {&in_file, &mapped}) {
    a->axpy(2, *source);
    a->scal(0.5);
  }
  EXPECT_THAT(mapped.get(lo, hi), ::testing::Pointwise(::testing::DoubleEq(), in_file.get(lo, hi)));
  EXPECT_DOUBLE_EQ(in_file.dot(mapped), mapped.dot(in_file));
  EXPECT_DOUBLE_EQ(mapped.dot(*source), in_file.dot(*source));
  // a copy is kept in the same way, next to the original
  DistrArrayTemp copy_of_mapped(mapped);
  EXPECT_TRUE(copy_of_mapped.in_mapped_file());
  EXPECT_EQ(copy_of_mapped.file_directory(), mapped.file_directory());
  EXPECT_EQ(copy_of_mapped.get(lo, hi), mapped.get(lo, hi));
  copy_of_mapped.scal(0);
  EXPECT_NE(mapped.get(lo, hi), copy_of_mapped.get(lo, hi));
}
