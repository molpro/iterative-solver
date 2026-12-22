#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include "parallel_util.h"

#include <molpro/linalg/array/DistrArrayFile.h>
#include <molpro/linalg/array/DistrArrayMapped.h>
#include <molpro/linalg/array/util/Distribution.h>
#include <molpro/linalg/array/util/fs.h>

using molpro::linalg::array::DistrArrayFile;
using molpro::linalg::array::DistrArrayMapped;
using molpro::linalg::test::mpi_comm;

namespace {
size_t files_in(const fs::path& directory) {
  size_t n = 0;
  for ([[maybe_unused]] const auto& entry : fs::directory_iterator(directory))
    ++n;
  return n;
}
} // namespace

class DistrArrayMapped_Fixture : public ::testing::Test {
public:
  void SetUp() override {
    if (!DistrArrayMapped::available())
      GTEST_SKIP() << "mapped files are not available on this platform";
    MPI_Comm_rank(mpi_comm, &mpi_rank);
    MPI_Comm_size(mpi_comm, &mpi_size);
    directory = fs::temp_directory_path() / ("DistrArrayMapped-test-" + std::to_string(mpi_rank));
    fs::remove_all(directory);
    fs::create_directories(directory);
    make_source(size);
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(directory, ec);
  }
  void make_source(size_t dimension) {
    source = std::make_unique<DistrArrayFile>(dimension, mpi_comm);
    std::tie(lo, hi) = source->distribution().range(mpi_rank);
    std::vector<double> values(hi - lo);
    std::iota(values.begin(), values.end(), double(lo) + 1);
    source->put(lo, hi, values.data());
  }
  size_t size = 12;
  int mpi_rank, mpi_size;
  size_t lo, hi;
  fs::path directory;
  std::unique_ptr<DistrArrayFile> source;
};

TEST_F(DistrArrayMapped_Fixture, holds_a_copy_that_is_addressed_directly_in_memory) {
  DistrArrayMapped a(*source, directory.string());
  EXPECT_EQ(a.size(), size);
  EXPECT_EQ(a.disk_page_size(), 0);
  EXPECT_EQ(a.file_directory(), directory.string());
  EXPECT_EQ(a.get(lo, hi), source->get(lo, hi));
  // a change through the local buffer is a change of the array
  if (hi > lo) {
    auto buffer = a.local_buffer();
    ASSERT_EQ(buffer->size(), hi - lo);
    (*buffer)[0] = -3;
  }
  if (hi > lo)
    EXPECT_EQ(a.at(lo), -3);
  a.scal(2);
  if (hi > lo)
    EXPECT_EQ(a.at(lo), -6);
}

TEST_F(DistrArrayMapped_Fixture, file_is_not_left_in_the_directory) {
  {
    DistrArrayMapped a(*source, directory.string());
    EXPECT_EQ(files_in(directory), 0) << "the file should be unlinked from the file system once it has been mapped";
    DistrArrayMapped b(a);
    EXPECT_EQ(files_in(directory), 0);
  }
  EXPECT_EQ(files_in(directory), 0);
}

TEST_F(DistrArrayMapped_Fixture, copy_is_independent_of_the_original) {
  DistrArrayMapped a(*source, directory.string());
  DistrArrayMapped b(a);
  EXPECT_EQ(b.file_directory(), a.file_directory());
  EXPECT_EQ(b.get(lo, hi), a.get(lo, hi));
  b.scal(-1);
  EXPECT_EQ(a.get(lo, hi), source->get(lo, hi));
  EXPECT_DOUBLE_EQ(a.dot(b), -a.dot(a));
}

TEST_F(DistrArrayMapped_Fixture, move_keeps_the_values) {
  DistrArrayMapped a(*source, directory.string());
  DistrArrayMapped b(std::move(a));
  EXPECT_EQ(b.get(lo, hi), source->get(lo, hi));
  DistrArrayMapped c(*source, directory.string());
  c.scal(3);
  c = std::move(b);
  EXPECT_EQ(c.get(lo, hi), source->get(lo, hi));
  c.axpy(1, *source);
  auto doubled = source->get(lo, hi);
  for (auto& x : doubled)
    x *= 2;
  EXPECT_EQ(c.get(lo, hi), doubled);
}

TEST_F(DistrArrayMapped_Fixture, processes_without_a_local_section_are_supported) {
  make_source(1); // all but one process have nothing
  DistrArrayMapped a(*source, directory.string());
  EXPECT_EQ(a.size(), 1);
  EXPECT_EQ(a.get(lo, hi), source->get(lo, hi));
  EXPECT_DOUBLE_EQ(a.dot(*source), 1.0);
  DistrArrayMapped b(a);
  b.axpy(1, a);
  EXPECT_DOUBLE_EQ(b.dot(*source), 2.0);
}

TEST_F(DistrArrayMapped_Fixture, unwritable_directory_is_reported) {
  EXPECT_THROW(DistrArrayMapped(*source, (directory / "no-such-directory").string()), std::runtime_error);
}
