#ifndef ITERATIVESOLVER_TEST_H
#define ITERATIVESOLVER_TEST_H
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <molpro/mpi.h>
class MPIEnvironment : public ::testing::Environment {
public:
  void SetUp() override {
    ASSERT_EQ(molpro::mpi::init(), 0);
    const auto rank = molpro::mpi::rank_global();
    const auto size = molpro::mpi::size_global();
    if (rank == 0)
      std::cout << size << " MPI process" << (size > 1 ? "es " : "") << std::endl;
    ::testing::TestEventListeners& listeners = ::testing::UnitTest::GetInstance()->listeners();
    if (rank != 0)
      delete listeners.Release(listeners.default_result_printer());
  }
  void TearDown() override { ASSERT_EQ(molpro::mpi::finalize(), 0); }
};

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new MPIEnvironment);
  return RUN_ALL_TESTS();
}

template <class T>
std::ostream& operator<<(std::ostream& o, const std::vector<T>& v) {
  for (const auto& s : v)
    o << s << " ";
  return o;
}

#endif // ITERATIVESOLVER_TEST_H
