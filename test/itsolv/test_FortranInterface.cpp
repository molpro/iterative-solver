// Tests of the Fortran interface (src/molpro/linalg/IterativeSolverF.F90); the tests themselves are in
// test_FortranInterfaceF.f90, and each returns non-zero on success.
#include "test.h"

#include <cstdlib>
#include <iostream>

#ifndef NOFORTRAN
extern "C" int test_verbosityf();
extern "C" int test_finalize_allf();
extern "C" int test_mpicommf();
extern "C" int test_initial_guess_and_max_iterf();
extern "C" int test_options_and_algorithmf();
extern "C" int test_minimizef();
extern "C" int test_problem_callbacksf();
extern "C" int test_distributed_eigensystemf();
extern "C" int test_distributed_given_distributionf();
extern "C" int test_distributed_equationsf();
extern "C" int test_distributed_nonlinearf();
extern "C" int test_q_bufferf();
extern "C" int test_q_buffer_given_distributionf();
extern "C" int test_q_buffer_too_few_slotsf();
extern "C" int test_q_buffer_too_few_slots_pcgf();
extern "C" int test_q_buffer_too_few_slots_leanf();
extern "C" int test_q_buffer_leanf();
extern "C" int test_q_mappedf();
extern "C" int test_q_buffer_wrong_shapef();
extern "C" int test_q_buffer_and_mappedf();
extern "C" int test_q_buffer_exhaustedf();
extern "C" int test_default_rangef();
extern "C" int test_live_solverf();
extern "C" int test_buffer_too_small_fullf();
extern "C" int test_buffer_too_small_distributedf();
extern "C" int test_problem_distribution_mismatchf();

TEST(FortranInterface, verbosity) { EXPECT_NE(test_verbosityf(), 0); }
TEST(FortranInterface, finalize_all) { EXPECT_NE(test_finalize_allf(), 0); }
TEST(FortranInterface, mpicomm) { EXPECT_NE(test_mpicommf(), 0); }
TEST(FortranInterface, initial_guess_and_max_iter) { EXPECT_NE(test_initial_guess_and_max_iterf(), 0); }
TEST(FortranInterface, options_and_algorithm) { EXPECT_NE(test_options_and_algorithmf(), 0); }
TEST(FortranInterface, minimize) { EXPECT_NE(test_minimizef(), 0); }
TEST(FortranInterface, problem_callbacks) { EXPECT_NE(test_problem_callbacksf(), 0); }
TEST(FortranInterface, distributed_eigensystem) { EXPECT_NE(test_distributed_eigensystemf(), 0); }
TEST(FortranInterface, distributed_given_distribution) { EXPECT_NE(test_distributed_given_distributionf(), 0); }
TEST(FortranInterface, distributed_equations) { EXPECT_NE(test_distributed_equationsf(), 0); }
TEST(FortranInterface, distributed_nonlinear) { EXPECT_NE(test_distributed_nonlinearf(), 0); }
TEST(FortranInterface, q_buffer) { EXPECT_NE(test_q_bufferf(), 0); }
TEST(FortranInterface, q_buffer_lean) { EXPECT_NE(test_q_buffer_leanf(), 0); }
TEST(FortranInterface, q_mapped) { EXPECT_NE(test_q_mappedf(), 0); }
TEST(FortranInterface, q_buffer_given_distribution) { EXPECT_NE(test_q_buffer_given_distributionf(), 0); }
TEST(FortranInterface, default_range) { EXPECT_NE(test_default_rangef(), 0); }

//! Runs a function that stops with an exception, as an uncaught one does in a Fortran program: it prints the message
//! and aborts, instead of being caught by the test framework
template <class F>
int aborting_on_exception(F function) {
  try {
    return function();
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    std::abort();
  }
}

// Misuse stops the program (ERROR STOP) with a message, and so does exit(), so each case runs in a process of its own.
// The test binary is run again for the purpose, because the solver's global state does not survive a fork. The new
// process would inherit the environment of an MPI launcher and try to join its job, which can hang, so these tests are
// skipped when the binary is started by one; ctest also runs each of them directly.
class FortranInterfaceDeathTest : public ::testing::Test {
protected:
  void SetUp() override {
    for (const char* variable : {"OMPI_COMM_WORLD_SIZE", "PMIX_RANK", "PMI_RANK", "PMI_SIZE"})
      if (std::getenv(variable))
        GTEST_SKIP() << "started by an MPI launcher (" << variable << " is set); run directly instead";
    GTEST_FLAG_SET(death_test_style, "threadsafe");
  }
};
TEST_F(FortranInterfaceDeathTest, exit_with_live_solver) {
  EXPECT_EXIT((test_live_solverf(), std::exit(3)), ::testing::ExitedWithCode(3), "");
}
TEST_F(FortranInterfaceDeathTest, buffer_too_small_full) {
  EXPECT_DEATH(test_buffer_too_small_fullf(), "parameters holds .* but 2 vector");
}
TEST_F(FortranInterfaceDeathTest, buffer_too_small_distributed) {
  EXPECT_DEATH(test_buffer_too_small_distributedf(), "this process's range of each vector");
}
TEST_F(FortranInterfaceDeathTest, problem_distribution_mismatch) {
  EXPECT_DEATH(test_problem_distribution_mismatchf(),
               "solver has distributed buffers, but the problem does not declare");
}
TEST_F(FortranInterfaceDeathTest, q_buffer_too_few_slots) {
  EXPECT_DEATH(aborting_on_exception(test_q_buffer_too_few_slotsf),
               "buffer for the Q vectors has 11 slots, but .* needs at least 12");
}
TEST_F(FortranInterfaceDeathTest, q_buffer_too_few_slots_pcg) {
  EXPECT_DEATH(aborting_on_exception(test_q_buffer_too_few_slots_pcgf),
               "buffer for the Q vectors has 5 slots, but .* needs at least 6");
}
TEST_F(FortranInterfaceDeathTest, q_buffer_too_few_slots_lean) {
  EXPECT_DEATH(aborting_on_exception(test_q_buffer_too_few_slots_leanf),
               "buffer for the Q vectors has 3 slots, but .* needs at least 4");
}
TEST_F(FortranInterfaceDeathTest, q_buffer_wrong_shape) {
  EXPECT_DEATH(test_q_buffer_wrong_shapef(), "q_buffer holds");
}
TEST_F(FortranInterfaceDeathTest, q_buffer_and_mapped) {
  EXPECT_DEATH(test_q_buffer_and_mappedf(), "q_buffer and q_mapped cannot be given together");
}
TEST_F(FortranInterfaceDeathTest, q_buffer_exhausted) {
  EXPECT_DEATH(aborting_on_exception(test_q_buffer_exhaustedf), "all 4 slots of the buffer are in use");
}
#endif
