#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "SolverFactory_value_types.h"
#include "vector_types.h"
#include <molpro/linalg/array/DistrArraySpan.h>
#include <molpro/linalg/itsolv/LinearEigensystemDavidson.h>
#include <molpro/mpi.h>

#include <complex>
#include <deque>
#include <map>
#include <vector>

namespace {
using ::testing::ElementsAre;
using ::testing::IsEmpty;

//! MPI is initialised by the tests that need it, and finalised once, after all tests have run
class SuggestPMPIEnvironment : public ::testing::Environment {
public:
  void TearDown() override {
#ifdef HAVE_MPI_H
    int initialized, finalized;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized and not finalized)
      molpro::mpi::finalize();
#endif
  }
};
[[maybe_unused]] auto* const suggestp_mpi_environment = ::testing::AddGlobalTestEnvironment(new SuggestPMPIEnvironment);

/*!
 * @brief The axes a residual would suggest, ranked by |r_p|^2, the quantity the residual-residual handler's
 * select_max_dot computes. Computed here independently of the handler, so that a bug in the merge shows up as a
 * wrong expectation rather than as a match.
 */
template <typename scalar>
std::vector<size_t> expected_order(const std::vector<std::vector<scalar>>& residual, size_t max_number,
                                   typename std::vector<scalar>::value_type threshold) {
  using abs_t = decltype(molpro::linalg::real_part(scalar{} * scalar{}));
  const size_t naxes = residual.empty() ? 0 : residual[0].size();
  std::vector<abs_t> best(naxes, 0);
  for (const auto& r : residual)
    for (size_t p = 0; p < naxes; ++p) {
      const abs_t score = std::abs(r[p] * r[p]);
      if (score > best[p])
        best[p] = score;
    }
  std::vector<size_t> order(naxes);
  for (size_t i = 0; i < naxes; ++i)
    order[i] = i;
  std::partial_sort(order.begin(), order.begin() + std::min(max_number, naxes), order.end(),
                    [&best](size_t a, size_t b) { return best[a] > best[b]; });
  std::vector<size_t> result;
  for (size_t i = 0; i < std::min(max_number, naxes); ++i)
    if (best[order[i]] > 0 && best[order[i]] >= threshold)
      result.push_back(order[i]);
  return result;
}

} // namespace

//! The suggestion ranks axes by the squared residual, caps at max_number, and drops axes at or below the threshold
TEST(SuggestP, ranks_by_squared_residual) {
  molpro::mpi::init();
  using namespace molpro::linalg::itsolv;
  auto solver = create_LinearEigensystem<Rvector, Qvector, Pvector>("Davidson", "n_roots=1");
  const std::vector<std::vector<double>> residual = {{1, 9, 4, 0, 16, 25}};
  const auto suggestion = solver->suggest_p(cwrap(residual), cwrap(residual), 3, 0);
  EXPECT_THAT(suggestion, ElementsAre(5, 4, 1));
}

//! An axis whose residual is zero is never suggested, whatever the threshold; with a threshold above zero, so is an
//! axis whose squared residual is below it
TEST(SuggestP, threshold_and_zero_residual) {
  molpro::mpi::init();
  using namespace molpro::linalg::itsolv;
  auto solver = create_LinearEigensystem<Rvector, Qvector, Pvector>("Davidson", "n_roots=1");
  const std::vector<std::vector<double>> residual = {{0.1, 0, 5, 0}};
  EXPECT_THAT(solver->suggest_p(cwrap(residual), cwrap(residual), 4, 0), ElementsAre(2, 0));
  EXPECT_THAT(solver->suggest_p(cwrap(residual), cwrap(residual), 4, 1), ElementsAre(2));
}

//! The residual-residual handler's select_max_dot, which suggest_p ranks by, works on a distributed
//! array and gives the same axes as on the equivalent std::vector: the distributed path combines the
//! per-process selections, so it does not need the whole array on one process the way operator[] would
TEST(SuggestP, distributed_array_handler) {
  molpro::mpi::init();
  using molpro::linalg::array::ArrayHandlerDistr;
  using molpro::linalg::array::DistrArraySpan;
  using molpro::linalg::array::Span;
  const std::vector<double> data{1, 9, 4, 0, 16, 25};
  std::vector<double> buffer{data};
  DistrArraySpan distributed(data.size(), Span<double>(buffer.data(), buffer.size()));
  ArrayHandlerDistr<DistrArraySpan, DistrArraySpan> handler{};
  const auto selection = handler.select_max_dot(3, distributed, distributed);
  std::vector<size_t> axes;
  for (const auto& [index, score] : selection)
    axes.push_back(index);
  std::sort(axes.begin(), axes.end(), [&selection](size_t a, size_t b) { return selection.at(a) > selection.at(b); });
  EXPECT_THAT(axes, ElementsAre(5, 4, 1));
}

//! For complex values the score is |r_p|^2, so the suggestion is the same as for the absolute values of a real
//! residual with the same magnitudes
TEST(SuggestP, complex_values) {
  molpro::mpi::init();
  using namespace molpro::linalg::itsolv;
  using C = std::complex<double>;
  auto solver = create_LinearEigensystem<std::vector<C>, std::deque<C>, std::map<size_t, C>>("Davidson", "n_roots=1");
  const std::vector<std::vector<C>> residual = {{C{1, 0}, C{0, 3}, C{2, 0}, C{0, 0}, C{4, 3}, C{6, 0}}};
  const auto suggestion = solver->suggest_p(cwrap(residual), cwrap(residual), 3, 0);
  EXPECT_THAT(suggestion, ElementsAre(5, 4, 1));
}
