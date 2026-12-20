#include "test.h"

#include <Eigen/Eigenvalues>
#include <complex>
#include <deque>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <string>

#include "vector_types.h"
#include <molpro/linalg/itsolv/CastOptions.h>
#include <molpro/linalg/itsolv/LinearEquationsPCG.h>
#include "SolverFactory_value_types.h"
#include <molpro/linalg/itsolv/SolverFactory-implementation.h>
#include <molpro/linalg/itsolv/helper.h>

using molpro::linalg::itsolv::CastOptions;
using molpro::linalg::itsolv::LinearEquations;

class Problem_ : public molpro::linalg::itsolv::Problem<Rvector> {
public:
  Problem_(int n, int nroot = 1) {
    this->n = n;
    matrix.resize(n, n);
    rhs.resize(n, nroot);
    expected_solution.resize(n, nroot);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j)
        matrix(i, j) = i + j + 1;
      matrix(i, i) += 1;
    }
    for (int i = 0; i < nroot; ++i)
      for (int j = 0; j < n; ++j) {
        rhs(j, i) = (i + 1) * (n * (n + 1) / 2 + j * n + 1);
        expected_solution(j, i) = i + 1;
      }
  }
  int n;
  Eigen::MatrixXd matrix;
  Eigen::MatrixXd rhs;
  Eigen::MatrixXd expected_solution;
  void action(const molpro::linalg::itsolv::CVecRef<Rvector>& parameters, const molpro::linalg::itsolv::VecRef<Rvector>& action) const override {
    for (int v = 0; v <parameters.size(); ++v) {
      Eigen::Map<Eigen::VectorXd>(action[v].get().data(), n) =
          matrix * Eigen::Map<const Eigen::VectorXd>(parameters[v].get().data(), n);
//      std::cout << "parameters: " << Eigen::Map<const Eigen::VectorXd>(parameters[v].get().data(), n) << std::endl;
//      std::cout << "action: " << Eigen::Map<const Eigen::VectorXd>(action[v].get().data(), n) << std::endl;
    }
  }
  bool diagonals(Rvector& d) const override {
    for (int i = 0; i < n; ++i)
      d[i] = matrix(i, i);
    return true;
  }

  bool RHS(Rvector& r, unsigned int instance) const override {
    if (instance < rhs.cols()) {
      std::copy(rhs.col(instance).begin(), rhs.col(instance).end(), r.begin());
      return true;
    } else
      return false;
  }
};

#ifndef NOFORTRAN
extern "C" int test_linearequationsf(const double* matrix, const double* rhs, size_t n, size_t np, size_t nroot,
                                     int hermitian, double augmented_hessian, int pcg);
extern "C" int test_linearequationsguessf(const double* matrix, const double* rhs, const double* solution, size_t n,
                                          size_t nroot);
#endif

TEST(LinearEquation, symmetric_system) {

  size_t n_min = 3, n_max = 33;
  double augmented_hessian = 0;
  for (int n = n_min; n <= n_max; n += 3) {
    for (int nroot = 1; nroot <= n && nroot < 14; nroot++) {
      std::cout << "n=" << n << ", nroot=" << nroot << std::endl;
      Problem_ problem(n, nroot);
//      std::cout << "rhs\n" << problem.rhs << std::endl;
//      std::cout << "expected_solution\n" << problem.expected_solution << std::endl;
//      std::cout << "recreated rhs\n" <<  problem.matrix*problem.expected_solution  << std::endl;
      // ASSERT_EQ(  problem.matrix*problem.expected_solution, problem.rhs);
      auto solver = molpro::linalg::itsolv::create_LinearEquations<Rvector, Qvector, Pvector>();
      for (int root = 0; false and root < nroot; ++root) {
        std::vector<double> r(problem.n);
        for (int i = 0; i < problem.n; ++i)
          r[i] = problem.rhs(root, i);
        solver->add_equations(r);
      }
      std::vector<std::vector<double>> parameters(nroot);
      for (auto& v : parameters)
        v.resize(n);
      std::vector<std::vector<double>> actions(nroot);
      for (auto& v : actions)
        v.resize(n);
      solver->set_convergence_threshold(1e-10);
      solver->solve(parameters, actions, problem, true);
      std::vector<int> roots(nroot);
      std::iota(roots.begin(), roots.end(), 0);
      solver->solution(roots, parameters, actions);
      for (int root = 0; root < nroot; ++root) {
//        std::cout << "Solution\n" << Eigen::Map<const Eigen::VectorXd>(parameters[root].data(), n) << std::endl;
        for (int i = 0; i < n; ++i)
          EXPECT_NEAR(parameters[root][i], problem.expected_solution(i, root), 1e-5);
      }
      //            auto options = set_options(solver, mat.rows(), nroot, 0, hermitian, augmented_hessian);
#ifndef NOFORTRAN
      EXPECT_TRUE(test_linearequationsf(problem.matrix.data(), problem.rhs.data(), n, 0, nroot, true, augmented_hessian,
                                        false) != 0);
#endif
    }
  }
}
// With the augmented Hessian the solution x of each equation satisfies (M - lambda) x = rhs, where (y, t) is the lowest
// eigenvector of [[M, -a rhs], [-a rhs^T, 0]] and x = y / (a t)
TEST(LinearEquation, augmented_hessian) {
  const int n = 10, nroot = 2;
  Problem_ problem(n, nroot);
  for (const double a : {0.01, 0.1, 1.0}) {
    auto solver = molpro::linalg::itsolv::create_LinearEquations<Rvector, Qvector, Pvector>(
        "Davidson", "augmented_hessian=" + std::to_string(a));
    solver->set_convergence_threshold(1e-10);
    std::vector<Rvector> parameters(nroot, Rvector(n)), actions(nroot, Rvector(n));
    ASSERT_TRUE(solver->solve(parameters, actions, problem, true)) << "a=" << a;
    std::vector<int> roots(nroot);
    std::iota(roots.begin(), roots.end(), 0);
    solver->solution(roots, parameters, actions);
    for (int root = 0; root < nroot; ++root) {
      Eigen::MatrixXd augmented = Eigen::MatrixXd::Zero(n + 1, n + 1);
      augmented.topLeftCorner(n, n) = problem.matrix;
      augmented.block(0, n, n, 1) = -a * problem.rhs.col(root);
      augmented.block(n, 0, 1, n) = -a * problem.rhs.col(root).transpose();
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(augmented);
      const Eigen::VectorXd lowest = es.eigenvectors().col(0);
      const Eigen::VectorXd expected = lowest.head(n) / (a * lowest(n));
      for (int i = 0; i < n; ++i)
        EXPECT_NEAR(parameters[root][i], expected(i), 1e-6 * expected.norm()) << "a=" << a << ", root=" << root;
    }
  }
}

// Convergence must not depend on the scale of the problem. The residual is measured relative to the right-hand side,
// but multiplying the matrix by a constant divides the preconditioned residual by it, and a short preconditioned
// residual must not be mistaken for a redundant one (issue #640)
TEST(LinearEquation, scale_invariance) {
  const int n = 300, nroot = 2;
  Problem_ problem(n, nroot);
  Eigen::MatrixXd matrix(n, n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j)
      matrix(i, j) = i + j;
    matrix(i, i) = 302 * i + 300;
    for (int k = 0; k < nroot; ++k)
      problem.rhs(i, k) = 1.0 / (i + k + 1);
  }
  std::vector<int> iterations;
  for (const double scale : {1e-6, 1.0, 1e6}) {
    problem.matrix = scale * matrix;
    auto solver = molpro::linalg::itsolv::create_LinearEquations<Rvector, Qvector, Pvector>("Davidson");
    solver->set_convergence_threshold(1e-13);
    std::vector<Rvector> parameters(nroot, Rvector(n)), actions(nroot, Rvector(n));
    EXPECT_TRUE(solver->solve(parameters, actions, problem, true)) << "scale=" << scale;
    iterations.push_back(solver->statistics().iterations);
    std::vector<int> roots(nroot);
    std::iota(roots.begin(), roots.end(), 0);
    solver->solution(roots, parameters, actions);
    for (int root = 0; root < nroot; ++root) {
      const Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(parameters[root].data(), n);
      EXPECT_LT((problem.matrix * x - problem.rhs.col(root)).norm(), 1e-12 * problem.rhs.col(root).norm())
          << "scale=" << scale << ", root=" << root;
    }
  }
  EXPECT_EQ(iterations[0], iterations[1]);
  EXPECT_EQ(iterations[2], iterations[1]);
}

// The value threshold applies to the change in chi_ii = <b_i|x_i> between iterations (issue #85). It adds to the
// residual criterion, so a tight value threshold with a loose residual threshold needs more iterations, and confirms
// that chi has settled.
TEST(LinearEquation, value_threshold) {
  const int n = 300, nroot = 2;
  Problem_ problem(n, nroot);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j)
      problem.matrix(i, j) = i + j;
    problem.matrix(i, i) = 302 * i + 300;
    for (int k = 0; k < nroot; ++k)
      problem.rhs(i, k) = 1.0 / (i + k + 1);
  }
  std::vector<int> iterations;
  for (const double value_threshold : {std::numeric_limits<double>::max(), 1e-8, 1e-12}) {
    auto solver = molpro::linalg::itsolv::create_LinearEquations<Rvector, Qvector, Pvector>("Davidson");
    solver->set_convergence_threshold(1e-3);
    solver->set_convergence_threshold_value(value_threshold);
    std::vector<Rvector> parameters(nroot, Rvector(n)), actions(nroot, Rvector(n));
    EXPECT_TRUE(solver->solve(parameters, actions, problem, true)) << "value threshold " << value_threshold;
    iterations.push_back(solver->statistics().iterations);
    std::vector<int> roots(nroot);
    std::iota(roots.begin(), roots.end(), 0);
    solver->solution(roots, parameters, actions);
    for (int root = 0; root < nroot; ++root) {
      const Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(parameters[root].data(), n);
      const Eigen::VectorXd exact = problem.matrix.partialPivLu().solve(problem.rhs.col(root));
      const double chi_error = std::abs(problem.rhs.col(root).dot(x - exact));
      if (value_threshold < 1)
        EXPECT_LT(chi_error, value_threshold) << "value threshold " << value_threshold << ", root " << root;
    }
  }
  EXPECT_LT(iterations[0], iterations[1]);
  EXPECT_LE(iterations[1], iterations[2]);
}

//! A hermitian, diagonally dominant system in any value type
template <typename scalar>
class HermitianEquations : public molpro::linalg::itsolv::Problem<std::vector<scalar>> {
public:
  using R = std::vector<scalar>;
  static constexpr size_t n = 60;
  size_t nrhs;
  explicit HermitianEquations(size_t nrhs) : nrhs(nrhs) {}
  scalar element(size_t i, size_t j) const {
    if (i == j)
      return scalar(1. + i);
    const double re = 0.1 / (1. + std::abs(double(i) - double(j)));
    if constexpr (molpro::linalg::itsolv::is_complex<scalar>{})
      return scalar(re, i < j ? 0.05 * re : -0.05 * re);
    else
      return scalar(re);
  }

  bool diagonals(R& d) const override {
    for (size_t i = 0; i < n; ++i)
      d[i] = element(i, i);
    return true;
  }

  void action(const molpro::linalg::itsolv::CVecRef<R>& parameters,
              const molpro::linalg::itsolv::VecRef<R>& actions) const override {
    for (size_t k = 0; k < parameters.size(); ++k)
      for (size_t i = 0; i < n; ++i) {
        actions[k].get()[i] = 0;
        for (size_t j = 0; j < n; ++j)
          actions[k].get()[i] += element(i, j) * parameters[k].get()[j];
      }
  }

  bool RHS(R& r, unsigned int instance) const override {
    if (instance >= nrhs)
      return false;
    for (size_t i = 0; i < n; ++i)
      r[i] = scalar(1. / (1. + i + instance));
    return true;
  }
};

template <typename scalar>
class LinearEquations_reset_D : public ::testing::Test {};
using value_types = ::testing::Types<double, std::complex<double>, long double>;
TYPED_TEST_SUITE(LinearEquations_reset_D, value_types);

//! A D-space reset that falls due once all equations have converged leaves the converged subspace alone
TYPED_TEST(LinearEquations_reset_D, not_done_after_convergence) {
  using R = std::vector<TypeParam>;
  for (size_t nrhs = 1; nrhs <= 3; ++nrhs) {
    HermitianEquations<TypeParam> problem(nrhs);
    auto run = [&](const std::string& options) {
      auto solver =
          molpro::linalg::itsolv::create_LinearEquations<R, std::deque<TypeParam>, std::map<size_t, TypeParam>>(
              "Davidson", options);
      solver->set_convergence_threshold(1e-9);
      solver->set_verbosity(0);
      auto params = std::vector<R>(nrhs, R(problem.n));
      for (size_t i = 0; i < nrhs; ++i)
        params[i][i] = 1; // select() of the diagonal guess is not implemented for complex values
      auto actions = params;
      EXPECT_TRUE(solver->solve(params, actions, problem));
      return solver;
    };
    const auto reference = run("max_size_qspace=3");
    ASSERT_GT(reference->dimensions().nD, 0) << "no D space to reset";
    // the reset falls due in the iteration that converges
    const auto iterations = reference->statistics().iterations;
    const auto reset = run("max_size_qspace=3,reset_D=" + std::to_string(iterations));
    EXPECT_EQ(reset->statistics().iterations, iterations) << "nrhs = " << nrhs;
    EXPECT_EQ(reset->statistics().r_creations, reference->statistics().r_creations) << "nrhs = " << nrhs;
    EXPECT_EQ(reset->dimensions().nD, reference->dimensions().nD) << "nrhs = " << nrhs;
  }
}

//! Between an end_iteration() that resets the D space and the next add_vector(), solution() throws without touching its
//! arguments; the next add_vector() takes up the solutions
TYPED_TEST(LinearEquations_reset_D, solution_after_reset) {
  using R = std::vector<TypeParam>;
  using molpro::linalg::itsolv::cwrap;
  using molpro::linalg::itsolv::wrap;
  // a Q space of 3 is too small to keep vectors for the solutions after the reset
  for (size_t nrhs = 2; nrhs <= 3; ++nrhs) {
    HermitianEquations<TypeParam> problem(nrhs);
    R diagonals(problem.n);
    problem.diagonals(diagonals);
    auto solver = molpro::linalg::itsolv::create_LinearEquations<R, std::deque<TypeParam>, std::map<size_t, TypeParam>>(
        "Davidson", "max_size_qspace=3,reset_D=4");
    solver->set_convergence_threshold(1e-9);
    auto rhs = std::vector<R>(nrhs, R(problem.n));
    for (size_t k = 0; k < nrhs; ++k)
      problem.RHS(rhs[k], k);
    solver->add_equations(rhs);
    auto roots = std::vector<int>(nrhs);
    std::iota(roots.begin(), roots.end(), 0);
    auto params = std::vector<R>(nrhs, R(problem.n));
    auto actions = params;
    for (size_t i = 0; i < nrhs; ++i)
      params[i][i] = 1;
    int nreset = 0;
    bool after_reset = false;
    for (int iter = 0, nwork = nrhs; iter < 20 && nwork > 0; ++iter) {
      problem.action(cwrap(params.begin(), params.begin() + nwork), wrap(actions.begin(), actions.begin() + nwork));
      nwork = solver->add_vector(params, actions);
      if (after_reset) {
        // the solutions are the Galerkin solutions in the subspace again
        auto x = std::vector<R>(nrhs, R(problem.n));
        auto residual = x;
        solver->solution(roots, x, residual);
        problem.action(cwrap(x), wrap(residual));
        for (size_t k = 0; k < nrhs; ++k) {
          TypeParam xr = 0, xx = 0;
          for (size_t i = 0; i < problem.n; ++i) {
            residual[k][i] -= rhs[k][i];
            xr += molpro::linalg::conjugate(x[k][i]) * residual[k][i];
            xx += molpro::linalg::conjugate(x[k][i]) * x[k][i];
          }
          EXPECT_NEAR(std::abs(xr / xx), 0, 1e-12) << "nrhs " << nrhs << ", equation " << k;
        }
        after_reset = false;
      }
      const auto nD = solver->dimensions().nD;
      if (nwork > 0)
        problem.precondition(wrap(actions.begin(), actions.begin() + nwork), std::vector<TypeParam>(nwork, 0),
                             diagonals);
      nwork = solver->end_iteration(params, actions);
      if (nD == 0 or solver->dimensions().nD > 0)
        continue;
      ++nreset;
      auto x = std::vector<R>(nrhs, R(problem.n, TypeParam(7)));
      auto residual = x;
      EXPECT_THROW(solver->solution(roots, x, residual), std::logic_error);
      EXPECT_THROW(solver->solution_params(roots, x), std::logic_error);
      EXPECT_EQ(x, std::vector<R>(nrhs, R(problem.n, TypeParam(7))));
      EXPECT_EQ(residual, x);
      after_reset = true;
    }
    EXPECT_GT(nreset, 0) << "nrhs " << nrhs;
  }
}

//! solve() does not end right after an iteration that resets the D space, so that it can return the solutions
TYPED_TEST(LinearEquations_reset_D, solve_ends_after_reset) {
  using R = std::vector<TypeParam>;
  using molpro::linalg::itsolv::cwrap;
  using molpro::linalg::itsolv::wrap;
  for (size_t nrhs = 2; nrhs <= 3; ++nrhs) {
    HermitianEquations<TypeParam> problem(nrhs);
    auto solver = molpro::linalg::itsolv::create_LinearEquations<R, std::deque<TypeParam>, std::map<size_t, TypeParam>>(
        "Davidson", "max_size_qspace=3,reset_D=4");
    solver->set_convergence_threshold(1e-9);
    solver->set_verbosity(0);
    // the reset falls due in the last allowed iteration
    solver->set_max_iter(4);
    auto params = std::vector<R>(nrhs, R(problem.n));
    auto actions = params;
    for (size_t i = 0; i < nrhs; ++i)
      params[i][i] = 1;
    solver->solve(params, actions, problem);
    EXPECT_EQ(solver->statistics().iterations, 5) << "nrhs " << nrhs;
    auto roots = std::vector<int>(nrhs);
    std::iota(roots.begin(), roots.end(), 0);
    auto x = std::vector<R>(nrhs, R(problem.n));
    auto residual = x;
    solver->solution(roots, x, residual);
    problem.action(cwrap(x), wrap(residual));
    for (size_t k = 0; k < nrhs; ++k) {
      TypeParam xr = 0, xx = 0;
      R rhs(problem.n);
      problem.RHS(rhs, k);
      for (size_t i = 0; i < problem.n; ++i) {
        residual[k][i] -= rhs[i];
        xr += molpro::linalg::conjugate(x[k][i]) * residual[k][i];
        xx += molpro::linalg::conjugate(x[k][i]) * x[k][i];
      }
      EXPECT_NEAR(std::abs(xr / xx), 0, 1e-12) << "nrhs " << nrhs << ", equation " << k;
    }
  }
}

//! report() leaves the format of the stream as it was
TEST(LinearEquation, report_keeps_stream_format) {
  using R = std::vector<double>;
  HermitianEquations<double> problem(1);
  auto solver = molpro::linalg::itsolv::create_LinearEquations<R, std::deque<double>, std::map<size_t, double>>();
  solver->set_verbosity(0);
  R parameters(problem.n), actions(problem.n);
  parameters[0] = 1;
  solver->solve(parameters, actions, problem);
  ASSERT_FALSE(solver->errors().empty());
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(3);
  const auto flags = stream.flags();
  solver->report(stream);
  EXPECT_EQ(stream.flags(), flags);
  EXPECT_EQ(stream.precision(), 3);
}

//! The matrix of HermitianEquations with the sign of the given entries of the diagonal reversed, but with the positive
//! diagonal elements provided for the preconditioner, so that the matrix is not positive definite
template <typename scalar>
class IndefiniteEquations : public HermitianEquations<scalar> {
public:
  using R = std::vector<scalar>;
  IndefiniteEquations(size_t nrhs, bool negate_all) : HermitianEquations<scalar>(nrhs), negate_all(negate_all) {}
  bool negate_all;
  bool diagonals(R& d) const override { return HermitianEquations<scalar>::diagonals(d); }
  void action(const molpro::linalg::itsolv::CVecRef<R>& parameters,
              const molpro::linalg::itsolv::VecRef<R>& actions) const override {
    HermitianEquations<scalar>::action(parameters, actions);
    for (size_t k = 0; k < parameters.size(); ++k)
      for (size_t i = 0; i < this->n; ++i)
        if (negate_all or i % 2 == 0)
          actions[k].get()[i] -= scalar(2) * this->element(i, i) * parameters[k].get()[i];
  }
};

template <typename scalar>
class LinearEquationsPCG : public ::testing::Test {
public:
  using R = std::vector<scalar>;
  using Q = std::deque<scalar>;
  using P = std::map<size_t, scalar>;
  static auto create(const std::string& options = "") {
    return molpro::linalg::itsolv::create_LinearEquations<R, Q, P>("PCG", options);
  }
  //! The relative residual norm and the length of the solution of equation k
  static double relative_residual(const HermitianEquations<scalar>& problem, const R& x, size_t k) {
    using molpro::linalg::itsolv::cwrap;
    using molpro::linalg::itsolv::wrap;
    R rhs(problem.n);
    problem.RHS(rhs, k);
    const auto xs = std::vector<R>{x};
    auto axs = std::vector<R>(1, R(problem.n));
    problem.action(cwrap(xs), wrap(axs));
    const auto& ax = axs[0];
    double r2 = 0, b2 = 0;
    for (size_t i = 0; i < problem.n; ++i) {
      r2 += std::norm(ax[i] - rhs[i]);
      b2 += std::norm(rhs[i]);
    }
    return std::sqrt(r2 / b2);
  }
};
TYPED_TEST_SUITE(LinearEquationsPCG, value_types);

//! For a single equation, in exact arithmetic PCG takes the iterates of Davidson without a limit on its subspace
TYPED_TEST(LinearEquationsPCG, solves_like_unlimited_Davidson) {
  using R = std::vector<TypeParam>;
  for (size_t nrhs = 1; nrhs <= 3; ++nrhs) {
    HermitianEquations<TypeParam> problem(nrhs);
    auto run = [&](const std::string& method) {
      auto solver =
          molpro::linalg::itsolv::create_LinearEquations<R, std::deque<TypeParam>, std::map<size_t, TypeParam>>(method);
      solver->set_convergence_threshold(1e-9);
      solver->set_verbosity(0);
      auto params = std::vector<R>(nrhs, R(problem.n));
      for (size_t i = 0; i < nrhs; ++i)
        params[i][i] = 1;
      auto actions = params;
      EXPECT_TRUE(solver->solve(params, actions, problem)) << method;
      auto roots = std::vector<int>(nrhs);
      std::iota(roots.begin(), roots.end(), 0);
      solver->solution(roots, params, actions);
      return std::make_tuple(std::move(solver), params, actions);
    };
    const auto [pcg, x_pcg, g_pcg] = run("PCG");
    const auto [davidson, x_davidson, g_davidson] = run("Davidson");
    // Davidson shares its subspace between equations, so it can need fewer iterations for several
    if (nrhs == 1)
      EXPECT_NEAR(pcg->statistics().iterations, davidson->statistics().iterations, 1);
    for (size_t k = 0; k < nrhs; ++k) {
      EXPECT_LT(TestFixture::relative_residual(problem, x_pcg[k], k), 1e-8) << "nrhs " << nrhs << ", equation " << k;
      // the residual returned is A x - b divided by the norm of b
      double g2 = 0;
      for (const auto& gi : g_pcg[k])
        g2 += std::norm(gi);
      EXPECT_NEAR(std::sqrt(g2), pcg->errors()[k], 1e-12);
      for (size_t i = 0; i < problem.n; ++i)
        EXPECT_NEAR(std::abs(x_pcg[k][i] - x_davidson[k][i]), 0, 1e-7);
    }
    // only the solution, residual and search direction are kept
    EXPECT_EQ(pcg->dimensions().nX(), 0);
    // the right-hand sides are released once the iterations have started
    EXPECT_EQ(pcg->rhs().size(), 0);
  }
}

//! Without diagonals(), solve() lets PCG keep its search directions in the parameters, which gives the same solutions,
//! also when there are fewer buffers than equations, so that equations enter the working set later
TYPED_TEST(LinearEquationsPCG, search_directions_in_parameters) {
  using R = std::vector<TypeParam>;
  using PCG = molpro::linalg::itsolv::LinearEquationsPCG<R, std::deque<TypeParam>, std::map<size_t, TypeParam>>;
  //! the same equations and preconditioner, but without diagonals()
  struct NoDiagonals : HermitianEquations<TypeParam> {
    using HermitianEquations<TypeParam>::HermitianEquations;
    bool diagonals(R&) const override { return false; }
    void precondition(const molpro::linalg::itsolv::VecRef<R>& residual, const std::vector<TypeParam>&) const override {
      for (auto& r : residual)
        for (size_t i = 0; i < this->n; ++i)
          r.get()[i] /= this->element(i, i) + TypeParam(1e-15);
    }
  };
  const size_t nrhs = 3;
  for (const size_t nbuffer : {nrhs, size_t(2), size_t(1)}) {
    auto solve = [&](const auto& problem) {
      auto solver = TestFixture::create("convergence_threshold=1e-9,verbosity=0");
      auto params = std::vector<R>(nbuffer, R(problem.n));
      for (size_t i = 0; i < nbuffer; ++i)
        params[i][i] = 1;
      auto actions = params;
      EXPECT_TRUE(solver->solve(params, actions, problem));
      auto x = std::vector<R>(nrhs, R(problem.n));
      auto residual = x;
      solver->solution({0, 1, 2}, x, residual);
      return std::make_pair(std::move(solver), x);
    };
    const auto [with_diagonals, x_diagonals] = solve(HermitianEquations<TypeParam>(nrhs));
    const auto [without_diagonals, x_lean] = solve(NoDiagonals(nrhs));
    const auto classic = dynamic_cast<PCG*>(with_diagonals.get());
    const auto lean = dynamic_cast<PCG*>(without_diagonals.get());
    ASSERT_TRUE(classic && lean);
    EXPECT_FALSE(classic->search_directions_in_parameters());
    EXPECT_TRUE(lean->search_directions_in_parameters());
    // equations that leave the working set before they have converged restart, which can cost iterations
    if (nbuffer == nrhs)
      EXPECT_EQ(lean->statistics().iterations, classic->statistics().iterations);
    for (size_t k = 0; k < nrhs; ++k) {
      EXPECT_LT(TestFixture::relative_residual(HermitianEquations<TypeParam>(nrhs), x_lean[k], k), 1e-8)
          << "buffers " << nbuffer << ", equation " << k;
      for (size_t i = 0; i < x_lean[k].size(); ++i)
        EXPECT_NEAR(std::abs(x_lean[k][i] - x_diagonals[k][i]), 0, 1e-7);
    }
  }
}

//! The storage of the search directions cannot be changed once the iterations have started
TYPED_TEST(LinearEquationsPCG, search_directions_in_parameters_fixed_after_start) {
  using R = std::vector<TypeParam>;
  using PCG = molpro::linalg::itsolv::LinearEquationsPCG<R, std::deque<TypeParam>, std::map<size_t, TypeParam>>;
  HermitianEquations<TypeParam> problem(1);
  auto solver = TestFixture::create("verbosity=0");
  auto* pcg = dynamic_cast<PCG*>(solver.get());
  ASSERT_TRUE(pcg);
  pcg->set_search_directions_in_parameters(true);
  auto params = std::vector<R>(1, R(problem.n));
  params[0][0] = 1;
  auto actions = params;
  solver->solve(params, actions, problem);
  EXPECT_THROW(pcg->set_search_directions_in_parameters(false), std::logic_error);
}

//! Equations for which no initial guess is given start from zero, and an exact initial guess converges at once
TYPED_TEST(LinearEquationsPCG, initial_guess) {
  using R = std::vector<TypeParam>;
  using molpro::linalg::itsolv::cwrap;
  using molpro::linalg::itsolv::wrap;
  const size_t nrhs = 3;
  HermitianEquations<TypeParam> problem(nrhs);
  // fewer buffers than equations
  auto solver = TestFixture::create("convergence_threshold=1e-9,verbosity=0");
  auto params = std::vector<R>(2, R(problem.n));
  params[0][0] = 1;
  params[1][1] = 1;
  auto actions = params;
  EXPECT_TRUE(solver->solve(params, actions, problem));
  auto roots = std::vector<int>{0, 1, 2};
  auto x = std::vector<R>(nrhs, R(problem.n));
  auto residual = x;
  solver->solution(roots, x, residual);
  for (size_t k = 0; k < nrhs; ++k)
    EXPECT_LT(TestFixture::relative_residual(problem, x[k], k), 1e-8) << "equation " << k;
  // starting from the solution
  auto solver2 = TestFixture::create("convergence_threshold=1e-6,verbosity=0");
  auto params2 = std::vector<R>(x.begin(), x.begin() + 1);
  auto actions2 = params2;
  HermitianEquations<TypeParam> problem1(1);
  EXPECT_TRUE(solver2->solve(params2, actions2, problem1));
  EXPECT_EQ(solver2->statistics().iterations, 1);
}

//! A matrix, or preconditioner, that is not positive definite is reported
TYPED_TEST(LinearEquationsPCG, not_positive_definite) {
  using R = std::vector<TypeParam>;
  for (const bool negate_all : {true, false}) {
    // positive diagonals for the preconditioner
    IndefiniteEquations<TypeParam> problem(1, negate_all);
    auto solver = TestFixture::create("convergence_threshold=1e-9,verbosity=0");
    auto params = std::vector<R>(1, R(problem.n));
    params[0][0] = 1;
    auto actions = params;
    try {
      solver->solve(params, actions, problem);
      FAIL() << "no exception, negate_all = " << negate_all;
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("not positive definite"), std::string::npos) << e.what();
    }
  }
  // a preconditioner that is not positive definite
  struct NegativePreconditioner : HermitianEquations<TypeParam> {
    using HermitianEquations<TypeParam>::HermitianEquations;
    bool diagonals(R& d) const override {
      HermitianEquations<TypeParam>::diagonals(d);
      for (auto& x : d)
        x = -x;
      return true;
    }
  } problem(1);
  auto solver = TestFixture::create("verbosity=0");
  auto params = std::vector<R>(1, R(problem.n));
  params[0][0] = 1;
  auto actions = params;
  EXPECT_THROW(solver->solve(params, actions, problem), std::runtime_error);
}

TEST(LinearEquationsPCGOptions, factory_and_options) {
  using R = std::vector<double>;
  using S = molpro::linalg::itsolv::LinearEquations<R, std::deque<double>, std::map<size_t, double>>;
  auto solver = molpro::linalg::itsolv::create_LinearEquations<R, std::deque<double>, std::map<size_t, double>>(
      "PCG", "convergence_threshold=1e-3,max_iter=7,hermiticity=true");
  auto options = std::dynamic_pointer_cast<molpro::linalg::itsolv::LinearEquationsPCGOptions>(solver->get_options());
  ASSERT_TRUE(options);
  EXPECT_EQ(options->convergence_threshold.value(), 1e-3);
  EXPECT_EQ(options->max_iter.value(), 7);
  EXPECT_TRUE(solver->get_hermiticity());
  EXPECT_THROW((molpro::linalg::itsolv::create_LinearEquations<R, std::deque<double>, std::map<size_t, double>>(
                   "PCG", "hermiticity=false")),
               std::invalid_argument);
  EXPECT_THROW((molpro::linalg::itsolv::create_LinearEquations<R, std::deque<double>, std::map<size_t, double>>(
                   "PCG", "max_p=4")),
               std::invalid_argument);
  EXPECT_THROW(solver->set_hermiticity(false), std::invalid_argument);
  EXPECT_THROW(solver->set_metric(molpro::linalg::itsolv::MetricKind::HermitianPositiveDefinite),
               std::invalid_argument);
  (void)sizeof(S);
}

#ifndef NOFORTRAN
//! The Fortran interface solves linear equations with the conjugate-gradient method, selected by its algorithm argument
TEST(LinearEquationsPCG, fortran_interface) {
  for (const int n : {3, 12, 30}) {
    for (const int nroot : {1, 3}) {
      Eigen::MatrixXd matrix(n, n);
      Eigen::MatrixXd rhs(n, nroot);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
          matrix(i, j) = i == j ? 1. + i : 0.1 / (1. + std::abs(i - j));
        for (int k = 0; k < nroot; ++k)
          rhs(i, k) = 1. / (1. + i + k);
      }
      EXPECT_TRUE(test_linearequationsf(matrix.data(), rhs.data(), n, 0, nroot, true, 0.0, true) != 0)
          << "n=" << n << ", nroot=" << nroot;
    }
  }
}

//! Solve_Linear_Equations uses the initial guess it is given, instead of overwriting it with a right-hand side
TEST(LinearEquations, fortran_initial_guess) {
  for (const int n : {12, 30}) {
    for (const int nroot : {1, 3}) {
      Eigen::MatrixXd matrix(n, n);
      Eigen::MatrixXd rhs(n, nroot);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
          matrix(i, j) = i == j ? 1. + i : 0.1 / (1. + std::abs(i - j));
        for (int k = 0; k < nroot; ++k)
          rhs(i, k) = 1. / (1. + i + k);
      }
      const Eigen::MatrixXd solution = matrix.partialPivLu().solve(rhs);
      EXPECT_TRUE(test_linearequationsguessf(matrix.data(), rhs.data(), solution.data(), n, nroot) != 0)
          << "n=" << n << ", nroot=" << nroot;
    }
  }
}
#endif
