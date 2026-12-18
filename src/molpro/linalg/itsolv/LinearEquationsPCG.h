#ifndef LINEARALGEBRA_SRC_MOLPRO_LINALG_ITSOLV_LINEAREQUATIONSPCG_H
#define LINEARALGEBRA_SRC_MOLPRO_LINALG_ITSOLV_LINEAREQUATIONSPCG_H
#include <molpro/linalg/itsolv/CastOptions.h>
#include <molpro/linalg/itsolv/IterativeSolverTemplate.h>
#include <molpro/linalg/itsolv/subspace/SubspaceSolverLinEig.h>
#include <molpro/linalg/itsolv/subspace/XSpace.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace molpro::linalg::itsolv {
/*!
 * @brief Solves a system of linear equations, A x = b, with the preconditioned conjugate-gradient method
 *
 * The matrix A must be Hermitian and positive definite, as must the preconditioner, which is that of the Problem,
 * i.e. by default division by the diagonal elements of A. Unlike LinearEquationsDavidson, which keeps all its vectors,
 * only the solution, residual and search direction of each equation are stored, so memory use does not grow with the
 * number of iterations. The right-hand sides are kept only until the first call of add_vector(), which turns them into
 * the initial residuals, so that at most three Q vectors per equation exist at any time. For a single equation and a
 * zero initial guess, in exact arithmetic the iterates are those of LinearEquationsDavidson without any limit on its
 * subspace. With a non-zero guess, LinearEquationsDavidson also keeps the guess in its subspace and scales it freely,
 * which can save an iteration or two. Several equations are solved independently of each other, in the same iterations,
 * whereas LinearEquationsDavidson shares its subspace between them, which can save more.
 *
 * The first parameters given to the solver are the initial guesses of the solutions; equations for which none are
 * given start from zero. The residual is scaled down by the norm of the right-hand side, as in LinearEquationsDavidson.
 *
 * A P space, a metric, and an augmented Hessian are not supported. The solver throws std::runtime_error if it detects
 * that the matrix or the preconditioner is not positive definite, which it can do only through a search direction of
 * non-positive curvature, \f$\langle p|A|p\rangle\le0\f$, or a residual with
 * \f$\langle r|M^{-1}|r\rangle\le0\f$; a non-Hermitian matrix is not otherwise detected.
 */
template <class R, class Q = R, class P = std::map<size_t, typename R::value_type>>
class LinearEquationsPCG : public IterativeSolverTemplate<LinearEquations, R, Q, P> {
public:
  using SolverTemplate = IterativeSolverTemplate<LinearEquations, R, Q, P>;
  using SolverTemplate::add_vector;
  using SolverTemplate::report;
  using typename SolverTemplate::value_type;
  using typename SolverTemplate::value_type_abs;

  explicit LinearEquationsPCG(const std::shared_ptr<ArrayHandlers<R, Q, P>>& handlers,
                              const std::shared_ptr<Logger>& logger_ = std::make_shared<Logger>())
      : SolverTemplate(std::make_shared<subspace::XSpace<R, Q, P>>(handlers, logger_),
                       std::static_pointer_cast<subspace::ISubspaceSolver<R, Q, P>>(
                           std::make_shared<subspace::SubspaceSolverLinEig<R, Q, P>>(logger_)),
                       handlers, std::make_shared<Statistics>(), logger_) {}

  bool nonlinear() const override { return false; }

  void add_equations(const CVecRef<R>& rhs) override {
    if (!m_x.empty())
      throw std::logic_error("LinearEquationsPCG: equations cannot be added once the iterations have started");
    for (const auto& b : rhs) {
      m_rhs.emplace_back(this->m_handlers->qr().copy(b.get()));
      m_rhs_norm.push_back(util::norm(this->m_handlers->rr(), b.get()));
    }
    this->set_n_roots(m_rhs.size());
  }
  void add_equations(const R& rhs) override { add_equations(cwrap_arg(rhs)); }
  void add_equations(const std::vector<R>& rhs) override { add_equations(cwrap(rhs)); }

  //! The right-hand sides, which are released by the first call of add_vector(), after which there are none
  CVecRef<Q> rhs() const override { return cwrap(m_rhs); }

  //! Only the Hermitian case is supported
  void set_hermiticity(bool hermitian) override {
    if (!hermitian)
      throw std::invalid_argument("LinearEquationsPCG requires a Hermitian positive-definite matrix");
  }
  bool get_hermiticity() const override { return true; }

  //! The P space is not supported, so the maximum size has to remain zero
  void set_max_p(int n) override {
    if (n != 0)
      throw std::invalid_argument("LinearEquationsPCG does not support a P space");
  }

  size_t add_p(const CVecRef<P>&, const array::Span<value_type>&, const VecRef<R>&, const VecRef<R>&,
               typename SolverTemplate::fapply_on_p_type) override {
    throw std::logic_error("LinearEquationsPCG does not support a P space");
  }

  /*!
   * @brief Takes the parameters and actions of the vectors that were returned for the working set, and updates the
   * solutions and residuals
   *
   * The first call takes initial guesses and the actions of A on them. Every further call takes the search directions
   * returned by end_iteration() and the actions of A on them. On exit, actions holds the residuals of the working
   * set, which are to be preconditioned before they are given to end_iteration(); parameters is undefined.
   *
   * @return the size of the new working set
   */
  int add_vector(const VecRef<R>& parameters, const VecRef<R>& actions) override {
    auto prof = this->profiler()->push("itsolv::add_vector");
    const auto nW = this->n_added_vectors(parameters);
    if (actions.size() < nW)
      throw std::invalid_argument("LinearEquationsPCG::add_vector(): fewer actions than parameters");
    if (m_x.empty())
      initialise(parameters, actions, nW);
    else
      step(actions, nW);
    auto& handlers = *this->m_handlers;
    this->m_working_set = detail::select_working_set(std::min(parameters.size(), actions.size()), this->m_errors,
                                                     this->m_convergence_threshold, this->m_value_errors,
                                                     this->m_convergence_threshold_value);
    for (size_t i = 0; i < this->m_working_set.size(); ++i)
      handlers.rq().copy(actions[i], m_g[this->m_working_set[i]]);
    this->m_stats->r_creations += nW;
    read_handler_counts(this->m_stats, this->m_handlers);
    this->m_end_iteration_needed = true;
    return this->m_working_set.size();
  }

  /*!
   * @brief Proposes the next search directions of the working set from its preconditioned residuals
   * @param parameters receives the search directions, for which the actions of A are to be calculated
   * @param action the preconditioned residuals of the working set
   * @return the size of the working set
   */
  size_t end_iteration(const VecRef<R>& parameters, const VecRef<R>& action) override {
    auto prof = this->profiler()->push("itsolv::end_iteration");
    auto& handlers = *this->m_handlers;
    const auto& working_set = this->m_working_set;
    if (action.size() < working_set.size() || parameters.size() < working_set.size())
      throw std::invalid_argument("LinearEquationsPCG::end_iteration(): fewer vectors than in the working set");
    // checked before anything changes
    auto rz = std::vector<value_type_abs>(working_set.size());
    for (size_t i = 0; i < working_set.size(); ++i) {
      rz[i] = real_part(handlers.qr().dot(m_g[working_set[i]], action[i]));
      if (!(rz[i] > 0))
        throw std::runtime_error("LinearEquationsPCG: the preconditioner is not positive definite, <r|M^-1|r> = " +
                                 std::to_string(rz[i]) + " for equation " + std::to_string(working_set[i]) +
                                 "; the preconditioned residual must keep the sign of the residual");
    }
    for (size_t i = 0; i < working_set.size(); ++i) {
      const auto root = working_set[i];
      if (m_p[root]) {
        handlers.qq().scal(rz[i] / m_rz[root], *m_p[root]);
        handlers.qr().axpy(1, action[i], *m_p[root]);
      } else
        m_p[root].emplace(handlers.qr().copy(action[i]));
      m_rz[root] = rz[i];
      handlers.rq().copy(parameters[i], *m_p[root]);
    }
    this->m_stats->iterations++;
    read_handler_counts(this->m_stats, this->m_handlers);
    this->m_end_iteration_needed = false;
    return working_set.size();
  }
  size_t end_iteration(std::vector<R>& parameters, std::vector<R>& action) override {
    return end_iteration(wrap(parameters), wrap(action));
  }
  size_t end_iteration(R& parameters, R& actions) override {
    return end_iteration(wrap_arg(parameters), wrap_arg(actions));
  }

  void solution(const std::vector<int>& roots, const VecRef<R>& parameters, const VecRef<R>& residual) override {
    check_solutions(roots, parameters.size());
    if (residual.size() < roots.size())
      throw std::runtime_error("asking for more roots than residuals");
    auto& handlers = *this->m_handlers;
    for (size_t i = 0; i < roots.size(); ++i) {
      const auto root = roots[i];
      handlers.rq().copy(parameters[i], m_x[root]);
      handlers.rq().copy(residual[i], m_g[root]);
      if (m_rhs_norm[root] != 0)
        handlers.rr().scal(value_type(1 / m_rhs_norm[root]), residual[i]);
    }
  }
  void solution_params(const std::vector<int>& roots, const VecRef<R>& parameters) override {
    check_solutions(roots, parameters.size());
    for (size_t i = 0; i < roots.size(); ++i)
      this->m_handlers->rq().copy(parameters[i], m_x[roots[i]]);
  }
  using SolverTemplate::solution;
  using SolverTemplate::solution_params;

  void set_options(const Options& options) override {
    const auto& opt = CastOptions::LinearEquationsPCG(options);
    SolverTemplate::set_options(options);
    if (opt.hermiticity)
      set_hermiticity(opt.hermiticity.value());
  }

  std::shared_ptr<Options> get_options() const override {
    auto opt = std::make_shared<LinearEquationsPCGOptions>();
    opt->copy(*SolverTemplate::get_options());
    opt->hermiticity = true;
    return opt;
  }

  void report(std::ostream& cout, bool endl = true) const override {
    const util::StreamFormatGuard format_guard(cout);
    SolverTemplate::report(cout, false);
    cout << ", errors " << std::scientific;
    const auto& err = this->m_errors;
    std::copy(begin(err), end(err), std::ostream_iterator<value_type_abs>(cout, ", "));
    if (endl)
      cout << std::endl;
  }

protected:
  //! Adds the right-hand sides provided by problem
  void prepare_solve(const Problem<R>& problem, const VecRef<R>& actions) override {
    R& vector = actions[0];
    for (unsigned int instance = 0; problem.RHS(vector, instance); ++instance)
      add_equations(vector);
  }

  // the residual is returned by add_vector() and solution()
  void construct_residual(const std::vector<int>&, const CVecRef<R>&, const VecRef<R>&,
                          const detail::MetricSolutions<R, Q>&) override {}

private:
  //! Sets the solutions and residuals from the initial guesses, and zero for equations without one
  void initialise(const VecRef<R>& parameters, const VecRef<R>& actions, const size_t nW) {
    auto& handlers = *this->m_handlers;
    const auto nroots = m_rhs.size();
    // the working set is all equations, so that the parameters belong to the first ones
    for (size_t root = 0; root < nroots; ++root) {
      if (root < nW) {
        m_x.emplace_back(handlers.qr().copy(parameters[root]));
        m_g.emplace_back(handlers.qr().copy(actions[root]));
        handlers.qq().axpy(-1, m_rhs[root], m_g.back());
      } else {
        m_x.emplace_back(handlers.qq().copy(m_rhs[root]));
        handlers.qq().fill(0, m_x.back());
        m_g.emplace_back(handlers.qq().copy(m_rhs[root]));
        handlers.qq().scal(-1, m_g.back());
      }
    }
    m_p.resize(nroots);
    m_rz.assign(nroots, 0);
    m_rhs.clear(); // only the norms are needed from here on
    this->m_stats->q_creations += 2 * nroots;
    this->m_errors.assign(nroots, 0);
    for (size_t root = 0; root < nroots; ++root)
      update_error(root);
  }

  //! Moves the solutions and residuals of the working set along their search directions
  void step(const VecRef<R>& actions, const size_t nW) {
    auto& handlers = *this->m_handlers;
    const auto& working_set = this->m_working_set;
    // checked before anything changes
    auto curvature = std::vector<value_type_abs>(nW);
    for (size_t i = 0; i < nW; ++i) {
      const auto root = working_set[i];
      if (!m_p[root])
        throw std::logic_error("LinearEquationsPCG::add_vector(): no search direction was given out for equation " +
                               std::to_string(root));
      curvature[i] = real_part(handlers.qr().dot(*m_p[root], actions[i]));
      if (!(curvature[i] > 0))
        throw std::runtime_error("LinearEquationsPCG: the matrix is not positive definite, <p|A|p> = " +
                                 std::to_string(curvature[i]) + " for equation " + std::to_string(root));
    }
    for (size_t i = 0; i < nW; ++i) {
      const auto root = working_set[i];
      const auto alpha = value_type(m_rz[root] / curvature[i]);
      handlers.qq().axpy(-alpha, *m_p[root], m_x[root]);
      handlers.qr().axpy(-alpha, actions[i], m_g[root]);
      update_error(root);
    }
  }

  //! Sets the error of an equation, the norm of its residual scaled by that of its right-hand side
  void update_error(const size_t root) {
    auto error = std::sqrt(std::abs(this->m_handlers->qq().dot(m_g[root], m_g[root])));
    if (m_rhs_norm[root] != 0)
      error /= m_rhs_norm[root];
    this->m_errors[root] = error;
  }

  void check_solutions(const std::vector<int>& roots, const size_t nparams) const {
    if (m_x.empty())
      throw std::logic_error("LinearEquationsPCG: no solutions before the first call of add_vector()");
    if (roots.size() > nparams)
      throw std::runtime_error("asking for more roots than parameters");
    if (!roots.empty() && size_t(*std::max_element(roots.begin(), roots.end())) >= m_x.size())
      throw std::runtime_error("asking for more roots than there are solutions");
  }

  std::vector<Q> m_rhs;                   //!< right-hand sides, until the first add_vector()
  std::vector<value_type_abs> m_rhs_norm; //!< their norms
  std::vector<Q> m_x;                     //!< current solutions
  std::vector<Q> m_g;                     //!< current residuals, A x - b, not scaled
  std::vector<std::optional<Q>> m_p;      //!< current search directions, once given out
  std::vector<value_type_abs> m_rz;       //!< <g|M^-1 g> belonging to the search directions
};

} // namespace molpro::linalg::itsolv
#endif // LINEARALGEBRA_SRC_MOLPRO_LINALG_ITSOLV_LINEAREQUATIONSPCG_H
