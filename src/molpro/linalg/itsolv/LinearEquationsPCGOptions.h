#ifndef LINEARALGEBRA_SRC_MOLPRO_LINALG_ITSOLV_LINEAREQUATIONSPCGOPTIONS_H
#define LINEARALGEBRA_SRC_MOLPRO_LINALG_ITSOLV_LINEAREQUATIONSPCGOPTIONS_H
#include <molpro/linalg/itsolv/Options.h>
#include <molpro/linalg/itsolv/options_map.h>

#include <optional>

namespace molpro::linalg::itsolv {
/*!
 * @brief Allows setting and getting of options for LinearEquationsPCG instance via IterativeSolver base class
 */
struct LinearEquationsPCGOptions : public LinearEquationsOptions {
  LinearEquationsPCGOptions() = default;
  LinearEquationsPCGOptions(const options_map& opt);

  //! Whether the matrix is Hermitian. Only true is supported, as the method requires a Hermitian positive-definite
  //! matrix; setting false is an error. Default: true.
  std::optional<bool> hermiticity;
};

} // namespace molpro::linalg::itsolv

#endif // LINEARALGEBRA_SRC_MOLPRO_LINALG_ITSOLV_LINEAREQUATIONSPCGOPTIONS_H
