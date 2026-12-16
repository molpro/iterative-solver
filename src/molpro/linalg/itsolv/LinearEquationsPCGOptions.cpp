#include "LinearEquationsPCGOptions.h"
#include "util.h"

namespace molpro::linalg::itsolv {

LinearEquationsPCGOptions::LinearEquationsPCGOptions(const options_map& opt) : LinearEquationsOptions(opt) {
  auto facet = util::StringFacet{};
  auto opt_upper = util::capitalize_keys(opt, facet);
  if (auto key = facet.toupper("hermiticity"); opt_upper.count(key))
    hermiticity = facet.tobool(opt_upper.at(key));
}

} // namespace molpro::linalg::itsolv
