#pragma once
#include <vector>
#include <numeric>
#include <functional>

namespace optimization {
namespace gradient_utils {

enum class SPGAMethod { Auto = 0, Average, LinearSolve };

// simultaneous perturbation stochastic gradient approximation
// an unbiased monte carlo estimator of the gradient of f(x)
std::vector<double> simultaneous_perturbation_gradient(const std::function<double(const std::vector<double>&)>& f,
                                                    const std::vector<double>& x,
                                                    size_t m,
                                                    const double delta,
                                                    SPGAMethod method = SPGAMethod::LinearSolve);

} // gradient_utils
} // optimization