#pragma once
#include "optimization/utils/matrix_utils.hpp"
#include <vector>
#include <functional>
#include <cmath>

namespace optimization {
namespace gradient_utils {

std::vector<std::vector<double>> regression_gradient_matrix(const std::function<double(const std::vector<double>&)>& f, 
                                                           const std::vector<double>& x, 
                                                           size_t m, 
                                                           const double delta);

std::vector<double> regression_gradient_vector(const std::function<double(const std::vector<double>&)>& f, 
                                               const std::vector<double>& x, 
                                               size_t m, 
                                               const double delta);

std::vector<double> regression_gradient(const std::function<double(const std::vector<double>&)>& f, 
                                       const std::vector<double>& x, 
                                       size_t m, 
                                       const double delta);

} // gradient_utils
} // optimization