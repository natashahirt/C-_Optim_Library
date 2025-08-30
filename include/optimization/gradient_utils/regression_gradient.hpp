#pragma once
#include <functional>
#include <random>
#include <vector>
#include <cmath>

namespace optimization {
namespace gradient_utils {

std::vector<std::vector<double>>  regression_gradient(std::function<double(std::vector<double>)> f, std::vector<double> x, size_t m, const double delta);

}
}