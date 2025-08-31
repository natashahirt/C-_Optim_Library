#include "optimization/test_functions/test_functions.hpp"

namespace optimization {
namespace test_functions {

double sum_of_squares(const std::vector<double>& x) {
    double sum = 0.0;
    for (double val : x) {
        sum += val * val;
    }
    return sum;
}

double f_linear(double x) { return 2.0 * x + 3.0; }
double f_quadratic(double x) { return x * x; }
double f_cubic(double x) { return x * x * x; }
double f_sine(double x) { return std::sin(x); }
double f_cosine(double x) { return std::cos(x); }
double f_exponential(double x) { return std::exp(x); }

std::complex<double> f_linear_complex(std::complex<double> z) { return 2.0 * z + 3.0; }
std::complex<double> f_quadratic_complex(std::complex<double> z) { return z * z; }
std::complex<double> f_cubic_complex(std::complex<double> z) { return z * z * z; }
std::complex<double> f_sine_complex(std::complex<double> z) { return std::sin(z); }
std::complex<double> f_cosine_complex(std::complex<double> z) { return std::cos(z); }
std::complex<double> f_exponential_complex(std::complex<double> z) { return std::exp(z); }

} // test_functions
} // optimization