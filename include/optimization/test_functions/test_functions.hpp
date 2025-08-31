#pragma once
#include <vector>
#include <string>
#include <numbers> // for std::numbers::pi
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <complex>
#include <functional>

constexpr double PI = std::numbers::pi;

namespace optimization {
namespace test_functions {

enum FunctionID {
    ACKLEY = 0,
    BOOTH = 1,
    BRANIN = 2,
    FLOWER = 3,
    MICHALEWICZ = 4,
    ROSENBROCK_2D = 5,
    ROSENBROCK_ND = 6,
    WHEELER = 7,
    CIRCLE = 8
};

// function declarations
double ackley(const std::vector<double>& x, const double a = 20.0, const double b = 0.2, const double c = 2.0 * PI);
double booth(const std::vector<double>& x);
double branin(const std::vector<double>& x, const double a = 1.0, const double b = 5.1/(4.0 * PI * PI), 
              const double c = 5.0/PI, const double r = 6.0, const double s = 10.0, const double t = 1.0/(8.0 * PI));
double flower(const std::vector<double>& x, const double a = 1.0, const double b = 1.0, const double c = 4.0);
double michalewicz(const std::vector<double>& x, const int m = 10);
double rosenbrock_2d(const std::vector<double>& x, const double a = 1.0, const double b = 5.0);
double rosenbrock_nd(const std::vector<double>& x, const double a = 1.0, const double b = 5.0);
double wheeler(const std::vector<double>& x, const double a = 1.5, const double b = 1.5);
std::vector<double> circle(const std::vector<double>& x);

// helpers
std::string get_name(FunctionID function_id);
int get_dimensions(FunctionID function_id);
std::vector<double> get_bounds(FunctionID function_id, bool get_lower = true);
double evaluate(FunctionID function_id, const std::vector<double>& x);
std::vector<double> evaluate_multi_objective(FunctionID function_id, const std::vector<double>& x);

// simple test functions
double sum_of_squares(const std::vector<double>& x);
double f_linear(double x);
double f_quadratic(double x);
double f_cubic(double x);
double f_sine(double x);
double f_cosine(double x);
double f_exponential(double x);

std::complex<double> f_linear_complex(std::complex<double> z);
std::complex<double> f_quadratic_complex(std::complex<double> z);
std::complex<double> f_cubic_complex(std::complex<double> z);
std::complex<double> f_sine_complex(std::complex<double> z);
std::complex<double> f_cosine_complex(std::complex<double> z);
std::complex<double> f_exponential_complex(std::complex<double> z);

} // namespace test_functions
} // namespace optimization
