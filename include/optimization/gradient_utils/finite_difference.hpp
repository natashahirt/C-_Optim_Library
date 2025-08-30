#pragma once
#include <functional>
#include <complex>

namespace optimization {
namespace gradient_utils {

// constants
constexpr double MIN_STEP_COMPLEX = 1e-20;
constexpr double MIN_STEP = 1e-9;
constexpr double EPSILON = 1e-15;

enum class FiniteDifferenceMethod { Auto = 0, Complex, Central, Forward, Backward};

// complex differentiation
// needs to be in header file because it is a "template" function
// callable type F allows us to pass anything (functions, lambdas, pointers)
// F&& f is a forwarding/universal reference that lets the body forward f as lvalue (locater value)/rvalue (right-hand/read value) correctly
// here just detecting if g is compatible with complex variables
template <class F> 
concept ComplexCompatible = 
    requires(F&& g, std::complex<double> z) {
        // hypothetical variable g of type F&&, z of type std::complex<double>
        { g(z) } -> std::convertible_to<std::complex<double>>;
    };

// starting with the complex diff
template <ComplexCompatible F> // will only run if compatible
inline double diff_complex(F&& f, double x, const double h) {
    const double step = (h == 0.0 ? MIN_STEP_COMPLEX : h);
    std::complex<double> x_complex{x, step};
    std::complex<double> x_evaluated = std::forward<F>(f)(x_complex);
    return std::imag(x_evaluated) / step;
}

// regular diff methods
template <class F>
inline double diff_forward(F&& f, double x, const double h) {
    const double step = (h == 0.0 ? MIN_STEP : h);
    return (f(x + step) - f(x)) / step;
}

template <class F>
inline double diff_central(F&& f, double x, const double h) {
    const double step = (h == 0.0 ? MIN_STEP : h);
    return (f(x + step/2) - f(x - step/2)) / step;
}

template <class F>
double diff_backward(F&& f, double x, const double h) {
    const double step = (h == 0.0 ? MIN_STEP : h);
    return (f(x) - f(x - step)) / step;
}

// switch wrapper
template <class F>
inline double diff(F&& f, double x, const double h = 0.0,
                   FiniteDifferenceMethod method = FiniteDifferenceMethod::Complex) {
    // first check if function f is complex: if yes, then default to the complex function
    if constexpr (ComplexCompatible<F>) {
        return diff_complex(std::forward<F>(f), x, (h == 0 ? MIN_STEP_COMPLEX : h));
    } else {
        switch (method) {
            case FiniteDifferenceMethod::Central:
                return diff_central(std::forward<F>(f), x, (h == 0 ? MIN_STEP : h));
            case FiniteDifferenceMethod::Forward:
                return diff_forward(std::forward<F>(f), x, (h == 0 ? MIN_STEP : h));
            case FiniteDifferenceMethod::Backward:
                return diff_backward(std::forward<F>(f), x, (h == 0 ? MIN_STEP : h));
            case FiniteDifferenceMethod::Complex:
            case FiniteDifferenceMethod::Auto:
            default:
                if constexpr (ComplexCompatible<F>) {
                    return diff_complex(std::forward<F>(f), x, (h == 0 ? MIN_STEP_COMPLEX : h));
                } else {
                    // fallback
                    return diff_central(std::forward<F>(f), x, (h == 0 ? MIN_STEP : h));
                }
        }
    }
}

}
}