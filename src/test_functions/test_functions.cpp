#include "optimization/test_functions/test_functions.hpp"

namespace optimization {
namespace test_functions {

double ackley(const std::vector<double>& x, const double a, const double b, const double c) {
    if (x.empty()) throw std::invalid_argument("ackley requires x.size()>0");
    auto dims = static_cast<double>(x.size());
    return -a * std::exp(-b * std::sqrt(std::accumulate(x.begin(), x.end(), 0.0, 
        [](double sum, double val) { return sum + val * val; }) / dims)) - 
        std::exp(std::accumulate(x.begin(), x.end(), 0.0,
        [c](double sum, double val) { return sum + std::cos(c * val); }) / dims) + 
        a + std::exp(1.0);
}

double booth(const std::vector<double>& x) {
    if (x.size() != 2) {
        throw std::invalid_argument("booth only accepts 2-dimensional vectors");
    }
    return std::pow(x[0] + 2.0 * x[1] - 7.0, 2) + std::pow(2.0 * x[0] + x[1] - 5.0, 2);
}

double branin(const std::vector<double>& x, const double a, const double b, const double c, const double r, const double s, const double t) {
    if (x.size() != 2) {
        throw std::invalid_argument("branin only accepts 2-dimensional vectors");
    }
    return a * std::pow(x[1] - b * x[0] * x[0] + c * x[0] - r, 2) + s * (1.0 - t) * std::cos(x[0]) + s;
}

double flower(const std::vector<double>& x, const double a, const double b, const double c) {
    if (x.size() != 2) {
        throw std::invalid_argument("flower only accepts 2-dimensional vectors");
    }
    return a * std::sqrt(std::accumulate(x.begin(), x.end(), 0.0, 
        [](double sum, double val) { return sum + val * val; })) + 
        b * std::sin(c * std::atan2(x[1], x[0]));
}

double michalewicz(const std::vector<double>& x, const int m) {
    double sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        sum += std::sin(x[i]) * std::pow(std::sin((static_cast<double>(i) + 1) * x[i] * x[i] / std::numbers::pi), 2 * m);
    }
    return -sum;
}

double rosenbrock_2d(const std::vector<double>& x, const double a, const double b) {
    if (x.size() != 2) {
        throw std::invalid_argument("rosenbrock_2d only accepts 2-dimensional vectors. If you need an n-dimensional solution, use rosenbrock_nd");
    }
    return std::pow(a - x[0], 2) + b * std::pow(x[1] - x[0] * x[0], 2); 
}

double rosenbrock_nd(const std::vector<double>& x, const double a, const double b) {
    double sum = 0;
    for (size_t i = 0; i < x.size() - 1; ++i) {
        sum += std::pow(a - x[i], 2) + b * std::pow(x[i+1] - x[i] * x[i], 2); 
    }
    return sum;
}

double wheeler(const std::vector<double>& x, const double a, const double b) {
    if (x.size() != 2) {
        throw std::invalid_argument("wheeler only accepts 2-dimensional vectors");
    }
    return -std::exp(-std::pow(x[0] * x[1] - a, 2) - std::pow(x[1] - b, 2));
}

// multiobjective 
std::vector<double> circle(const std::vector<double>& x) {
    if (x.size() != 2) {
        throw std::invalid_argument("circle only accepts 2-dimensional vectors");
    }
    double r = 0.5 + 0.5 * (2 * x[1] / (1 + x[1] * x[1]));
    return std::vector<double>{1 - r * std::cos(x[0]), 1 - r * std::sin(x[0])};
}

// helper functions
std::string get_name(FunctionID function_id) {
    switch(function_id) {
        case FunctionID::ACKLEY: return "Ackley";
        case FunctionID::BOOTH: return "Booth";
        case FunctionID::BRANIN: return "Branin";
        case FunctionID::FLOWER: return "Flower";
        case FunctionID::MICHALEWICZ: return "Michalewicz";
        case FunctionID::ROSENBROCK_2D: return "Rosenbrock_2D";
        case FunctionID::ROSENBROCK_ND: return "Rosenbrock_ND";
        case FunctionID::WHEELER: return "Wheeler";
        case FunctionID::CIRCLE: return "Circle";
        default: return "Unknown";
    }
}

int get_dimensions(FunctionID function_id) {
    switch(function_id) {
        case FunctionID::ACKLEY: return -1;
        case FunctionID::BOOTH: return 2;
        case FunctionID::BRANIN: return 2;
        case FunctionID::FLOWER: return 2;
        case FunctionID::MICHALEWICZ: return -1;
        case FunctionID::ROSENBROCK_2D: return 2;
        case FunctionID::ROSENBROCK_ND: return -1;
        case FunctionID::WHEELER: return 2;
        case FunctionID::CIRCLE: return 2;
        default: return -1;
    }
}

std::vector<double> get_bounds(FunctionID function_id, bool get_lower) {
    switch(function_id) {
        case FunctionID::ACKLEY:
            return get_lower ? std::vector<double>{-32.768, -32.768} : std::vector<double>{32.768, 32.768};
        case FunctionID::BOOTH:
            return get_lower ? std::vector<double>{-10.0, -10.0} : std::vector<double>{10.0, 10.0};
        case FunctionID::BRANIN:
            return get_lower ? std::vector<double>{-5.0, 0.0} : std::vector<double>{10.0, 15.0};
        case FunctionID::FLOWER:
            return get_lower ? std::vector<double>{-10.0, -10.0} : std::vector<double>{10.0, 10.0};
        case FunctionID::MICHALEWICZ:
            return get_lower ? std::vector<double>{0.0, 0.0} : std::vector<double>{std::numbers::pi, std::numbers::pi};
        case FunctionID::ROSENBROCK_2D:
            return get_lower ? std::vector<double>{-5.0, -5.0} : std::vector<double>{10.0, 10.0};
        case FunctionID::ROSENBROCK_ND:
            return get_lower ? std::vector<double>{-5.0, -5.0} : std::vector<double>{10.0, 10.0};
        case FunctionID::WHEELER:
            return get_lower ? std::vector<double>{-10.0, -10.0} : std::vector<double>{10.0, 10.0};
        case FunctionID::CIRCLE:
            return get_lower ? std::vector<double>{0.0, 0.0} : std::vector<double>{2*std::numbers::pi, 1.0};
        default:
            return std::vector<double>{};
    }
}

// evaluate functions    auto dims = static_cast<double>(x.size());

double evaluate(FunctionID function_id, const std::vector<double>& x) {
    switch(function_id) {
        case FunctionID::ACKLEY:
            return ackley(x);
        case FunctionID::BOOTH:
            return booth(x);
        case FunctionID::BRANIN:
            return branin(x);
        case FunctionID::FLOWER:
            return flower(x);
        case FunctionID::MICHALEWICZ:
            return michalewicz(x);
        case FunctionID::ROSENBROCK_2D:
            return rosenbrock_2d(x);
        case FunctionID::ROSENBROCK_ND:
            return rosenbrock_nd(x);
        case FunctionID::WHEELER:
            return wheeler(x);
        case FunctionID::CIRCLE:
            throw std::invalid_argument("Use evaluate_multi_objective for circle function");
        default:
            throw std::invalid_argument("Unknown function ID");
    }
}

std::vector<double> evaluate_multi_objective(FunctionID function_id, const std::vector<double>& x) {
    switch(function_id) {
        case FunctionID::CIRCLE:
            return circle(x);
        default:
            throw std::invalid_argument("Function is not multi-objective");
    }
}

} // namespace test_functions
} // namespace optimization