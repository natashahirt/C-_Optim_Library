#include "optimization/test_functions/test_functions.hpp"

namespace optimization {
namespace test_functions {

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