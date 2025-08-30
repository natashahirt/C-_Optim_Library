#include <iostream>
#include <vector>
#include "optimization/vec.hpp"

int main() {
    std::cout << "hello world!" << std::endl;
    std::vector<int> v{1,2,3,4,5};
    std::cout << "sum = " << optimization::sum(v) << "\n";
    std::cout << "product = " << optimization::product(v) << "\n";
    return 0;
}
