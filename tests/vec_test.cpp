#include <gtest/gtest.h>
#include <vector>
#include "optimization/vec.hpp"

TEST(Vec, Sum) {
    std::vector<int> v{1,2,3,4,5};
    EXPECT_EQ(optimization::sum(v), 15);
}

TEST(Vec, Product) {
    std::vector<int> v{1,2,3,4,5};
    EXPECT_EQ(optimization::product(v), 120);
}
