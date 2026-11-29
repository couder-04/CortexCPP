#pragma once
#include "Optimizer.hpp"

namespace Optim{
    // Plain gradient descent:  theta <- theta - lr * g
    class SGD : public Optimizer{
        public:
            explicit SGD(double learning_rate = 0.01);
            std::string name() const override { return "SGD"; }
        protected:
            void update(std::vector<double>& params, const std::vector<double>& grads, double lr) override;
    };
}
