#pragma once
#include "Optimizer.hpp"

namespace Optim{
    // Adagrad: a per-parameter adaptive learning rate.
    //     G     <- G + g^2                       (running SUM of squared gradients)
    //     theta <- theta - lr * g / (sqrt(G) + eps)
    // Parameters with large past gradients get smaller steps. Because G only grows,
    // the effective rate keeps shrinking, which can stall training (RMSProp fixes this).
    class Adagrad : public Optimizer{
        public:
            explicit Adagrad(double learning_rate = 0.01, double eps = 1e-8);
            std::string name() const override { return "Adagrad"; }
        protected:
            void update(std::vector<double>& params, const std::vector<double>& grads, double lr) override;
            void reset_state() override { G_.clear(); }
        private:
            double eps_;
            std::vector<double> G_;
    };
}
