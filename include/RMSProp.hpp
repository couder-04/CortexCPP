#pragma once
#include "Optimizer.hpp"

namespace Optim{
    // RMSProp: Adagrad with a decaying AVERAGE instead of a sum, so old gradients fade.
    //     E     <- rho * E + (1 - rho) * g^2
    //     theta <- theta - lr * g / (sqrt(E) + eps)
    class RMSProp : public Optimizer{
        public:
            explicit RMSProp(double learning_rate = 0.001, double rho = 0.9, double eps = 1e-8);
            std::string name() const override { return "RMSProp"; }
        protected:
            void update(std::vector<double>& params, const std::vector<double>& grads, double lr) override;
            void reset_state() override { E_.clear(); }
        private:
            double rho_, eps_;
            std::vector<double> E_;
    };
}
