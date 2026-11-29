#pragma once
#include "Momentum.hpp"

namespace Optim{

    // Nesterov accelerated gradient (NAG). Sutskever et al. write it as
    //     v     <- beta * v - lr * grad f(theta + beta * v)     (gradient at the look-ahead point)
    //     theta <- theta + v
    //
    // step() only has the gradient at the current params, so this class keeps
    // the look-ahead point phi = theta + beta * v as the parameters. Rewritten in phi:
    //     v   <- beta_t * v - lr * g          (g = grad f(phi))
    //     phi <- phi - lr * g + beta_{t+1} * v
    // This is the same algorithm, and it is how PyTorch and Keras implement it.
    // Use true_params() to get theta = phi - beta * v back.
    //
    // Supports the Sutskever momentum schedule via use_sutskever_schedule().
    class Nesterov : public Momentum{
        public:
            explicit Nesterov(double learning_rate = 0.01, double beta = 0.9);
            std::string name() const override { return "Nesterov"; }

            // theta for the params you have been stepping (params hold phi).
            std::vector<double> true_params(const std::vector<double>& params) const;

        protected:
            void update(std::vector<double>& params, const std::vector<double>& grads, double lr) override;
    };
}
