#pragma once
#include "Optimizer.hpp"

namespace Optim{

    // Momentum coefficient schedule from Sutskever et al., 2013:
    //     beta_t = min(1 - 2^(-1 - log2(floor(t/250) + 1)), beta_max)
    // which simplifies to  min(1 - 1 / (2 * (floor(t/250) + 1)), beta_max):
    // 0.5 for t < 250, 0.75 up to 500, 0.833 up to 750, ... capped at beta_max.
    // The paper picked beta_max from {0.999, 0.99, 0.9, 0}.
    double sutskever_beta(int t, double beta_max);

    // Classical (heavy-ball) momentum, in the form used by Sutskever et al.:
    //     v     <- beta * v - lr * g
    //     theta <- theta + v
    // v is a running, decaying sum of past steps, so steady directions speed up
    // and directions that flip sign cancel out.
    class Momentum : public Optimizer{
        public:
            explicit Momentum(double learning_rate = 0.01, double beta = 0.9);
            std::string name() const override { return "Momentum"; }

            // Replaces the fixed beta with sutskever_beta(t, beta_max).
            void use_sutskever_schedule(double beta_max);
            double beta_at(int t) const;   // beta used at step t
            const std::vector<double>& velocity() const { return v_; }

        protected:
            void update(std::vector<double>& params, const std::vector<double>& grads, double lr) override;
            void reset_state() override { v_.clear(); }

            std::vector<double> v_;

        private:
            double beta_;
            bool   scheduled_ = false;
            double beta_max_  = 0.0;
    };
}
