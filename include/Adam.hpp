#pragma once
#include "Optimizer.hpp"

namespace Optim{
    // Adam = momentum on the gradient + RMSProp on the squared gradient.
    //     m     <- beta1 * m + (1 - beta1) * g          first moment (mean)
    //     v     <- beta2 * v + (1 - beta2) * g^2        second moment (uncentred variance)
    //
    // Bias correction (step number t = 1, 2, ...):
    //     m_hat = m / (1 - beta1^t)
    //     v_hat = v / (1 - beta2^t)
    // m and v start at 0, so early on they are pulled toward 0. After one step
    // m = (1 - beta1) g, only 10% of g for beta1 = 0.9. Dividing by (1 - beta^t)
    // undoes exactly that shrinkage; the factor goes to 1 as t grows.
    //
    //     theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
    //
    // Set bias_correction = false to see the uncorrected version.
    class Adam : public Optimizer{
        public:
            explicit Adam(double learning_rate = 0.001, double beta1 = 0.9, double beta2 = 0.999,
                          double eps = 1e-8, bool bias_correction = true);
            std::string name() const override { return bias_correction_ ? "Adam" : "Adam (no bias correction)"; }

            const std::vector<double>& first_moment() const { return m_; }
            const std::vector<double>& second_moment() const { return v_; }

        protected:
            void update(std::vector<double>& params, const std::vector<double>& grads, double lr) override;
            void reset_state() override { m_.clear(); v_.clear(); }

        private:
            double beta1_, beta2_, eps_;
            bool bias_correction_;
            std::vector<double> m_, v_;
    };
}
