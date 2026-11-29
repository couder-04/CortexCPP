#include "Adam.hpp"
#include <cmath>
#include <stdexcept>

Optim::Adam::Adam(double learning_rate, double beta1, double beta2, double eps, bool bias_correction)
    : Optimizer(learning_rate), beta1_(beta1), beta2_(beta2), eps_(eps), bias_correction_(bias_correction){
    if(!(beta1 >= 0.0 && beta1 < 1.0)) throw std::invalid_argument("Adam: beta1 must be in [0, 1)");
    if(!(beta2 >= 0.0 && beta2 < 1.0)) throw std::invalid_argument("Adam: beta2 must be in [0, 1)");
    if(!(eps > 0.0)) throw std::invalid_argument("Adam: eps must be > 0");
}

void Optim::Adam::update(std::vector<double>& params, const std::vector<double>& grads, double lr){
    ensure_state(m_, params.size());
    ensure_state(v_, params.size());
    const int t = t_ + 1; // Adam counts steps from 1
    const double c1 = bias_correction_ ? 1.0 - std::pow(beta1_, t) : 1.0;
    const double c2 = bias_correction_ ? 1.0 - std::pow(beta2_, t) : 1.0;

    for(std::size_t i = 0; i < params.size(); ++i){
        double g = grads[i];
        m_[i] = beta1_ * m_[i] + (1.0 - beta1_) * g;
        v_[i] = beta2_ * v_[i] + (1.0 - beta2_) * g * g;
        double m_hat = m_[i] / c1;
        double v_hat = v_[i] / c2;
        params[i] -= lr * m_hat / (std::sqrt(v_hat) + eps_);
    }
}
