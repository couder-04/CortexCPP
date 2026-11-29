#include "Momentum.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace{
    void check_beta(double b, const char* fn){
        if(!(b >= 0.0 && b < 1.0)) throw std::invalid_argument(std::string(fn) + ": beta must be in [0, 1)");
    }
}

double Optim::sutskever_beta(int t, double beta_max){
    if(t < 0) throw std::invalid_argument("sutskever_beta: t must be >= 0");
    check_beta(beta_max, "sutskever_beta");
    double k = std::floor(t / 250.0) + 1.0;
    double b = 1.0 - std::pow(2.0, -1.0 - std::log2(k)); // written as in the paper
    return std::min(b, beta_max);
}

Optim::Momentum::Momentum(double learning_rate, double beta) : Optimizer(learning_rate), beta_(beta){
    check_beta(beta, "Momentum");
}

void Optim::Momentum::use_sutskever_schedule(double beta_max){
    check_beta(beta_max, "Momentum::use_sutskever_schedule");
    scheduled_ = true;
    beta_max_ = beta_max;
}

double Optim::Momentum::beta_at(int t) const {
    return scheduled_ ? sutskever_beta(t, beta_max_) : beta_;
}

void Optim::Momentum::update(std::vector<double>& params, const std::vector<double>& grads, double lr){
    ensure_state(v_, params.size());
    double beta = beta_at(t_);
    for(std::size_t i = 0; i < params.size(); ++i){
        v_[i] = beta * v_[i] - lr * grads[i];
        params[i] += v_[i];
    }
}
