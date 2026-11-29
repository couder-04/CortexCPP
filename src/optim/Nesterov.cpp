#include "Nesterov.hpp"
#include <stdexcept>

Optim::Nesterov::Nesterov(double learning_rate, double beta) : Momentum(learning_rate, beta) {}

void Optim::Nesterov::update(std::vector<double>& params, const std::vector<double>& grads, double lr){
    ensure_state(v_, params.size());
    double beta_now  = beta_at(t_);
    double beta_next = beta_at(t_ + 1);
    for(std::size_t i = 0; i < params.size(); ++i){
        v_[i] = beta_now * v_[i] - lr * grads[i];
        params[i] += -lr * grads[i] + beta_next * v_[i];
    }
}

std::vector<double> Optim::Nesterov::true_params(const std::vector<double>& params) const {
    if(v_.empty()) return params;
    if(v_.size() != params.size()) throw std::invalid_argument("Nesterov::true_params: size mismatch");
    // phi was built with beta at the step that comes next.
    double beta = beta_at(t_);
    std::vector<double> theta(params.size());
    for(std::size_t i = 0; i < params.size(); ++i) theta[i] = params[i] - beta * v_[i];
    return theta;
}
