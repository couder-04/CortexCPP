#include "Activations.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

double Activations::sigmoid(double z){
    if(z >= 0) return 1.0 / (1.0 + std::exp(-z));
    double e = std::exp(z);       // avoids exp overflow for large negative z
    return e / (1.0 + e);
}

double Activations::sigmoid_derivative(double z){
    double s = sigmoid(z);
    return s * (1.0 - s);
}

double Activations::tanh(double z){ return std::tanh(z); }

double Activations::tanh_derivative(double z){
    double t = std::tanh(z);
    return 1.0 - t * t;
}

double Activations::relu(double z){ return z > 0.0 ? z : 0.0; }

double Activations::relu_derivative(double z){ return z > 0.0 ? 1.0 : 0.0; }

double Activations::apply(Kind k, double z){
    switch(k){
        case Kind::Identity: return z;
        case Kind::Sigmoid:  return sigmoid(z);
        case Kind::Tanh:     return tanh(z);
        case Kind::ReLU:     return relu(z);
        case Kind::Softmax:  break;
    }
    throw std::invalid_argument("Activations::apply: softmax needs the whole vector");
}

double Activations::derivative(Kind k, double z){
    switch(k){
        case Kind::Identity: return 1.0;
        case Kind::Sigmoid:  return sigmoid_derivative(z);
        case Kind::Tanh:     return tanh_derivative(z);
        case Kind::ReLU:     return relu_derivative(z);
        case Kind::Softmax:  break;
    }
    throw std::invalid_argument("Activations::derivative: softmax has a Jacobian, not an elementwise derivative");
}

std::vector<double> Activations::softmax(const std::vector<double>& z){
    if(z.empty()) throw std::invalid_argument("softmax: empty input");
    double mx = *std::max_element(z.begin(), z.end()); // shift so exp() stays finite
    std::vector<double> out(z.size());
    double sum = 0.0;
    for(std::size_t i = 0; i < z.size(); ++i){ out[i] = std::exp(z[i] - mx); sum += out[i]; }
    for(double& v : out) v /= sum;
    return out;
}

std::vector<double> Activations::apply(Kind k, const std::vector<double>& z){
    if(k == Kind::Softmax) return softmax(z);
    std::vector<double> out(z.size());
    for(std::size_t i = 0; i < z.size(); ++i) out[i] = apply(k, z[i]);
    return out;
}

std::string Activations::name(Kind k){
    switch(k){
        case Kind::Identity: return "identity";
        case Kind::Sigmoid:  return "sigmoid";
        case Kind::Tanh:     return "tanh";
        case Kind::ReLU:     return "relu";
        case Kind::Softmax:  return "softmax";
    }
    return "?";
}
