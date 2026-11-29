#include "NeuralNet.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

using Activations::Kind;

NeuralNet::NeuralNet(const std::vector<int>& layer_sizes, const std::vector<Kind>& activations, unsigned seed)
    : sizes_(layer_sizes), acts_(activations){
    if(sizes_.size() < 2) throw std::invalid_argument("NeuralNet: need at least an input and an output size");
    if(acts_.size() != sizes_.size() - 1){
        throw std::invalid_argument("NeuralNet: need one activation per weight layer ("
            + std::to_string(sizes_.size() - 1) + "), got " + std::to_string(acts_.size()));
    }
    for(int s : sizes_) if(s <= 0) throw std::invalid_argument("NeuralNet: layer sizes must be > 0");
    for(std::size_t l = 0; l + 1 < acts_.size(); ++l){
        if(acts_[l] == Kind::Softmax) throw std::invalid_argument("NeuralNet: softmax is only allowed on the output layer");
    }

    std::mt19937 gen(seed);
    for(std::size_t l = 0; l < acts_.size(); ++l){
        int in = sizes_[l], out = sizes_[l + 1];
        w_offset_.push_back(params_.size());
        // He init keeps ReLU activations from shrinking layer by layer; Xavier suits tanh/sigmoid.
        double sd = acts_[l] == Kind::ReLU ? std::sqrt(2.0 / in) : std::sqrt(2.0 / (in + out));
        std::normal_distribution<double> dist(0.0, sd);
        for(int i = 0; i < in * out; ++i) params_.push_back(dist(gen));
        b_offset_.push_back(params_.size());
        params_.insert(params_.end(), out, 0.0);
    }
}

void NeuralNet::forward_cache(const float* x, std::vector<std::vector<double>>& zs,
                              std::vector<std::vector<double>>& as) const{
    const int L = num_layers();
    zs.resize(L);
    as.resize(L + 1);
    as[0].assign(x, x + sizes_[0]);
    for(int l = 0; l < L; ++l){
        int in = sizes_[l], out = sizes_[l + 1];
        const double* W = &params_[w_offset_[l]];
        const double* b = &params_[b_offset_[l]];
        zs[l].assign(out, 0.0);
        for(int o = 0; o < out; ++o){
            double s = b[o];
            for(int i = 0; i < in; ++i) s += W[o * in + i] * as[l][i];
            zs[l][o] = s;
        }
        as[l + 1] = Activations::apply(acts_[l], zs[l]);
    }
}

std::vector<double> NeuralNet::forward(const std::vector<double>& x) const{
    if(static_cast<int>(x.size()) != sizes_[0]) throw std::invalid_argument("NeuralNet::forward: input size mismatch");
    std::vector<float> xf(x.begin(), x.end());
    std::vector<std::vector<double>> zs, as;
    forward_cache(xf.data(), zs, as);
    return as.back();
}

void NeuralNet::check_data(const Tensor& X, const Tensor& Y, const char* fn) const{
    const auto& xs = X.get_shape();
    const auto& ys = Y.get_shape();
    if(xs.size() != 2 || xs[1] != sizes_.front()){
        throw std::invalid_argument(std::string(fn) + ": X must be {n, " + std::to_string(sizes_.front()) + "}");
    }
    if(ys.size() != 2 || ys[1] != sizes_.back() || ys[0] != xs[0]){
        throw std::invalid_argument(std::string(fn) + ": Y must be {n, " + std::to_string(sizes_.back()) + "} with n matching X");
    }
}

std::vector<std::vector<double>> NeuralNet::predict(const Tensor& X) const{
    if(X.get_shape().size() != 2 || X.get_shape()[1] != sizes_.front()){
        throw std::invalid_argument("NeuralNet::predict: X must be {n, " + std::to_string(sizes_.front()) + "}");
    }
    const int n = X.get_shape()[0];
    const float* Xd = X.raw_data().data();
    std::vector<std::vector<double>> out(n);
    std::vector<std::vector<double>> zs, as;
    for(int i = 0; i < n; ++i){
        forward_cache(Xd + static_cast<std::size_t>(i) * sizes_[0], zs, as);
        out[i] = as.back();
    }
    return out;
}

double NeuralNet::batch_gradients(const Tensor& X, const Tensor& Y, const std::vector<int>& rows,
                                  const Losses::Loss& loss, std::vector<double>* grad) const{
    const int L = num_layers();
    const int in0 = sizes_.front(), outL = sizes_.back();
    const int B = static_cast<int>(rows.size());
    const float* Xd = X.raw_data().data();
    const float* Yd = Y.raw_data().data();

    if(loss.kind == Losses::Kind::CrossEntropy && acts_.back() != Kind::Softmax){
        throw std::invalid_argument("NeuralNet: CrossEntropy expects a softmax output layer");
    }

    // 1. Forward every sample, keeping the caches.
    std::vector<std::vector<std::vector<double>>> Z(B), A(B);
    std::vector<double> y_flat(static_cast<std::size_t>(B) * outL), yhat_flat(y_flat.size());
    for(int s = 0; s < B; ++s){
        forward_cache(Xd + static_cast<std::size_t>(rows[s]) * in0, Z[s], A[s]);
        for(int o = 0; o < outL; ++o){
            y_flat[static_cast<std::size_t>(s) * outL + o]    = Yd[static_cast<std::size_t>(rows[s]) * outL + o];
            yhat_flat[static_cast<std::size_t>(s) * outL + o] = A[s][L][o];
        }
    }
    const double value = Losses::value(loss, y_flat, yhat_flat, outL);
    if(!grad) return value;

    // 2. dLoss/dyhat for the whole batch.
    std::vector<double> dL = Losses::gradient(loss, y_flat, yhat_flat, outL);
    const bool fused = (acts_.back() == Kind::Sigmoid && loss.kind == Losses::Kind::BinaryCrossEntropy)
                    || (acts_.back() == Kind::Softmax && loss.kind == Losses::Kind::CrossEntropy);
    const double fused_scale = loss.kind == Losses::Kind::CrossEntropy ? 1.0 / B : 1.0 / (static_cast<double>(B) * outL);

    grad->assign(params_.size(), 0.0);
    std::vector<double> delta, prev;
    for(int s = 0; s < B; ++s){
        // 3. Output delta.
        const std::vector<double>& aL = A[s][L];
        delta.assign(outL, 0.0);
        const double* g = &dL[static_cast<std::size_t>(s) * outL];
        if(fused){
            for(int o = 0; o < outL; ++o) delta[o] = (aL[o] - y_flat[static_cast<std::size_t>(s) * outL + o]) * fused_scale;
        } else if(acts_.back() == Kind::Softmax){
            // Softmax Jacobian J = diag(p) - p p^T, so delta = J^T g = p * (g - sum_j g_j p_j).
            double dot = 0.0;
            for(int o = 0; o < outL; ++o) dot += g[o] * aL[o];
            for(int o = 0; o < outL; ++o) delta[o] = aL[o] * (g[o] - dot);
        } else {
            for(int o = 0; o < outL; ++o) delta[o] = g[o] * Activations::derivative(acts_.back(), Z[s][L - 1][o]);
        }

        // 4. Walk back through the layers.
        for(int l = L - 1; l >= 0; --l){
            int in = sizes_[l], out = sizes_[l + 1];
            const std::vector<double>& a_in = A[s][l];
            double* dW = &(*grad)[w_offset_[l]];
            double* db = &(*grad)[b_offset_[l]];
            for(int o = 0; o < out; ++o){
                db[o] += delta[o];
                for(int i = 0; i < in; ++i) dW[o * in + i] += delta[o] * a_in[i];
            }
            if(l == 0) break;
            const double* W = &params_[w_offset_[l]];
            prev.assign(in, 0.0);
            for(int o = 0; o < out; ++o)
                for(int i = 0; i < in; ++i) prev[i] += W[o * in + i] * delta[o];
            for(int i = 0; i < in; ++i) prev[i] *= Activations::derivative(acts_[l - 1], Z[s][l - 1][i]);
            delta.swap(prev);
        }
    }
    return value;
}

double NeuralNet::loss(const Tensor& X, const Tensor& Y, const Losses::Loss& loss) const{
    check_data(X, Y, "NeuralNet::loss");
    std::vector<int> rows(X.get_shape()[0]);
    std::iota(rows.begin(), rows.end(), 0);
    return batch_gradients(X, Y, rows, loss, nullptr);
}

double NeuralNet::gradients(const Tensor& X, const Tensor& Y, const Losses::Loss& loss,
                            std::vector<double>& grad) const{
    check_data(X, Y, "NeuralNet::gradients");
    std::vector<int> rows(X.get_shape()[0]);
    std::iota(rows.begin(), rows.end(), 0);
    return batch_gradients(X, Y, rows, loss, &grad);
}

double NeuralNet::train_step(const Tensor& X, const Tensor& Y, const Losses::Loss& loss, Optim::Optimizer& opt){
    std::vector<double> grad;
    double v = gradients(X, Y, loss, grad);
    opt.step(params_, grad);
    return v;
}

std::vector<double> NeuralNet::train(const Tensor& X, const Tensor& Y, const Losses::Loss& loss,
                                     Optim::Optimizer& opt, int epochs, int batch_size, unsigned seed){
    check_data(X, Y, "NeuralNet::train");
    if(epochs < 0) throw std::invalid_argument("NeuralNet::train: epochs must be >= 0");
    const int n = X.get_shape()[0];
    if(batch_size <= 0 || batch_size > n) batch_size = n;

    std::vector<int> order(n), all(n);
    std::iota(order.begin(), order.end(), 0);
    std::iota(all.begin(), all.end(), 0);
    std::mt19937 gen(seed);
    std::vector<double> history, grad;

    for(int e = 0; e < epochs; ++e){
        std::shuffle(order.begin(), order.end(), gen);
        for(int start = 0; start < n; start += batch_size){
            std::vector<int> rows(order.begin() + start, order.begin() + std::min(n, start + batch_size));
            batch_gradients(X, Y, rows, loss, &grad);
            opt.step(params_, grad);
        }
        double v = batch_gradients(X, Y, all, loss, nullptr);
        if(!std::isfinite(v)) throw std::runtime_error("NeuralNet::train: loss diverged; lower the learning rate");
        history.push_back(v);
    }
    return history;
}

std::string NeuralNet::summary() const{
    std::ostringstream os;
    os << "NeuralNet (" << parameter_count() << " parameters)\n";
    for(int l = 0; l < num_layers(); ++l){
        os << "  dense " << sizes_[l] << " -> " << sizes_[l + 1] << "  " << Activations::name(acts_[l])
           << "  (" << sizes_[l] * sizes_[l + 1] + sizes_[l + 1] << " params)\n";
    }
    return os.str();
}
