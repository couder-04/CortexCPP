#include "NeuralNet.hpp"
#include "detail/SimdKernels.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

using Activations::Kind;

namespace {

// Applies activation k in-place on a flat (rows x cols) buffer.
void apply_activation_inplace(Kind k, double* buf, int rows, int cols) {
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    switch (k) {
        case Kind::Identity:
            return;
        case Kind::ReLU:
            for (std::size_t i = 0; i < total; ++i) {
                buf[i] = buf[i] > 0.0 ? buf[i] : 0.0;
            }
            return;
        case Kind::Sigmoid:
            for (std::size_t i = 0; i < total; ++i) {
                double z = buf[i];
                if (z >= 0.0) {
                    buf[i] = 1.0 / (1.0 + std::exp(-z));
                } else {
                    double e = std::exp(z);
                    buf[i] = e / (1.0 + e);
                }
            }
            return;
        case Kind::Tanh:
            for (std::size_t i = 0; i < total; ++i) {
                buf[i] = std::tanh(buf[i]);
            }
            return;
        case Kind::Softmax:
            for (int r = 0; r < rows; ++r) {
                double* row = buf + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
                double mx = row[0];
                for (int c = 1; c < cols; ++c) {
                    if (row[c] > mx) mx = row[c];
                }
                double sum = 0.0;
                for (int c = 0; c < cols; ++c) {
                    row[c] = std::exp(row[c] - mx);
                    sum += row[c];
                }
                const double inv_sum = 1.0 / sum;
                for (int c = 0; c < cols; ++c) {
                    row[c] *= inv_sum;
                }
            }
            return;
    }
}

// Multiplies dst[i] in-place by f'(z_i), reconstructed bit-identically from post-activation a[i].
void multiply_activation_deriv_from_act(Kind k, double* dst, const double* act, std::size_t n) {
    switch (k) {
        case Kind::Identity:
            return;
        case Kind::ReLU:
            for (std::size_t i = 0; i < n; ++i) {
                if (!(act[i] > 0.0)) dst[i] = 0.0;
            }
            return;
        case Kind::Sigmoid:
            for (std::size_t i = 0; i < n; ++i) {
                double a = act[i];
                dst[i] *= a * (1.0 - a);
            }
            return;
        case Kind::Tanh:
            for (std::size_t i = 0; i < n; ++i) {
                double a = act[i];
                dst[i] *= (1.0 - a * a);
            }
            return;
        case Kind::Softmax:
            throw std::invalid_argument("Activations::derivative: softmax has a Jacobian, not an elementwise derivative");
    }
}

void gather_rows_f32_to_f64(const float* src, int cols, const int* rows, int b0, int tb, double* dst) {
    const std::size_t c = static_cast<std::size_t>(cols);
    if (!rows) {
        const float* s = src + static_cast<std::size_t>(b0) * c;
        const std::size_t total = static_cast<std::size_t>(tb) * c;
        for (std::size_t i = 0; i < total; ++i) {
            dst[i] = static_cast<double>(s[i]);
        }
        return;
    }
    for (int s = 0; s < tb; ++s) {
        const float* row = src + static_cast<std::size_t>(rows[b0 + s]) * c;
        double* out = dst + static_cast<std::size_t>(s) * c;
        for (std::size_t j = 0; j < c; ++j) {
            out[j] = static_cast<double>(row[j]);
        }
    }
}

} // namespace

struct NeuralNet::Workspace {
    std::vector<std::vector<double>> A;
    std::vector<double> delta;
    std::vector<double> prev;
    std::vector<double> y_flat;
    std::vector<double> yhat_flat;
    std::vector<double> ping;
    std::vector<double> pong;
};

NeuralNet::NeuralNet(const std::vector<int>& layer_sizes, const std::vector<Kind>& activations, unsigned seed)
    : sizes_(layer_sizes), acts_(activations) {
    if (sizes_.size() < 2) throw std::invalid_argument("NeuralNet: need at least an input and an output size");
    if (acts_.size() != sizes_.size() - 1) {
        throw std::invalid_argument("NeuralNet: need one activation per weight layer ("
            + std::to_string(sizes_.size() - 1) + "), got " + std::to_string(acts_.size()));
    }
    for (int s : sizes_) if (s <= 0) throw std::invalid_argument("NeuralNet: layer sizes must be > 0");
    for (std::size_t l = 0; l + 1 < acts_.size(); ++l) {
        if (acts_[l] == Kind::Softmax) throw std::invalid_argument("NeuralNet: softmax is only allowed on the output layer");
    }

    std::mt19937 gen(seed);
    for (std::size_t l = 0; l < acts_.size(); ++l) {
        int in = sizes_[l], out = sizes_[l + 1];
        w_offset_.push_back(params_.size());
        // He init keeps ReLU activations from shrinking layer by layer; Xavier suits tanh/sigmoid.
        double sd = acts_[l] == Kind::ReLU ? std::sqrt(2.0 / in) : std::sqrt(2.0 / (in + out));
        std::normal_distribution<double> dist(0.0, sd);
        for (int i = 0; i < in * out; ++i) params_.push_back(dist(gen));
        b_offset_.push_back(params_.size());
        params_.insert(params_.end(), out, 0.0);
    }
}

std::vector<double> NeuralNet::forward(const std::vector<double>& x) const {
    if (static_cast<int>(x.size()) != sizes_[0]) throw std::invalid_argument("NeuralNet::forward: input size mismatch");
    const int L = num_layers();
    int max_w = 0;
    for (int s : sizes_) if (s > max_w) max_w = s;

    std::vector<double> buf0(static_cast<std::size_t>(max_w));
    std::vector<double> buf1(static_cast<std::size_t>(max_w));
    std::copy(x.begin(), x.end(), buf0.begin());

    double* cur = buf0.data();
    double* nxt = buf1.data();
    for (int l = 0; l < L; ++l) {
        const int in = sizes_[l], out = sizes_[l + 1];
        const double* W = &params_[w_offset_[l]];
        const double* b = &params_[b_offset_[l]];
        for (int o = 0; o < out; ++o) {
            nxt[o] = b[o] + cortex_simd::dot_f64(W + static_cast<std::size_t>(o) * static_cast<std::size_t>(in),
                                                 cur, static_cast<std::size_t>(in));
        }
        apply_activation_inplace(acts_[l], nxt, 1, out);
        std::swap(cur, nxt);
    }
    return std::vector<double>(cur, cur + sizes_.back());
}

void NeuralNet::check_data(const Tensor& X, const Tensor& Y, const char* fn) const {
    const auto& xs = X.get_shape();
    const auto& ys = Y.get_shape();
    if (xs.size() != 2 || xs[1] != sizes_.front()) {
        throw std::invalid_argument(std::string(fn) + ": X must be {n, " + std::to_string(sizes_.front()) + "}");
    }
    if (ys.size() != 2 || ys[1] != sizes_.back() || ys[0] != xs[0]) {
        throw std::invalid_argument(std::string(fn) + ": Y must be {n, " + std::to_string(sizes_.back()) + "} with n matching X");
    }
}

std::vector<std::vector<double>> NeuralNet::predict(const Tensor& X) const {
    if (X.get_shape().size() != 2 || X.get_shape()[1] != sizes_.front()) {
        throw std::invalid_argument("NeuralNet::predict: X must be {n, " + std::to_string(sizes_.front()) + "}");
    }
    const int n = X.get_shape()[0];
    const int L = num_layers();
    const int in0 = sizes_.front(), outL = sizes_.back();
    const float* Xd = X.raw_data().data();

    int max_w = 0;
    for (int s : sizes_) if (s > max_w) max_w = s;
    const int TILE = std::min(n, 64);

    std::vector<double> ping(static_cast<std::size_t>(TILE) * static_cast<std::size_t>(max_w));
    std::vector<double> pong(static_cast<std::size_t>(TILE) * static_cast<std::size_t>(max_w));
    std::vector<std::vector<double>> out(static_cast<std::size_t>(n), std::vector<double>(static_cast<std::size_t>(outL)));

    for (int b0 = 0; b0 < n; b0 += TILE) {
        const int tb = std::min(TILE, n - b0);
        gather_rows_f32_to_f64(Xd, in0, nullptr, b0, tb, ping.data());
        double* cur = ping.data();
        double* nxt = pong.data();
        for (int l = 0; l < L; ++l) {
            const int in = sizes_[l], out_dim = sizes_[l + 1];
            const double* W = &params_[w_offset_[l]];
            const double* b = &params_[b_offset_[l]];
            cortex_simd::gemm_nt_bias_f64(tb, out_dim, in, cur, static_cast<std::size_t>(in),
                                          W, static_cast<std::size_t>(in), b,
                                          nxt, static_cast<std::size_t>(out_dim));
            apply_activation_inplace(acts_[l], nxt, tb, out_dim);
            std::swap(cur, nxt);
        }
        for (int s = 0; s < tb; ++s) {
            const double* row = cur + static_cast<std::size_t>(s) * static_cast<std::size_t>(outL);
            std::copy(row, row + outL, out[static_cast<std::size_t>(b0 + s)].begin());
        }
    }
    return out;
}

double NeuralNet::batch_eval_or_grad(const Tensor& X, const Tensor& Y, const int* rows, int B,
                                     const Losses::Loss& loss, std::vector<double>* grad,
                                     Workspace& ws) const {
    const int L = num_layers();
    const int in0 = sizes_.front(), outL = sizes_.back();
    const float* Xd = X.raw_data().data();
    const float* Yd = Y.raw_data().data();

    if (loss.kind == Losses::Kind::CrossEntropy && acts_.back() != Kind::Softmax) {
        throw std::invalid_argument("NeuralNet: CrossEntropy expects a softmax output layer");
    }

    const std::size_t total_out = static_cast<std::size_t>(B) * static_cast<std::size_t>(outL);
    ws.y_flat.resize(total_out);

    // Eval-only path (grad == nullptr): tiled ping-pong forward with zero per-layer activation cache.
    if (!grad) {
        ws.yhat_flat.resize(total_out);
        int max_w = 0;
        for (int s : sizes_) if (s > max_w) max_w = s;
        const int TILE = std::min(B, 64);
        const std::size_t tile_cap = static_cast<std::size_t>(TILE) * static_cast<std::size_t>(max_w);
        if (ws.ping.size() < tile_cap) ws.ping.resize(tile_cap);
        if (ws.pong.size() < tile_cap) ws.pong.resize(tile_cap);

        for (int b0 = 0; b0 < B; b0 += TILE) {
            const int tb = std::min(TILE, B - b0);
            gather_rows_f32_to_f64(Xd, in0, rows, b0, tb, ws.ping.data());
            gather_rows_f32_to_f64(Yd, outL, rows, b0, tb,
                                   ws.y_flat.data() + static_cast<std::size_t>(b0) * static_cast<std::size_t>(outL));

            double* cur = ws.ping.data();
            double* nxt = ws.pong.data();
            for (int l = 0; l < L; ++l) {
                const int in = sizes_[l], out_dim = sizes_[l + 1];
                const double* W = &params_[w_offset_[l]];
                const double* b = &params_[b_offset_[l]];
                cortex_simd::gemm_nt_bias_f64(tb, out_dim, in, cur, static_cast<std::size_t>(in),
                                              W, static_cast<std::size_t>(in), b,
                                              nxt, static_cast<std::size_t>(out_dim));
                apply_activation_inplace(acts_[l], nxt, tb, out_dim);
                std::swap(cur, nxt);
            }
            const std::size_t tile_out = static_cast<std::size_t>(tb) * static_cast<std::size_t>(outL);
            std::copy(cur, cur + tile_out,
                      ws.yhat_flat.data() + static_cast<std::size_t>(b0) * static_cast<std::size_t>(outL));
        }
        return Losses::value(loss, ws.y_flat, ws.yhat_flat, outL);
    }

    // 1. Batched forward pass into flat contiguous per-layer activation matrices A[0..L].
    ws.A.resize(static_cast<std::size_t>(L + 1));
    for (int l = 0; l <= L; ++l) {
        ws.A[static_cast<std::size_t>(l)].resize(
            static_cast<std::size_t>(B) * static_cast<std::size_t>(sizes_[static_cast<std::size_t>(l)]));
    }
    gather_rows_f32_to_f64(Xd, in0, rows, 0, B, ws.A[0].data());
    gather_rows_f32_to_f64(Yd, outL, rows, 0, B, ws.y_flat.data());

    for (int l = 0; l < L; ++l) {
        const int in = sizes_[static_cast<std::size_t>(l)];
        const int out_dim = sizes_[static_cast<std::size_t>(l + 1)];
        const double* W = &params_[w_offset_[static_cast<std::size_t>(l)]];
        const double* b = &params_[b_offset_[static_cast<std::size_t>(l)]];
        double* a_next = ws.A[static_cast<std::size_t>(l + 1)].data();
        cortex_simd::gemm_nt_bias_f64(B, out_dim, in,
                                      ws.A[static_cast<std::size_t>(l)].data(), static_cast<std::size_t>(in),
                                      W, static_cast<std::size_t>(in), b,
                                      a_next, static_cast<std::size_t>(out_dim));
        apply_activation_inplace(acts_[static_cast<std::size_t>(l)], a_next, B, out_dim);
    }

    const std::vector<double>& aL = ws.A[static_cast<std::size_t>(L)];
    const double value = Losses::value(loss, ws.y_flat, aL, outL);

    // 2. Output delta (B x outL).
    const bool fused = (acts_.back() == Kind::Sigmoid && loss.kind == Losses::Kind::BinaryCrossEntropy)
                    || (acts_.back() == Kind::Softmax && loss.kind == Losses::Kind::CrossEntropy);
    ws.delta.resize(total_out);
    if (fused) {
        const double fused_scale = loss.kind == Losses::Kind::CrossEntropy
            ? 1.0 / static_cast<double>(B)
            : 1.0 / static_cast<double>(total_out);
        for (std::size_t idx = 0; idx < total_out; ++idx) {
            ws.delta[idx] = (aL[idx] - ws.y_flat[idx]) * fused_scale;
        }
    } else {
        std::vector<double> dL = Losses::gradient(loss, ws.y_flat, aL, outL);
        if (acts_.back() == Kind::Softmax) {
            // Softmax Jacobian J = diag(p) - p p^T, so delta = J^T g = p * (g - sum_j g_j p_j).
            for (int s = 0; s < B; ++s) {
                const std::size_t off = static_cast<std::size_t>(s) * static_cast<std::size_t>(outL);
                const double* g = dL.data() + off;
                const double* p = aL.data() + off;
                double* d = ws.delta.data() + off;
                const double dot = cortex_simd::dot_f64(g, p, static_cast<std::size_t>(outL));
                for (int o = 0; o < outL; ++o) d[o] = p[o] * (g[o] - dot);
            }
        } else {
            ws.delta.swap(dL);
            multiply_activation_deriv_from_act(acts_.back(), ws.delta.data(), aL.data(), total_out);
        }
    }

    // 3. Batched backpropagation through layers L-1..0.
    grad->assign(params_.size(), 0.0);
    for (int l = L - 1; l >= 0; --l) {
        const int in = sizes_[static_cast<std::size_t>(l)];
        const int out_dim = sizes_[static_cast<std::size_t>(l + 1)];
        double* dW = &(*grad)[w_offset_[static_cast<std::size_t>(l)]];
        double* db = &(*grad)[b_offset_[static_cast<std::size_t>(l)]];

        // db = sum_s delta[s, :]
        for (int s = 0; s < B; ++s) {
            cortex_simd::add_f64(db,
                                 ws.delta.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(out_dim),
                                 static_cast<std::size_t>(out_dim));
        }

        // dW = delta^T * A[l]
        cortex_simd::gemm_tn_accum_f64(out_dim, in, B,
                                       ws.delta.data(), static_cast<std::size_t>(out_dim),
                                       ws.A[static_cast<std::size_t>(l)].data(), static_cast<std::size_t>(in),
                                       dW, static_cast<std::size_t>(in));

        if (l == 0) break;

        // prev = (delta * W) * f'_{l-1}(A[l])
        const std::size_t prev_sz = static_cast<std::size_t>(B) * static_cast<std::size_t>(in);
        ws.prev.assign(prev_sz, 0.0);
        const double* W = &params_[w_offset_[static_cast<std::size_t>(l)]];
        cortex_simd::gemm_nn_accum_f64(B, in, out_dim,
                                       ws.delta.data(), static_cast<std::size_t>(out_dim),
                                       W, static_cast<std::size_t>(in),
                                       ws.prev.data(), static_cast<std::size_t>(in));
        multiply_activation_deriv_from_act(acts_[static_cast<std::size_t>(l - 1)],
                                           ws.prev.data(),
                                           ws.A[static_cast<std::size_t>(l)].data(),
                                           prev_sz);
        ws.delta.swap(ws.prev);
    }
    return value;
}

double NeuralNet::loss(const Tensor& X, const Tensor& Y, const Losses::Loss& loss) const {
    check_data(X, Y, "NeuralNet::loss");
    Workspace ws;
    return batch_eval_or_grad(X, Y, nullptr, X.get_shape()[0], loss, nullptr, ws);
}

double NeuralNet::gradients(const Tensor& X, const Tensor& Y, const Losses::Loss& loss,
                            std::vector<double>& grad) const {
    check_data(X, Y, "NeuralNet::gradients");
    Workspace ws;
    return batch_eval_or_grad(X, Y, nullptr, X.get_shape()[0], loss, &grad, ws);
}

double NeuralNet::train_step(const Tensor& X, const Tensor& Y, const Losses::Loss& loss, Optim::Optimizer& opt) {
    std::vector<double> grad;
    double v = gradients(X, Y, loss, grad);
    opt.step(params_, grad);
    return v;
}

std::vector<double> NeuralNet::train(const Tensor& X, const Tensor& Y, const Losses::Loss& loss,
                                     Optim::Optimizer& opt, int epochs, int batch_size, unsigned seed) {
    check_data(X, Y, "NeuralNet::train");
    if (epochs < 0) throw std::invalid_argument("NeuralNet::train: epochs must be >= 0");
    const int n = X.get_shape()[0];
    if (batch_size <= 0 || batch_size > n) batch_size = n;

    std::vector<int> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 gen(seed);
    std::vector<double> history;
    history.reserve(static_cast<std::size_t>(epochs));
    std::vector<double> grad;
    Workspace ws;

    for (int e = 0; e < epochs; ++e) {
        std::shuffle(order.begin(), order.end(), gen);
        for (int start = 0; start < n; start += batch_size) {
            const int b = std::min(batch_size, n - start);
            batch_eval_or_grad(X, Y, order.data() + start, b, loss, &grad, ws);
            opt.step(params_, grad);
        }
        double v = batch_eval_or_grad(X, Y, nullptr, n, loss, nullptr, ws);
        if (!std::isfinite(v)) throw std::runtime_error("NeuralNet::train: loss diverged; lower the learning rate");
        history.push_back(v);
    }
    return history;
}

std::string NeuralNet::summary() const {
    std::ostringstream os;
    os << "NeuralNet (" << parameter_count() << " parameters)\n";
    for (int l = 0; l < num_layers(); ++l) {
        os << "  dense " << sizes_[static_cast<std::size_t>(l)] << " -> " << sizes_[static_cast<std::size_t>(l + 1)]
           << "  " << Activations::name(acts_[static_cast<std::size_t>(l)])
           << "  (" << sizes_[static_cast<std::size_t>(l)] * sizes_[static_cast<std::size_t>(l + 1)]
                     + sizes_[static_cast<std::size_t>(l + 1)] << " params)\n";
    }
    return os.str();
}
