#include "Activations.hpp"
#include "Adam.hpp"
#include "Conv2D.hpp"
#include "Distance.hpp"
#include "Linear.hpp"
#include "LinearRegression.hpp"
#include "LogisticRegression.hpp"
#include "Losses.hpp"
#include "MaxPool2D.hpp"
#include "NeuralNet.hpp"
#include "SGD.hpp"
#include "Tensor.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check_true(const std::string& name, bool cond) {
    if (!cond) {
        std::cout << "[FAIL] " << name << "\n";
        ++failures;
    }
}

void check_near(const std::string& name, double got, double expected, double tol = 1e-12) {
    bool ok = (std::isinf(expected) && got == expected)
           || (std::isfinite(got) && std::isfinite(expected)
               && std::fabs(got - expected) <= tol * std::max(1.0, std::fabs(expected)));
    if (!ok) {
        std::cout << "[FAIL] " << name << ": got=" << got << " expected=" << expected
                  << " diff=" << std::fabs(got - expected) << " tol=" << tol << "\n";
        ++failures;
    }
}

template <class Exc>
void check_throws(const std::string& name, const std::function<void()>& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const Exc&) {
        threw = true;
    } catch (...) {
        std::cout << "[FAIL] " << name << ": threw unexpected exception type\n";
        ++failures;
        return;
    }
    if (!threw) {
        std::cout << "[FAIL] " << name << ": did not throw expected exception\n";
        ++failures;
    }
}

Tensor make_rand_tensor(const std::vector<int>& shape, unsigned seed, float lo = -1.0f, float hi = 1.0f) {
    Tensor t(shape);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& v : t.raw_data()) v = dist(gen);
    return t;
}

// ============================================================================
// Independent textbook scalar references for parity verification (<= 1e-12)
// ============================================================================

void ref_mlp_forward_one(const std::vector<int>& sizes,
                         const std::vector<Activations::Kind>& acts,
                         const std::vector<double>& params,
                         const std::vector<std::size_t>& w_off,
                         const std::vector<std::size_t>& b_off,
                         const double* x,
                         std::vector<std::vector<double>>& zs,
                         std::vector<std::vector<double>>& as) {
    const std::size_t L = acts.size();
    zs.resize(L);
    as.resize(L + 1);
    as[0].assign(x, x + sizes[0]);
    for (std::size_t l = 0; l < L; ++l) {
        const int in = sizes[l], out = sizes[l + 1];
        const double* W = &params[w_off[l]];
        const double* b = &params[b_off[l]];
        zs[l].assign(static_cast<std::size_t>(out), 0.0);
        for (int o = 0; o < out; ++o) {
            double s = b[o];
            for (int i = 0; i < in; ++i) s += W[static_cast<std::size_t>(o) * static_cast<std::size_t>(in) + static_cast<std::size_t>(i)] * as[l][static_cast<std::size_t>(i)];
            zs[l][static_cast<std::size_t>(o)] = s;
        }
        as[l + 1] = Activations::apply(acts[l], zs[l]);
    }
}

double ref_mlp_batch(const std::vector<int>& sizes,
                     const std::vector<Activations::Kind>& acts,
                     const std::vector<double>& params,
                     const Tensor& X, const Tensor& Y,
                     const std::vector<int>& rows,
                     const Losses::Loss& loss,
                     std::vector<double>* grad) {
    const std::size_t L = acts.size();
    std::vector<std::size_t> w_off(L), b_off(L);
    std::size_t off = 0;
    for (std::size_t l = 0; l < L; ++l) {
        w_off[l] = off;
        off += static_cast<std::size_t>(sizes[l]) * static_cast<std::size_t>(sizes[l + 1]);
        b_off[l] = off;
        off += static_cast<std::size_t>(sizes[l + 1]);
    }
    const int in0 = sizes.front(), outL = sizes.back();
    const int B = static_cast<int>(rows.size());
    const float* Xd = X.raw_data().data();
    const float* Yd = Y.raw_data().data();

    std::vector<std::vector<std::vector<double>>> Z(static_cast<std::size_t>(B)), A(static_cast<std::size_t>(B));
    std::vector<double> y_flat(static_cast<std::size_t>(B) * static_cast<std::size_t>(outL));
    std::vector<double> yhat_flat(y_flat.size());
    std::vector<double> xrow(static_cast<std::size_t>(in0));
    for (int s = 0; s < B; ++s) {
        for (int i = 0; i < in0; ++i) {
            xrow[static_cast<std::size_t>(i)] = static_cast<double>(Xd[static_cast<std::size_t>(rows[static_cast<std::size_t>(s)]) * static_cast<std::size_t>(in0) + static_cast<std::size_t>(i)]);
        }
        ref_mlp_forward_one(sizes, acts, params, w_off, b_off, xrow.data(), Z[static_cast<std::size_t>(s)], A[static_cast<std::size_t>(s)]);
        for (int o = 0; o < outL; ++o) {
            y_flat[static_cast<std::size_t>(s) * static_cast<std::size_t>(outL) + static_cast<std::size_t>(o)] =
                static_cast<double>(Yd[static_cast<std::size_t>(rows[static_cast<std::size_t>(s)]) * static_cast<std::size_t>(outL) + static_cast<std::size_t>(o)]);
            yhat_flat[static_cast<std::size_t>(s) * static_cast<std::size_t>(outL) + static_cast<std::size_t>(o)] =
                A[static_cast<std::size_t>(s)][L][static_cast<std::size_t>(o)];
        }
    }
    const double value = Losses::value(loss, y_flat, yhat_flat, outL);
    if (!grad) return value;

    std::vector<double> dL = Losses::gradient(loss, y_flat, yhat_flat, outL);
    const bool fused = (acts.back() == Activations::Kind::Sigmoid && loss.kind == Losses::Kind::BinaryCrossEntropy)
                    || (acts.back() == Activations::Kind::Softmax && loss.kind == Losses::Kind::CrossEntropy);
    const double fused_scale = loss.kind == Losses::Kind::CrossEntropy
        ? 1.0 / static_cast<double>(B)
        : 1.0 / (static_cast<double>(B) * static_cast<double>(outL));

    grad->assign(params.size(), 0.0);
    std::vector<double> delta, prev;
    for (int s = 0; s < B; ++s) {
        const std::vector<double>& aL = A[static_cast<std::size_t>(s)][L];
        delta.assign(static_cast<std::size_t>(outL), 0.0);
        const double* g = &dL[static_cast<std::size_t>(s) * static_cast<std::size_t>(outL)];
        if (fused) {
            for (int o = 0; o < outL; ++o) {
                delta[static_cast<std::size_t>(o)] = (aL[static_cast<std::size_t>(o)] - y_flat[static_cast<std::size_t>(s) * static_cast<std::size_t>(outL) + static_cast<std::size_t>(o)]) * fused_scale;
            }
        } else if (acts.back() == Activations::Kind::Softmax) {
            double dot = 0.0;
            for (int o = 0; o < outL; ++o) dot += g[o] * aL[static_cast<std::size_t>(o)];
            for (int o = 0; o < outL; ++o) delta[static_cast<std::size_t>(o)] = aL[static_cast<std::size_t>(o)] * (g[o] - dot);
        } else {
            for (int o = 0; o < outL; ++o) {
                delta[static_cast<std::size_t>(o)] = g[o] * Activations::derivative(acts.back(), Z[static_cast<std::size_t>(s)][L - 1][static_cast<std::size_t>(o)]);
            }
        }
        for (int l = static_cast<int>(L) - 1; l >= 0; --l) {
            const int in = sizes[static_cast<std::size_t>(l)], out = sizes[static_cast<std::size_t>(l + 1)];
            const std::vector<double>& a_in = A[static_cast<std::size_t>(s)][static_cast<std::size_t>(l)];
            double* dW = &(*grad)[w_off[static_cast<std::size_t>(l)]];
            double* db = &(*grad)[b_off[static_cast<std::size_t>(l)]];
            for (int o = 0; o < out; ++o) {
                db[o] += delta[static_cast<std::size_t>(o)];
                for (int i = 0; i < in; ++i) {
                    dW[static_cast<std::size_t>(o) * static_cast<std::size_t>(in) + static_cast<std::size_t>(i)] +=
                        delta[static_cast<std::size_t>(o)] * a_in[static_cast<std::size_t>(i)];
                }
            }
            if (l == 0) break;
            const double* W = &params[w_off[static_cast<std::size_t>(l)]];
            prev.assign(static_cast<std::size_t>(in), 0.0);
            for (int o = 0; o < out; ++o) {
                for (int i = 0; i < in; ++i) {
                    prev[static_cast<std::size_t>(i)] += W[static_cast<std::size_t>(o) * static_cast<std::size_t>(in) + static_cast<std::size_t>(i)] * delta[static_cast<std::size_t>(o)];
                }
            }
            for (int i = 0; i < in; ++i) {
                prev[static_cast<std::size_t>(i)] *= Activations::derivative(acts[static_cast<std::size_t>(l - 1)], Z[static_cast<std::size_t>(s)][static_cast<std::size_t>(l - 1)][static_cast<std::size_t>(i)]);
            }
            delta.swap(prev);
        }
    }
    return value;
}

std::vector<double> ref_normal_eq(const Tensor& X, const std::vector<float>& y) {
    const int n = X.get_shape()[0], d = X.get_shape()[1];
    std::vector<double> A(static_cast<std::size_t>(d) * static_cast<std::size_t>(d), 0.0);
    std::vector<double> b(static_cast<std::size_t>(d), 0.0);
    const float* Xd = X.raw_data().data();
    for (int i = 0; i < n; ++i) {
        const float* row = Xd + static_cast<std::size_t>(i) * static_cast<std::size_t>(d);
        for (int r = 0; r < d; ++r) {
            b[static_cast<std::size_t>(r)] += static_cast<double>(row[r]) * static_cast<double>(y[static_cast<std::size_t>(i)]);
            for (int c = 0; c < d; ++c) {
                A[static_cast<std::size_t>(r) * static_cast<std::size_t>(d) + static_cast<std::size_t>(c)] +=
                    static_cast<double>(row[r]) * static_cast<double>(row[c]);
            }
        }
    }
    // Textbook GEPP
    for (int col = 0; col < d; ++col) {
        int piv = col;
        for (int r = col + 1; r < d; ++r) {
            if (std::fabs(A[static_cast<std::size_t>(r) * static_cast<std::size_t>(d) + static_cast<std::size_t>(col)]) >
                std::fabs(A[static_cast<std::size_t>(piv) * static_cast<std::size_t>(d) + static_cast<std::size_t>(col)])) {
                piv = r;
            }
        }
        if (piv != col) {
            for (int c = 0; c < d; ++c) {
                std::swap(A[static_cast<std::size_t>(col) * static_cast<std::size_t>(d) + static_cast<std::size_t>(c)],
                          A[static_cast<std::size_t>(piv) * static_cast<std::size_t>(d) + static_cast<std::size_t>(c)]);
            }
            std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(piv)]);
        }
        for (int r = col + 1; r < d; ++r) {
            double f = A[static_cast<std::size_t>(r) * static_cast<std::size_t>(d) + static_cast<std::size_t>(col)]
                     / A[static_cast<std::size_t>(col) * static_cast<std::size_t>(d) + static_cast<std::size_t>(col)];
            for (int c = col; c < d; ++c) {
                A[static_cast<std::size_t>(r) * static_cast<std::size_t>(d) + static_cast<std::size_t>(c)] -=
                    f * A[static_cast<std::size_t>(col) * static_cast<std::size_t>(d) + static_cast<std::size_t>(c)];
            }
            b[static_cast<std::size_t>(r)] -= f * b[static_cast<std::size_t>(col)];
        }
    }
    std::vector<double> x(static_cast<std::size_t>(d));
    for (int r = d - 1; r >= 0; --r) {
        double s = b[static_cast<std::size_t>(r)];
        for (int c = r + 1; c < d; ++c) {
            s -= A[static_cast<std::size_t>(r) * static_cast<std::size_t>(d) + static_cast<std::size_t>(c)] * x[static_cast<std::size_t>(c)];
        }
        x[static_cast<std::size_t>(r)] = s / A[static_cast<std::size_t>(r) * static_cast<std::size_t>(d) + static_cast<std::size_t>(r)];
    }
    return x;
}

double ref_dtw(const std::vector<float>& a, const std::vector<float>& b, int window) {
    const long n = static_cast<long>(a.size());
    const long m = static_cast<long>(b.size());
    long w = (window < 0) ? std::max(n, m) : std::max<long>(window, std::labs(n - m));
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> prev(static_cast<std::size_t>(m + 1), INF), curr(static_cast<std::size_t>(m + 1), INF);
    prev[0] = 0.0;
    for (long i = 1; i <= n; ++i) {
        std::fill(curr.begin(), curr.end(), INF);
        long j_lo = std::max<long>(1, i - w);
        long j_hi = std::min<long>(m, i + w);
        for (long j = j_lo; j <= j_hi; ++j) {
            double cost = std::fabs(static_cast<double>(a[static_cast<std::size_t>(i - 1)])
                                  - static_cast<double>(b[static_cast<std::size_t>(j - 1)]));
            double best = std::min({prev[static_cast<std::size_t>(j)],
                                    curr[static_cast<std::size_t>(j - 1)],
                                    prev[static_cast<std::size_t>(j - 1)]});
            curr[static_cast<std::size_t>(j)] = cost + best;
        }
        std::swap(prev, curr);
    }
    return prev[static_cast<std::size_t>(m)];
}

// ============================================================================
// Test sections
// ============================================================================

void test_linear_parity_and_edges() {
    std::cout << "--- Linear parity & edge cases ---\n";
    const std::vector<std::pair<int, int>> dims = {
        {1, 1}, {1, 7}, {7, 1}, {2, 3}, {3, 5}, {4, 4}, {5, 9}, {8, 8}, {15, 17}, {33, 19}, {137, 93}
    };
    unsigned seed = 1000;
    for (auto [in_f, out_f] : dims) {
        Linear lin(in_f, out_f);
        Tensor w = make_rand_tensor({out_f, in_f}, seed++);
        Tensor b = make_rand_tensor({out_f}, seed++);
        Tensor x = make_rand_tensor({in_f}, seed++);
        lin.get_weights().raw_data() = w.raw_data();
        lin.get_bias().raw_data() = b.raw_data();
        Tensor y = lin.forward(x);
        check_true("Linear output shape", y.get_shape() == std::vector<int>{out_f});
        for (int i = 0; i < out_f; ++i) {
            double ref = static_cast<double>(b.raw_data()[static_cast<std::size_t>(i)]);
            for (int j = 0; j < in_f; ++j) {
                ref += static_cast<double>(w.raw_data()[static_cast<std::size_t>(i) * static_cast<std::size_t>(in_f) + static_cast<std::size_t>(j)])
                     * static_cast<double>(x.raw_data()[static_cast<std::size_t>(j)]);
            }
            check_near("Linear(" + std::to_string(in_f) + "," + std::to_string(out_f) + ")[" + std::to_string(i) + "]",
                       static_cast<double>(y.raw_data()[static_cast<std::size_t>(i)]), ref, 1e-5);
        }
    }

    // Exact integer values must match to 0.0
    Linear exact(7, 5);
    for (int i = 0; i < 5; ++i) {
        exact.get_bias().raw_data()[static_cast<std::size_t>(i)] = static_cast<float>(i - 2);
        for (int j = 0; j < 7; ++j) {
            exact.get_weights().raw_data()[static_cast<std::size_t>(i) * 7 + static_cast<std::size_t>(j)] = static_cast<float>(i * 3 - j);
        }
    }
    Tensor xe({7});
    for (int j = 0; j < 7; ++j) xe.raw_data()[static_cast<std::size_t>(j)] = static_cast<float>(j + 1);
    Tensor ye = exact.forward(xe);
    for (int i = 0; i < 5; ++i) {
        double ref = i - 2;
        for (int j = 0; j < 7; ++j) ref += (i * 3 - j) * (j + 1);
        check_near("Linear exact[" + std::to_string(i) + "]", ye.raw_data()[static_cast<std::size_t>(i)], ref, 0.0);
    }

    // Invalid shape error paths
    Linear l4(4, 3);
    check_throws<std::runtime_error>("Linear 2D input", [&] { l4.forward(Tensor({2, 2})); });
    check_throws<std::runtime_error>("Linear wrong in_features", [&] { l4.forward(Tensor({5})); });
    check_throws<std::runtime_error>("Linear output_shape 2D", [&] { l4.output_shape({2, 2}); });
    Linear lbad(4, 3);
    lbad.get_weights().reshape({12});
    check_throws<std::runtime_error>("Linear mutated weights shape", [&] { lbad.forward(Tensor({4})); });
    Linear lbadb(4, 3);
    lbadb.get_bias().reshape({1, 3});
    check_throws<std::runtime_error>("Linear mutated bias shape", [&] { lbadb.forward(Tensor({4})); });
}

void test_neural_net_parity_and_edges() {
    std::cout << "--- NeuralNet parity & edge cases ---\n";
    using A = Activations::Kind;
    using L = Losses::Kind;

    struct Case {
        std::string name;
        std::vector<int> sizes;
        std::vector<A> acts;
        Losses::Loss loss;
        int n;
        int batch_size;
    };
    const std::vector<Case> cases = {
        {"1x1 Identity MSE",          {1, 1},           {A::Identity},              L::MSE,                1,  1},
        {"tiny ReLU+Tanh+Softmax CE", {3, 5, 4, 3},     {A::ReLU, A::Tanh, A::Softmax}, L::CrossEntropy,  13,  5},
        {"crossing TILE=64 BCE",      {7, 13, 9, 1},    {A::Sigmoid, A::Tanh, A::Sigmoid}, L::BinaryCrossEntropy, 73, 19},
        {"Softmax+MSE Jacobian",      {5, 11, 4},       {A::Tanh, A::Softmax},      L::MSE,               65, 17},
        {"ReLU+Identity Huber",       {9, 17, 3},       {A::ReLU, A::Identity},     {L::Huber, 0.6},      64, 16},
        {"Tanh+Identity MAE",         {4, 7, 2},        {A::Tanh, A::Identity},     L::MAE,                9,  4},
        {"Sigmoid+Identity Hinge",    {5, 9, 1},        {A::Sigmoid, A::Identity},  L::Hinge,             11,  3},
    };

    unsigned seed = 2000;
    for (const auto& c : cases) {
        const int in0 = c.sizes.front(), outL = c.sizes.back();
        Tensor X = make_rand_tensor({c.n, in0}, seed++);
        Tensor Y({c.n, outL});
        if (c.loss.kind == L::CrossEntropy || (c.acts.back() == A::Softmax)) {
            for (int i = 0; i < c.n; ++i) Y.raw_data()[static_cast<std::size_t>(i) * static_cast<std::size_t>(outL) + static_cast<std::size_t>(i % outL)] = 1.0f;
        } else if (c.loss.kind == L::BinaryCrossEntropy) {
            for (int i = 0; i < c.n * outL; ++i) Y.raw_data()[static_cast<std::size_t>(i)] = static_cast<float>(i % 2);
        } else if (c.loss.kind == L::Hinge) {
            for (int i = 0; i < c.n * outL; ++i) Y.raw_data()[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 1.0f : -1.0f;
        } else {
            Y = make_rand_tensor({c.n, outL}, seed++);
        }

        NeuralNet net(c.sizes, c.acts, seed++);
        std::vector<int> all_rows(static_cast<std::size_t>(c.n));
        std::iota(all_rows.begin(), all_rows.end(), 0);

        // Eval (grad == nullptr) and gradients parity
        std::vector<double> g_got, g_ref;
        double l_grad = net.gradients(X, Y, c.loss, g_got);
        double l_eval = net.loss(X, Y, c.loss);
        double l_ref = ref_mlp_batch(c.sizes, c.acts, net.parameters(), X, Y, all_rows, c.loss, &g_ref);

        check_near(c.name + " loss(grad)", l_grad, l_ref, 1e-12);
        check_near(c.name + " loss(eval)", l_eval, l_ref, 1e-12);
        check_true(c.name + " grad size", g_got.size() == g_ref.size());
        for (std::size_t i = 0; i < g_ref.size(); ++i) {
            check_near(c.name + " grad[" + std::to_string(i) + "]", g_got[i], g_ref[i], 1e-12);
        }

        // predict & forward parity
        auto preds = net.predict(X);
        check_true(c.name + " predict rows", static_cast<int>(preds.size()) == c.n);
        for (int s = 0; s < std::min(c.n, 5); ++s) {
            std::vector<double> xrow(static_cast<std::size_t>(in0));
            for (int j = 0; j < in0; ++j) {
                xrow[static_cast<std::size_t>(j)] = static_cast<double>(X.raw_data()[static_cast<std::size_t>(s) * static_cast<std::size_t>(in0) + static_cast<std::size_t>(j)]);
            }
            auto fwd = net.forward(xrow);
            for (int o = 0; o < outL; ++o) {
                check_near(c.name + " forward==predict", fwd[static_cast<std::size_t>(o)], preds[static_cast<std::size_t>(s)][static_cast<std::size_t>(o)], 1e-12);
            }
        }

        // Multi-epoch training parity against textbook scalar reference
        NeuralNet net_train = net;
        std::vector<double> ref_params = net.parameters();
        Optim::Adam opt_got(0.01), opt_ref(0.01);
        const int epochs = 4;
        const unsigned train_seed = 777;
        auto hist_got = net_train.train(X, Y, c.loss, opt_got, epochs, c.batch_size, train_seed);

        std::vector<int> order(static_cast<std::size_t>(c.n));
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 gen(train_seed);
        int bs = (c.batch_size <= 0 || c.batch_size > c.n) ? c.n : c.batch_size;
        std::vector<double> hist_ref, gr;
        for (int e = 0; e < epochs; ++e) {
            std::shuffle(order.begin(), order.end(), gen);
            for (int st = 0; st < c.n; st += bs) {
                std::vector<int> br(order.begin() + st, order.begin() + std::min(c.n, st + bs));
                ref_mlp_batch(c.sizes, c.acts, ref_params, X, Y, br, c.loss, &gr);
                opt_ref.step(ref_params, gr);
            }
            hist_ref.push_back(ref_mlp_batch(c.sizes, c.acts, ref_params, X, Y, all_rows, c.loss, nullptr));
        }
        check_true(c.name + " hist len", hist_got.size() == hist_ref.size());
        for (std::size_t e = 0; e < hist_ref.size(); ++e) {
            check_near(c.name + " hist[" + std::to_string(e) + "]", hist_got[e], hist_ref[e], 1e-12);
        }
        for (std::size_t i = 0; i < ref_params.size(); ++i) {
            check_near(c.name + " param[" + std::to_string(i) + "]", net_train.parameters()[i], ref_params[i], 1e-12);
        }
    }

    // Edge cases: epochs=0, batch_size=0, batch_size>n, invalid inputs
    Tensor X3 = make_rand_tensor({5, 3}, 2500);
    Tensor Y2 = make_rand_tensor({5, 2}, 2501);
    NeuralNet net3({3, 4, 2}, {A::Tanh, A::Identity}, 5);
    Optim::SGD sgd(0.01);
    check_true("train epochs=0 empty", net3.train(X3, Y2, L::MSE, sgd, 0, 2).empty());
    check_true("train batch_size>n", net3.train(X3, Y2, L::MSE, sgd, 2, 100).size() == 2);
    check_throws<std::invalid_argument>("forward wrong size", [&] { net3.forward({1.0, 2.0}); });
    check_throws<std::invalid_argument>("predict 1D", [&] { net3.predict(Tensor({3})); });
    check_throws<std::invalid_argument>("train epochs<0", [&] { net3.train(X3, Y2, L::MSE, sgd, -1); });
    check_throws<std::invalid_argument>("loss Y rows mismatch", [&] { net3.loss(X3, Tensor({4, 2}), L::MSE); });
}

void test_linear_regression_parity_and_edges() {
    std::cout << "--- LinearRegression parity & edge cases ---\n";
    namespace LR = LinearRegression;

    // 1x1 normal equation and GD
    {
        Tensor X1({1, 1});
        X1.raw_data()[0] = 2.5f;
        std::vector<float> y1 = {7.5f};
        auto th = LR::fit_normal_equation(X1, y1);
        check_near("LinReg 1x1 normal_eq", th[0], 3.0, 1e-12);
        LR::GDOptions o;
        o.learning_rate = 0.05;
        o.max_iters = 0;
        auto g0 = LR::fit_gradient_descent(X1, y1, o);
        check_true("LinReg GD max_iters=0", g0.iterations == 0 && !g0.converged && g0.cost_history.size() == 1);
        check_near("LinReg GD max_iters=0 cost", g0.cost_history[0], 0.5 * 7.5 * 7.5, 1e-12);
    }

    // Sizes including > Cholesky NB=64 and non-SIMD multiples
    const std::vector<std::pair<int, int>> sizes = {{7, 3}, {31, 13}, {150, 72}};
    unsigned seed = 3000;
    for (auto [n, k] : sizes) {
        Tensor F = make_rand_tensor({n, k}, seed++);
        Tensor X = LR::add_bias_column(F);
        check_true("add_bias shape", X.get_shape() == std::vector<int>{n, k + 1});
        for (int i = 0; i < n; ++i) {
            check_near("bias col == 1", X.at({i, 0}), 1.0, 0.0);
            for (int j = 0; j < k; ++j) {
                check_near("bias feature copy", X.at({i, j + 1}), F.at({i, j}), 0.0);
            }
        }
        std::vector<float> y = make_rand_tensor({n}, seed++).raw_data();
        auto th_got = LR::fit_normal_equation(X, y);
        auto th_ref = ref_normal_eq(X, y);
        for (int j = 0; j <= k; ++j) {
            check_near("LinReg normal_eq (" + std::to_string(n) + "," + std::to_string(k) + ")[" + std::to_string(j) + "]",
                       th_got[static_cast<std::size_t>(j)], th_ref[static_cast<std::size_t>(j)], 1e-11);
        }
        auto yhat = LR::predict(X, th_got);
        double cost_ref = 0.0;
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int j = 0; j <= k; ++j) s += static_cast<double>(X.at({i, j})) * th_got[static_cast<std::size_t>(j)];
            check_near("LinReg predict", yhat[static_cast<std::size_t>(i)], s, 1e-12);
            double r = s - static_cast<double>(y[static_cast<std::size_t>(i)]);
            cost_ref += r * r;
        }
        check_near("LinReg mse_cost", LR::mse_cost(X, y, th_got), cost_ref / (2.0 * n), 1e-12);

        // GD parity vs textbook scalar GD
        LR::GDOptions opt;
        opt.learning_rate = 0.1;
        opt.max_iters = 25;
        opt.tolerance = 0.0;
        auto gd = LR::fit_gradient_descent(X, y, opt);
        std::vector<double> rth(static_cast<std::size_t>(k + 1), 0.0), rgrad(static_cast<std::size_t>(k + 1));
        for (int it = 0; it <= opt.max_iters; ++it) {
            double c = 0.0;
            std::fill(rgrad.begin(), rgrad.end(), 0.0);
            for (int i = 0; i < n; ++i) {
                double s = -static_cast<double>(y[static_cast<std::size_t>(i)]);
                for (int j = 0; j <= k; ++j) s += static_cast<double>(X.at({i, j})) * rth[static_cast<std::size_t>(j)];
                c += s * s;
                for (int j = 0; j <= k; ++j) rgrad[static_cast<std::size_t>(j)] += static_cast<double>(X.at({i, j})) * s;
            }
            c /= 2.0 * n;
            check_near("LinReg GD cost[" + std::to_string(it) + "]", gd.cost_history[static_cast<std::size_t>(it)], c, 1e-12);
            if (it == opt.max_iters) break;
            for (int j = 0; j <= k; ++j) rth[static_cast<std::size_t>(j)] -= opt.learning_rate * rgrad[static_cast<std::size_t>(j)] / n;
        }
        for (int j = 0; j <= k; ++j) {
            check_near("LinReg GD theta[" + std::to_string(j) + "]", gd.theta[static_cast<std::size_t>(j)], rth[static_cast<std::size_t>(j)], 1e-12);
        }
    }

    // Exercise Cholesky -> GEPP fallback via near-singular matrix (cond ~ 1e11: fails chol_tol=1e-10, passes gepp tol=1e-12)
    {
        Tensor X({4, 2});
        X.at({0, 0}) = 1.0f; X.at({0, 1}) = 1.0f;
        X.at({1, 0}) = 1.0f; X.at({1, 1}) = 1.0f + 1e-5f;
        X.at({2, 0}) = 1.0f; X.at({2, 1}) = 1.0f;
        X.at({3, 0}) = 1.0f; X.at({3, 1}) = 1.0f + 1e-5f;
        std::vector<float> y = {2.0f, 2.0f + 3e-5f, 2.0f, 2.0f + 3e-5f};
        auto th = LR::fit_normal_equation(X, y);
        auto th_ref = ref_normal_eq(X, y);
        check_near("near-singular fallback th0", th[0], th_ref[0], 1e-8);
        check_near("near-singular fallback th1", th[1], th_ref[1], 1e-8);
    }

    // Standardize including a constant column
    {
        Tensor F = make_rand_tensor({17, 5}, 3500);
        for (int i = 0; i < 17; ++i) F.at({i, 2}) = 4.25f; // constant column
        auto st = LR::standardize(F);
        check_near("standardize constant col stddev", st.stddev[2], 0.0, 0.0);
        for (int i = 0; i < 17; ++i) check_near("standardize constant col zero", st.scaled.at({i, 2}), 0.0, 0.0);
    }

    // Matrix helpers > TB=32
    {
        Tensor A = make_rand_tensor({37, 41}, 3600);
        Tensor At = LR::transpose(A);
        check_true("transpose shape", At.get_shape() == std::vector<int>{41, 37});
        for (int r = 0; r < 37; ++r)
            for (int c = 0; c < 41; ++c)
                check_near("transpose elem", At.at({c, r}), A.at({r, c}), 0.0);

        Tensor B = make_rand_tensor({41, 19}, 3601);
        Tensor C = LR::matmul(A, B);
        for (int r = 0; r < 37; ++r) {
            for (int c = 0; c < 19; ++c) {
                double s = 0.0;
                for (int k = 0; k < 41; ++k) s += static_cast<double>(A.at({r, k})) * static_cast<double>(B.at({k, c}));
                check_near("matmul elem", C.at({r, c}), static_cast<float>(s), 1e-6);
            }
        }
    }

    // Singular / underdetermined / bad shape errors
    Tensor Xzero({3, 2});
    check_throws<std::invalid_argument>("normal_eq all-zero X", [&] { LR::fit_normal_equation(Xzero, {1, 2, 3}); });
    Tensor Xunder({2, 4});
    for (float& v : Xunder.raw_data()) v = 1.0f;
    check_throws<std::invalid_argument>("normal_eq underdetermined", [&] { LR::fit_normal_equation(Xunder, {1, 2}); });
    check_throws<std::invalid_argument>("add_bias 1D", [&] { LR::add_bias_column(Tensor({5})); });
    check_throws<std::invalid_argument>("standardize 1D", [&] { LR::standardize(Tensor({5})); });
    check_throws<std::invalid_argument>("mse_cost bad y size", [&] { LR::mse_cost(Xzero, {1}, {0, 0}); });
}

void test_logistic_regression_parity_and_edges() {
    std::cout << "--- LogisticRegression parity & edge cases ---\n";
    namespace LG = LogisticRegression;

    // Sizes including n=1, n=3, n=73 and d=1, 5, 19
    for (int n : {1, 3, 7, 73}) {
        int k = (n == 1) ? 1 : 17;
        Tensor F = make_rand_tensor({n, k}, 4000u + static_cast<unsigned>(n));
        Tensor X = LinearRegression::add_bias_column(F);
        const int d = k + 1;
        std::vector<int> yb(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) yb[static_cast<std::size_t>(i)] = i % 2;

        LinearRegression::GDOptions opt;
        opt.learning_rate = 0.2;
        opt.max_iters = 20;
        opt.tolerance = 0.0;

        auto bf = LG::fit_binary(X, yb, opt);
        // Textbook reference binary logistic GD
        std::vector<double> rth(static_cast<std::size_t>(d), 0.0), rgrad(static_cast<std::size_t>(d));
        for (int it = 0; it <= opt.max_iters; ++it) {
            double c = 0.0;
            std::fill(rgrad.begin(), rgrad.end(), 0.0);
            for (int i = 0; i < n; ++i) {
                double z = 0.0;
                for (int j = 0; j < d; ++j) z += static_cast<double>(X.at({i, j})) * rth[static_cast<std::size_t>(j)];
                double sp = z > 0 ? z + std::log1p(std::exp(-z)) : std::log1p(std::exp(z));
                c += sp - yb[static_cast<std::size_t>(i)] * z;
                double e = LG::sigmoid(z) - yb[static_cast<std::size_t>(i)];
                for (int j = 0; j < d; ++j) rgrad[static_cast<std::size_t>(j)] += static_cast<double>(X.at({i, j})) * e;
            }
            c /= n;
            check_near("LogReg bin cost", bf.cost_history[static_cast<std::size_t>(it)], c, 1e-12);
            if (it == opt.max_iters) break;
            for (int j = 0; j < d; ++j) rth[static_cast<std::size_t>(j)] -= opt.learning_rate * rgrad[static_cast<std::size_t>(j)] / n;
        }
        for (int j = 0; j < d; ++j) {
            check_near("LogReg bin theta", bf.theta[static_cast<std::size_t>(j)], rth[static_cast<std::size_t>(j)], 1e-12);
        }
        check_near("LogReg bce", LG::binary_cross_entropy(X, yb, bf.theta), bf.cost_history.back(), 1e-12);

        // Softmax parity (C=3)
        std::vector<int> ym(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) ym[static_cast<std::size_t>(i)] = i % 3;
        auto sf = LG::fit_softmax(X, ym, 3, opt);
        std::vector<std::vector<double>> sm_th(3, std::vector<double>(static_cast<std::size_t>(d), 0.0));
        std::vector<std::vector<double>> sm_g(3, std::vector<double>(static_cast<std::size_t>(d), 0.0));
        for (int it = 0; it <= opt.max_iters; ++it) {
            for (auto& g : sm_g) std::fill(g.begin(), g.end(), 0.0);
            double c = 0.0;
            for (int i = 0; i < n; ++i) {
                double p[3];
                double mx = -INFINITY;
                for (int cl = 0; cl < 3; ++cl) {
                    double z = 0.0;
                    for (int j = 0; j < d; ++j) z += static_cast<double>(X.at({i, j})) * sm_th[static_cast<std::size_t>(cl)][static_cast<std::size_t>(j)];
                    p[cl] = z;
                    mx = std::max(mx, z);
                }
                double sum = 0.0;
                for (int cl = 0; cl < 3; ++cl) { p[cl] = std::exp(p[cl] - mx); sum += p[cl]; }
                for (int cl = 0; cl < 3; ++cl) p[cl] /= sum;
                c -= std::log(std::max(p[ym[static_cast<std::size_t>(i)]], 1e-300));
                for (int cl = 0; cl < 3; ++cl) {
                    double e = p[cl] - (ym[static_cast<std::size_t>(i)] == cl ? 1.0 : 0.0);
                    for (int j = 0; j < d; ++j) sm_g[static_cast<std::size_t>(cl)][static_cast<std::size_t>(j)] += static_cast<double>(X.at({i, j})) * e;
                }
            }
            c /= n;
            check_near("LogReg sm cost", sf.cost_history[static_cast<std::size_t>(it)], c, 1e-12);
            if (it == opt.max_iters) break;
            for (int cl = 0; cl < 3; ++cl)
                for (int j = 0; j < d; ++j)
                    sm_th[static_cast<std::size_t>(cl)][static_cast<std::size_t>(j)] -= opt.learning_rate * sm_g[static_cast<std::size_t>(cl)][static_cast<std::size_t>(j)] / n;
        }
        for (int cl = 0; cl < 3; ++cl)
            for (int j = 0; j < d; ++j)
                check_near("LogReg sm theta", sf.theta[static_cast<std::size_t>(cl)][static_cast<std::size_t>(j)],
                           sm_th[static_cast<std::size_t>(cl)][static_cast<std::size_t>(j)], 1e-12);
    }

    // Large logits numerical stability + max_iters=0 + invalid inputs
    Tensor Xbig({2, 2});
    Xbig.at({0, 0}) = 1.0f; Xbig.at({0, 1}) = 1000.0f;
    Xbig.at({1, 0}) = 1.0f; Xbig.at({1, 1}) = -1000.0f;
    double bce_big = LG::binary_cross_entropy(Xbig, {1, 0}, {0.0, 1.0});
    check_true("LogReg large logits finite", std::isfinite(bce_big));
    LinearRegression::GDOptions o0;
    o0.max_iters = 0;
    auto b0 = LG::fit_binary(Xbig, {1, 0}, o0);
    check_near("LogReg max_iters=0 loss=ln2", b0.cost_history[0], std::log(2.0), 1e-12);
    check_throws<std::invalid_argument>("predict_one_vs_rest empty", [&] { LG::predict_one_vs_rest(Xbig, {}); });
    check_throws<std::invalid_argument>("predict_one_vs_rest bad dim", [&] { LG::predict_one_vs_rest(Xbig, {{1.0, 2.0, 3.0}}); });
}

void test_conv2d_and_maxpool2d_edges() {
    std::cout << "--- Conv2D & MaxPool2D edge cases ---\n";
    conv2D c(3, 8, 3, 1, 1);
    check_true("Conv2D name", c.name() == "conv2d");
    check_true("Conv2D output_shape", c.output_shape({3, 16, 16}) == std::vector<int>({8, 16, 16}));
    check_true("Conv2D param_count", c.parameter_count() == 3 * 8 * 9 + 8);
    check_throws<std::runtime_error>("Conv2D bad rank", [&] { c.output_shape({3, 16}); });
    check_throws<std::runtime_error>("Conv2D channel mismatch", [&] { c.output_shape({4, 16, 16}); });
    check_throws<std::runtime_error>("Conv2D forward unimplemented", [&] { c.forward(Tensor({3, 4, 4})); });

    maxpool2D p(2, 2);
    check_true("MaxPool2D name", p.name() == "maxpool2d");
    check_true("MaxPool2D output_shape", p.output_shape({4, 16, 16}) == std::vector<int>({4, 8, 8}));
    check_true("MaxPool2D param_count", p.parameter_count() == 0);
    check_throws<std::runtime_error>("MaxPool2D bad rank", [&] { p.output_shape({4, 16}); });
    maxpool2D p_big(4, 2);
    check_throws<std::runtime_error>("MaxPool2D too small", [&] { p_big.output_shape({4, 1, 1}); });
    check_throws<std::runtime_error>("MaxPool2D forward unimplemented", [&] { p.forward(Tensor({4, 4, 4})); });
}

void test_distance_parity_and_edges() {
    std::cout << "--- Distance parity & edge cases ---\n";

    // Empty vectors
    check_near("euclidean empty", Distance::euclidean({}, {}), 0.0, 0.0);
    check_near("manhattan empty", Distance::manhattan({}, {}), 0.0, 0.0);
    check_near("chebyshev empty", Distance::chebyshev({}, {}), 0.0, 0.0);
    check_true("hamming empty", Distance::hamming(std::vector<float>{}, std::vector<float>{}) == 0);
    check_near("norm_hamming empty", Distance::normalized_hamming({}, {}), 0.0, 0.0);
    check_throws<std::invalid_argument>("cosine empty throws", [] { Distance::cosine_similarity({}, {}); });

    // Non-SIMD-multiple & SIMD-multiple vector lengths
    unsigned seed = 5000;
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 257}) {
        std::vector<float> a = make_rand_tensor({n}, seed++).raw_data();
        std::vector<float> b = make_rand_tensor({n}, seed++).raw_data();
        double ref_l2 = 0.0, ref_l1 = 0.0, ref_linf = 0.0, ref_dot = 0.0, ref_na = 0.0, ref_nb = 0.0;
        for (int i = 0; i < n; ++i) {
            double ai = static_cast<double>(a[static_cast<std::size_t>(i)]);
            double bi = static_cast<double>(b[static_cast<std::size_t>(i)]);
            double d = ai - bi;
            ref_l2 += d * d;
            ref_l1 += std::fabs(d);
            ref_linf = std::max(ref_linf, std::fabs(d));
            ref_dot += ai * bi;
            ref_na += ai * ai;
            ref_nb += bi * bi;
        }
        ref_l2 = std::sqrt(ref_l2);
        double ref_cos = std::clamp(ref_dot / (std::sqrt(ref_na) * std::sqrt(ref_nb)), -1.0, 1.0);
        check_near("euclidean n=" + std::to_string(n), Distance::euclidean(a, b), ref_l2, 1e-12);
        check_near("manhattan n=" + std::to_string(n), Distance::manhattan(a, b), ref_l1, 1e-12);
        check_near("chebyshev n=" + std::to_string(n), Distance::chebyshev(a, b), ref_linf, 1e-12);
        check_near("cosine n=" + std::to_string(n), Distance::cosine_similarity(a, b), ref_cos, 1e-12);
    }

    // Bitwise hamming edge values
    check_true("hamming 0 vs 0", Distance::hamming(0ULL, 0ULL) == 0);
    check_true("hamming 0 vs ~0", Distance::hamming(0ULL, ~0ULL) == 64);
    check_true("hamming pattern", Distance::hamming(0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL) == 64);

    // Exhaustive DTW (n, m, window) grid vs textbook O(nm) reference
    for (int n : {1, 2, 5, 13, 31}) {
        std::vector<float> s1 = make_rand_tensor({n}, seed++).raw_data();
        for (int m : {1, 2, 5, 17, 29}) {
            std::vector<float> s2 = make_rand_tensor({m}, seed++).raw_data();
            for (int w : {-1, 0, 1, 2, 3, 7, 50}) {
                check_near("dtw(" + std::to_string(n) + "," + std::to_string(m) + ",w=" + std::to_string(w) + ")",
                           Distance::dtw(s1, s2, w), ref_dtw(s1, s2, w), 1e-12);
            }
        }
    }

    // Covariance (including > BLOCK=64 and 2x1 edge) & Mahalanobis
    for (auto [n, d] : std::vector<std::pair<int, int>>{{2, 1}, {3, 5}, {73, 19}, {135, 67}}) {
        Tensor S = make_rand_tensor({n, d}, seed++);
        Tensor cov = Distance::covariance(S);
        std::vector<double> mean(static_cast<std::size_t>(d), 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < d; ++j) mean[static_cast<std::size_t>(j)] += static_cast<double>(S.at({i, j}));
        for (int j = 0; j < d; ++j) mean[static_cast<std::size_t>(j)] /= n;
        for (int r = 0; r < d; ++r) {
            for (int c = r; c < d; ++c) {
                double acc = 0.0;
                for (int i = 0; i < n; ++i) {
                    acc += (static_cast<double>(S.at({i, r})) - mean[static_cast<std::size_t>(r)])
                         * (static_cast<double>(S.at({i, c})) - mean[static_cast<std::size_t>(c)]);
                }
                float ref_v = static_cast<float>(acc / (n - 1));
                check_near("cov[" + std::to_string(r) + "," + std::to_string(c) + "]", cov.at({r, c}), ref_v, 1e-6);
                check_near("cov sym", cov.at({c, r}), cov.at({r, c}), 0.0);
            }
        }

        // Make SPD and test Mahalanobis against textbook Cholesky + forward sub
        for (int i = 0; i < d; ++i) cov.raw_data()[static_cast<std::size_t>(i) * static_cast<std::size_t>(d) + static_cast<std::size_t>(i)] += 1.0f;
        std::vector<float> x = make_rand_tensor({d}, seed++).raw_data();
        std::vector<float> y = make_rand_tensor({d}, seed++).raw_data();
        std::vector<double> L(static_cast<std::size_t>(d) * static_cast<std::size_t>(d), 0.0);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = static_cast<double>(cov.at({i, j}));
                for (int k = 0; k < j; ++k) {
                    s -= L[static_cast<std::size_t>(i) * static_cast<std::size_t>(d) + static_cast<std::size_t>(k)]
                       * L[static_cast<std::size_t>(j) * static_cast<std::size_t>(d) + static_cast<std::size_t>(k)];
                }
                L[static_cast<std::size_t>(i) * static_cast<std::size_t>(d) + static_cast<std::size_t>(j)] =
                    (i == j) ? std::sqrt(s) : s / L[static_cast<std::size_t>(j) * static_cast<std::size_t>(d) + static_cast<std::size_t>(j)];
            }
        }
        std::vector<double> z(static_cast<std::size_t>(d));
        double sq = 0.0;
        for (int i = 0; i < d; ++i) {
            double s = static_cast<double>(x[static_cast<std::size_t>(i)]) - static_cast<double>(y[static_cast<std::size_t>(i)]);
            for (int k = 0; k < i; ++k) {
                s -= L[static_cast<std::size_t>(i) * static_cast<std::size_t>(d) + static_cast<std::size_t>(k)] * z[static_cast<std::size_t>(k)];
            }
            z[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * static_cast<std::size_t>(d) + static_cast<std::size_t>(i)];
            sq += z[static_cast<std::size_t>(i)] * z[static_cast<std::size_t>(i)];
        }
        check_near("mahalanobis d=" + std::to_string(d), Distance::mahalanobis(x, y, cov), std::sqrt(sq), 1e-12);
    }

    // Distance error paths
    check_throws<std::invalid_argument>("covariance n<2", [] { Distance::covariance(Tensor({1, 3})); });
    check_throws<std::invalid_argument>("covariance 1D", [] { Distance::covariance(Tensor({5})); });
    Tensor asym({2, 2});
    asym.at({0, 0}) = 2.0f; asym.at({0, 1}) = 1.0f; asym.at({1, 0}) = 0.0f; asym.at({1, 1}) = 2.0f;
    check_throws<std::invalid_argument>("mahalanobis asymmetric", [&] { Distance::mahalanobis({0, 0}, {1, 1}, asym); });
    check_throws<std::invalid_argument>("mahalanobis empty", [&] { Distance::mahalanobis({}, {}, asym); });
    check_throws<std::invalid_argument>("mahalanobis bad cov shape", [&] { Distance::mahalanobis({0, 0, 0}, {1, 1, 1}, asym); });
}

} // namespace

int main() {
    test_linear_parity_and_edges();
    test_neural_net_parity_and_edges();
    test_linear_regression_parity_and_edges();
    test_logistic_regression_parity_and_edges();
    test_conv2d_and_maxpool2d_edges();
    test_distance_parity_and_edges();

    std::cout << "\n" << (failures == 0 ? "All parity and edge-case tests passed." : "Parity/edge-case tests FAILED.")
              << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
