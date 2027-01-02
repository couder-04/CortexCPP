#include "LogisticRegression.hpp"
#include "detail/SimdKernels.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace LR = LogisticRegression;

namespace{
    void check_design(const Tensor& X, std::size_t n_labels, const char* fn){
        if(X.get_shape().size() != 2){
            throw std::invalid_argument(std::string(fn) + ": X must be a 2D tensor of shape {n, k+1}");
        }
        if(static_cast<std::size_t>(X.get_shape()[0]) != n_labels){
            throw std::invalid_argument(std::string(fn) + ": X has " + std::to_string(X.get_shape()[0])
                + " rows but there are " + std::to_string(n_labels) + " labels");
        }
        if(n_labels == 0) throw std::invalid_argument(std::string(fn) + ": no samples");
    }

    void check_options(const LinearRegression::GDOptions& opt, const char* fn){
        if(!(opt.learning_rate > 0.0)) throw std::invalid_argument(std::string(fn) + ": learning_rate must be > 0");
        if(opt.max_iters < 0) throw std::invalid_argument(std::string(fn) + ": max_iters must be >= 0");
    }

    // log(1 + e^z) without overflow.
    double softplus(double z){
        return z > 0 ? z + std::log1p(std::exp(-z)) : std::log1p(std::exp(z));
    }

    // Computes sigmoid(z) - y and binary cross-entropy contribution with a single exp().
    double sigmoid_err_and_loss(double z, int y, double& err){
        if(z >= 0.0){
            double e = std::exp(-z);
            double p = 1.0 / (1.0 + e);
            err = p - y;
            return (z + std::log1p(e)) - y * z;
        }
        double e = std::exp(z);
        double p = e / (1.0 + e);
        err = p - y;
        return std::log1p(e) - y * z;
    }

    double row_dot(const float* row, const std::vector<double>& theta){
        return cortex_simd::dot_f32_f64(row, theta.data(), theta.size());
    }

    bool converged_now(int it, double prev, double cost, double tol){
        return it > 0 && std::fabs(prev - cost) <= tol * std::max(1.0, prev);
    }

    double safe_div(double a, double b){ return b == 0.0 ? 0.0 : a / b; }
}

// ---------------- Sigmoid ----------------

double LR::sigmoid(double z){
    // Two forms so exp() never overflows.
    if(z >= 0){
        return 1.0 / (1.0 + std::exp(-z));
    }
    double e = std::exp(z);
    return e / (1.0 + e);
}

std::vector<double> LR::sigmoid(const std::vector<double>& z){
    std::vector<double> out(z.size());
    for(std::size_t i = 0; i < z.size(); ++i) out[i] = sigmoid(z[i]);
    return out;
}

double LR::logit(double p){
    if(!(p > 0.0 && p < 1.0)) throw std::invalid_argument("logit: p must be in (0, 1)");
    return std::log(p / (1.0 - p));
}

// ---------------- Binary classification ----------------

double LR::binary_cross_entropy(const Tensor& X, const std::vector<int>& y, const std::vector<double>& theta){
    check_design(X, y.size(), "binary_cross_entropy");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    if(static_cast<int>(theta.size()) != d) throw std::invalid_argument("binary_cross_entropy: theta size mismatch");
    const float* Xd = X.raw_data().data();
    const double* th = theta.data();
    const std::size_t ds = static_cast<std::size_t>(d);
    double s = 0.0;
    int i = 0;
    for(; i + 3 < n; i += 4){
        const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
        double z0, z1, z2, z3;
        cortex_simd::dot4_f32_f64(r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds, th, ds, z0, z1, z2, z3);
        s += (softplus(z0) - y[static_cast<std::size_t>(i)] * z0)
           + (softplus(z1) - y[static_cast<std::size_t>(i + 1)] * z1)
           + (softplus(z2) - y[static_cast<std::size_t>(i + 2)] * z2)
           + (softplus(z3) - y[static_cast<std::size_t>(i + 3)] * z3);
    }
    for(; i < n; ++i){
        double z = cortex_simd::dot_f32_f64(Xd + static_cast<std::size_t>(i) * ds, th, ds);
        // -[y log s(z) + (1-y) log(1-s(z))] = softplus(z) - y z, which never takes log(0).
        s += softplus(z) - y[static_cast<std::size_t>(i)] * z;
    }
    return s / n;
}

LR::BinaryResult LR::fit_binary(const Tensor& X, const std::vector<int>& y, const LinearRegression::GDOptions& opt){
    check_design(X, y.size(), "fit_binary");
    check_options(opt, "fit_binary");
    for(int v : y) if(v != 0 && v != 1) throw std::invalid_argument("fit_binary: labels must be 0 or 1");

    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    const std::size_t ds = static_cast<std::size_t>(d);
    const float* Xd = X.raw_data().data();
    const int* yd = y.data();
    const double inv_n = 1.0 / static_cast<double>(n);
    const double neg_lr_over_n = -opt.learning_rate * inv_n;

    BinaryResult res;
    res.theta.assign(ds, 0.0);
    std::vector<double> grad(ds, 0.0);
    double prev = 0.0;

    for(int it = 0; ; ++it){
        const bool need_grad = (it < opt.max_iters);
        double cost = 0.0;
        if(need_grad) std::fill(grad.begin(), grad.end(), 0.0);

        if(it == 0){
            // Initial theta = 0 -> z = 0, sigmoid(0) = 0.5, softplus(0) = ln(2).
            cost = std::log(2.0);
            if(need_grad){
                int i = 0;
                for(; i + 3 < n; i += 4){
                    const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
                    cortex_simd::axpy4_f32_f64(grad.data(), r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds,
                                               0.5 - yd[i], 0.5 - yd[i + 1], 0.5 - yd[i + 2], 0.5 - yd[i + 3], ds);
                }
                for(; i < n; ++i){
                    cortex_simd::axpy_f32_f64(grad.data(), Xd + static_cast<std::size_t>(i) * ds, 0.5 - yd[i], ds);
                }
            }
        } else {
            const double* th = res.theta.data();
            int i = 0;
            if(need_grad){
                for(; i + 3 < n; i += 4){
                    const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
                    const float* r1 = r0 + ds;
                    const float* r2 = r1 + ds;
                    const float* r3 = r2 + ds;
                    double z0, z1, z2, z3;
                    cortex_simd::dot4_f32_f64(r0, r1, r2, r3, th, ds, z0, z1, z2, z3);
                    double e0, e1, e2, e3;
                    cost += sigmoid_err_and_loss(z0, yd[i], e0)
                          + sigmoid_err_and_loss(z1, yd[i + 1], e1)
                          + sigmoid_err_and_loss(z2, yd[i + 2], e2)
                          + sigmoid_err_and_loss(z3, yd[i + 3], e3);
                    cortex_simd::axpy4_f32_f64(grad.data(), r0, r1, r2, r3, e0, e1, e2, e3, ds);
                }
                for(; i < n; ++i){
                    const float* row = Xd + static_cast<std::size_t>(i) * ds;
                    double z = cortex_simd::dot_f32_f64(row, th, ds);
                    double e = 0.0;
                    cost += sigmoid_err_and_loss(z, yd[i], e);
                    cortex_simd::axpy_f32_f64(grad.data(), row, e, ds);
                }
            } else {
                for(; i + 3 < n; i += 4){
                    const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
                    double z0, z1, z2, z3;
                    cortex_simd::dot4_f32_f64(r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds, th, ds, z0, z1, z2, z3);
                    cost += (softplus(z0) - yd[i] * z0)
                          + (softplus(z1) - yd[i + 1] * z1)
                          + (softplus(z2) - yd[i + 2] * z2)
                          + (softplus(z3) - yd[i + 3] * z3);
                }
                for(; i < n; ++i){
                    double z = cortex_simd::dot_f32_f64(Xd + static_cast<std::size_t>(i) * ds, th, ds);
                    cost += softplus(z) - yd[i] * z;
                }
            }
            cost *= inv_n;
        }

        res.cost_history.push_back(cost);
        if(!std::isfinite(cost)) throw std::runtime_error("fit_binary: cost diverged; lower the learning rate");
        if(converged_now(it, prev, cost, opt.tolerance)){ res.converged = true; break; }
        if(it == opt.max_iters) break;
        prev = cost;

        cortex_simd::axpy_f64(res.theta.data(), grad.data(), neg_lr_over_n, ds);
        res.iterations = it + 1;
    }
    return res;
}

std::vector<double> LR::predict_proba(const Tensor& X, const std::vector<double>& theta){
    if(X.get_shape().size() != 2 || X.get_shape()[1] != static_cast<int>(theta.size())){
        throw std::invalid_argument("predict_proba: X must be {n, k+1} with k+1 == theta size");
    }
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    const std::size_t ds = static_cast<std::size_t>(d);
    const float* Xd = X.raw_data().data();
    const double* th = theta.data();
    std::vector<double> p(static_cast<std::size_t>(n));
    int i = 0;
    for(; i + 3 < n; i += 4){
        const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
        double z0, z1, z2, z3;
        cortex_simd::dot4_f32_f64(r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds, th, ds, z0, z1, z2, z3);
        p[static_cast<std::size_t>(i)]     = sigmoid(z0);
        p[static_cast<std::size_t>(i + 1)] = sigmoid(z1);
        p[static_cast<std::size_t>(i + 2)] = sigmoid(z2);
        p[static_cast<std::size_t>(i + 3)] = sigmoid(z3);
    }
    for(; i < n; ++i){
        p[static_cast<std::size_t>(i)] = sigmoid(cortex_simd::dot_f32_f64(Xd + static_cast<std::size_t>(i) * ds, th, ds));
    }
    return p;
}

std::vector<int> LR::predict_class(const Tensor& X, const std::vector<double>& theta, double threshold){
    if(!(threshold >= 0.0 && threshold <= 1.0)) throw std::invalid_argument("predict_class: threshold must be in [0, 1]");
    std::vector<double> p = predict_proba(X, theta);
    std::vector<int> out(p.size());
    for(std::size_t i = 0; i < p.size(); ++i) out[i] = p[i] >= threshold ? 1 : 0;
    return out;
}

// ---------------- Thresholds ----------------

double LR::Confusion::accuracy() const { return safe_div(tp + tn, tp + tn + fp + fn); }
double LR::Confusion::precision() const { return safe_div(tp, tp + fp); }
double LR::Confusion::recall() const { return safe_div(tp, tp + fn); }
double LR::Confusion::fpr() const { return safe_div(fp, fp + tn); }
double LR::Confusion::f1() const {
    double p = precision(), r = recall();
    return safe_div(2 * p * r, p + r);
}

LR::Confusion LR::confusion_at(const std::vector<int>& y, const std::vector<double>& proba, double threshold){
    if(y.size() != proba.size()) throw std::invalid_argument("confusion_at: size mismatch");
    Confusion c;
    for(std::size_t i = 0; i < y.size(); ++i){
        bool pred = proba[i] >= threshold;
        if(y[i] == 1) (pred ? c.tp : c.fn)++;
        else          (pred ? c.fp : c.tn)++;
    }
    return c;
}

std::vector<LR::ThresholdRow> LR::threshold_sweep(const std::vector<int>& y, const std::vector<double>& proba,
                                                  const std::vector<double>& thresholds){
    std::vector<ThresholdRow> rows;
    rows.reserve(thresholds.size());
    for(double t : thresholds) rows.push_back({t, confusion_at(y, proba, t)});
    return rows;
}

double LR::best_f1_threshold(const std::vector<int>& y, const std::vector<double>& proba,
                             const std::vector<double>& thresholds){
    if(thresholds.empty()) throw std::invalid_argument("best_f1_threshold: no candidate thresholds");
    double best_t = thresholds.front(), best_f1 = -1.0;
    for(const auto& row : threshold_sweep(y, proba, thresholds)){
        if(row.c.f1() > best_f1){ best_f1 = row.c.f1(); best_t = row.threshold; }
    }
    return best_t;
}

// ---------------- Class boundary ----------------

double LR::decision_value(const std::vector<double>& theta, const std::vector<double>& x){
    if(theta.size() != x.size()) throw std::invalid_argument("decision_value: size mismatch");
    return cortex_simd::dot_f64(theta.data(), x.data(), x.size());
}

double LR::boundary_x2(const std::vector<double>& theta, double x1, double threshold){
    if(theta.size() != 3) throw std::invalid_argument("boundary_x2: needs a 2-feature model (3 weights)");
    if(theta[2] == 0.0) throw std::invalid_argument("boundary_x2: theta2 is 0, the boundary is vertical");
    return (logit(threshold) - theta[0] - theta[1] * x1) / theta[2];
}

double LR::pairwise_boundary_x2(const std::vector<double>& a, const std::vector<double>& b, double x1){
    if(a.size() != 3 || b.size() != 3) throw std::invalid_argument("pairwise_boundary_x2: needs 2-feature models");
    double w0 = a[0] - b[0], w1 = a[1] - b[1], w2 = a[2] - b[2];
    if(w2 == 0.0) throw std::invalid_argument("pairwise_boundary_x2: boundary is vertical");
    return -(w0 + w1 * x1) / w2;
}

// ---------------- Multiclass: one-vs-rest ----------------

namespace{
    void check_labels(const std::vector<int>& labels, int num_classes, const char* fn){
        if(num_classes < 2) throw std::invalid_argument(std::string(fn) + ": need at least 2 classes");
        for(int v : labels){
            if(v < 0 || v >= num_classes){
                throw std::invalid_argument(std::string(fn) + ": label " + std::to_string(v) + " out of range");
            }
        }
    }
}

std::vector<std::vector<double>> LR::fit_one_vs_rest(const Tensor& X, const std::vector<int>& labels,
                                                     int num_classes, const LinearRegression::GDOptions& opt){
    check_design(X, labels.size(), "fit_one_vs_rest");
    check_labels(labels, num_classes, "fit_one_vs_rest");
    std::vector<std::vector<double>> thetas;
    thetas.reserve(static_cast<std::size_t>(num_classes));
    std::vector<int> yc(labels.size());
    for(int c = 0; c < num_classes; ++c){
        for(std::size_t i = 0; i < labels.size(); ++i) yc[i] = labels[i] == c ? 1 : 0;
        thetas.push_back(fit_binary(X, yc, opt).theta);
    }
    return thetas;
}

std::vector<int> LR::predict_one_vs_rest(const Tensor& X, const std::vector<std::vector<double>>& thetas){
    if(thetas.empty()) throw std::invalid_argument("predict_one_vs_rest: no models");
    if(X.get_shape().size() != 2){
        throw std::invalid_argument("predict_proba: X must be {n, k+1} with k+1 == theta size");
    }
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    for(const auto& t : thetas){
        if(static_cast<int>(t.size()) != d){
            throw std::invalid_argument("predict_proba: X must be {n, k+1} with k+1 == theta size");
        }
    }
    const float* Xd = X.raw_data().data();
    const std::size_t ds = static_cast<std::size_t>(d);
    const std::size_t C = thetas.size();
    std::vector<int> out(static_cast<std::size_t>(n));
    for(int i = 0; i < n; ++i){
        const float* row = Xd + static_cast<std::size_t>(i) * ds;
        int best = 0;
        double best_p = sigmoid(row_dot(row, thetas[0]));
        for(std::size_t c = 1; c < C; ++c){
            double p = sigmoid(row_dot(row, thetas[c]));
            if(p > best_p){ best_p = p; best = static_cast<int>(c); }
        }
        out[static_cast<std::size_t>(i)] = best;
    }
    return out;
}

// ---------------- Multiclass: softmax ----------------

namespace{
    // Fills p with softmax(theta_c^T x) for one row; subtracting the max keeps exp() finite.
    void softmax_row(const float* row, const std::vector<std::vector<double>>& theta, std::vector<double>& p){
        double mx = -INFINITY;
        for(std::size_t c = 0; c < theta.size(); ++c){
            p[c] = row_dot(row, theta[c]);
            if(p[c] > mx) mx = p[c];
        }
        double sum = 0.0;
        for(double& v : p){ v = std::exp(v - mx); sum += v; }
        const double inv_sum = 1.0 / sum;
        for(double& v : p) v *= inv_sum;
    }

    void softmax_inplace(double* p, int C){
        double mx = p[0];
        for(int c = 1; c < C; ++c) if(p[c] > mx) mx = p[c];
        double sum = 0.0;
        for(int c = 0; c < C; ++c){ p[c] = std::exp(p[c] - mx); sum += p[c]; }
        const double inv_sum = 1.0 / sum;
        for(int c = 0; c < C; ++c) p[c] *= inv_sum;
    }
}

LR::SoftmaxResult LR::fit_softmax(const Tensor& X, const std::vector<int>& labels, int num_classes,
                                  const LinearRegression::GDOptions& opt){
    check_design(X, labels.size(), "fit_softmax");
    check_labels(labels, num_classes, "fit_softmax");
    check_options(opt, "fit_softmax");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    const std::size_t ds = static_cast<std::size_t>(d);
    const std::size_t cs = static_cast<std::size_t>(num_classes);
    const float* Xd = X.raw_data().data();
    const int* ld = labels.data();
    const double inv_n = 1.0 / static_cast<double>(n);
    const double neg_lr_over_n = -opt.learning_rate * inv_n;

    SoftmaxResult res;
    std::vector<double> theta_flat(cs * ds, 0.0);
    std::vector<double> grad_flat(cs * ds, 0.0);
    std::vector<double> pbuf(4 * cs, 0.0);
    double prev = 0.0;

    for(int it = 0; ; ++it){
        const bool need_grad = (it < opt.max_iters);
        if(need_grad) std::fill(grad_flat.begin(), grad_flat.end(), 0.0);
        double cost = 0.0;

        int i = 0;
        for(; i + 3 < n; i += 4){
            const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
            const float* r1 = r0 + ds;
            const float* r2 = r1 + ds;
            const float* r3 = r2 + ds;
            double* p0 = pbuf.data();
            double* p1 = p0 + cs;
            double* p2 = p1 + cs;
            double* p3 = p2 + cs;
            for(int c = 0; c < num_classes; ++c){
                const double* tc = &theta_flat[static_cast<std::size_t>(c) * ds];
                cortex_simd::dot4_f32_f64(r0, r1, r2, r3, tc, ds, p0[c], p1[c], p2[c], p3[c]);
            }
            softmax_inplace(p0, num_classes);
            softmax_inplace(p1, num_classes);
            softmax_inplace(p2, num_classes);
            softmax_inplace(p3, num_classes);
            cost -= std::log(std::max(p0[ld[i]], 1e-300))
                  + std::log(std::max(p1[ld[i + 1]], 1e-300))
                  + std::log(std::max(p2[ld[i + 2]], 1e-300))
                  + std::log(std::max(p3[ld[i + 3]], 1e-300));
            if(need_grad){
                for(int c = 0; c < num_classes; ++c){
                    const double e0 = p0[c] - (ld[i] == c ? 1.0 : 0.0);
                    const double e1 = p1[c] - (ld[i + 1] == c ? 1.0 : 0.0);
                    const double e2 = p2[c] - (ld[i + 2] == c ? 1.0 : 0.0);
                    const double e3 = p3[c] - (ld[i + 3] == c ? 1.0 : 0.0);
                    cortex_simd::axpy4_f32_f64(&grad_flat[static_cast<std::size_t>(c) * ds],
                                               r0, r1, r2, r3, e0, e1, e2, e3, ds);
                }
            }
        }
        for(; i < n; ++i){
            const float* row = Xd + static_cast<std::size_t>(i) * ds;
            double* p0 = pbuf.data();
            for(int c = 0; c < num_classes; ++c){
                p0[c] = cortex_simd::dot_f32_f64(row, &theta_flat[static_cast<std::size_t>(c) * ds], ds);
            }
            softmax_inplace(p0, num_classes);
            cost -= std::log(std::max(p0[ld[i]], 1e-300));
            if(need_grad){
                for(int c = 0; c < num_classes; ++c){
                    const double e = p0[c] - (ld[i] == c ? 1.0 : 0.0);
                    cortex_simd::axpy_f32_f64(&grad_flat[static_cast<std::size_t>(c) * ds], row, e, ds);
                }
            }
        }
        cost *= inv_n;
        res.cost_history.push_back(cost);
        if(!std::isfinite(cost)) throw std::runtime_error("fit_softmax: cost diverged; lower the learning rate");
        if(converged_now(it, prev, cost, opt.tolerance)){ res.converged = true; break; }
        if(it == opt.max_iters) break;
        prev = cost;

        cortex_simd::axpy_f64(theta_flat.data(), grad_flat.data(), neg_lr_over_n, cs * ds);
        res.iterations = it + 1;
    }

    res.theta.assign(cs, std::vector<double>(ds));
    for(int c = 0; c < num_classes; ++c){
        const double* src = &theta_flat[static_cast<std::size_t>(c) * ds];
        std::copy(src, src + ds, res.theta[static_cast<std::size_t>(c)].begin());
    }
    return res;
}

std::vector<std::vector<double>> LR::predict_proba_softmax(const Tensor& X,
                                                           const std::vector<std::vector<double>>& theta){
    if(theta.empty()) throw std::invalid_argument("predict_proba_softmax: no class weights");
    if(X.get_shape().size() != 2 || X.get_shape()[1] != static_cast<int>(theta[0].size())){
        throw std::invalid_argument("predict_proba_softmax: X must be {n, k+1} matching theta");
    }
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    const float* Xd = X.raw_data().data();
    std::vector<std::vector<double>> out(static_cast<std::size_t>(n), std::vector<double>(theta.size()));
    for(int i = 0; i < n; ++i) softmax_row(Xd + static_cast<std::size_t>(i) * static_cast<std::size_t>(d), theta, out[static_cast<std::size_t>(i)]);
    return out;
}

std::vector<int> LR::predict_softmax(const Tensor& X, const std::vector<std::vector<double>>& theta){
    auto probs = predict_proba_softmax(X, theta);
    std::vector<int> out(probs.size());
    for(std::size_t i = 0; i < probs.size(); ++i){
        out[i] = static_cast<int>(std::max_element(probs[i].begin(), probs[i].end()) - probs[i].begin());
    }
    return out;
}

double LR::accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred){
    if(y_true.size() != y_pred.size() || y_true.empty()) throw std::invalid_argument("accuracy: size mismatch or empty");
    int ok = 0;
    for(std::size_t i = 0; i < y_true.size(); ++i) ok += y_true[i] == y_pred[i];
    return static_cast<double>(ok) / y_true.size();
}
