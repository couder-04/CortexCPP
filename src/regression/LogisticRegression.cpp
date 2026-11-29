#include "LogisticRegression.hpp"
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

    double row_dot(const float* row, const std::vector<double>& theta){
        double s = 0.0;
        for(std::size_t j = 0; j < theta.size(); ++j) s += row[j] * theta[j];
        return s;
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
    double s = 0.0;
    for(int i = 0; i < n; ++i){
        double z = row_dot(Xd + static_cast<std::size_t>(i) * d, theta);
        // -[y log s(z) + (1-y) log(1-s(z))] = softplus(z) - y z, which never takes log(0).
        s += softplus(z) - y[i] * z;
    }
    return s / n;
}

LR::BinaryResult LR::fit_binary(const Tensor& X, const std::vector<int>& y, const LinearRegression::GDOptions& opt){
    check_design(X, y.size(), "fit_binary");
    check_options(opt, "fit_binary");
    for(int v : y) if(v != 0 && v != 1) throw std::invalid_argument("fit_binary: labels must be 0 or 1");

    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    const float* Xd = X.raw_data().data();

    BinaryResult res;
    res.theta.assign(d, 0.0);
    std::vector<double> err(n), grad(d);
    double prev = 0.0;

    for(int it = 0; ; ++it){
        double cost = 0.0;
        for(int i = 0; i < n; ++i){
            double z = row_dot(Xd + static_cast<std::size_t>(i) * d, res.theta);
            err[i] = sigmoid(z) - y[i];
            cost += softplus(z) - y[i] * z;
        }
        cost /= n;
        res.cost_history.push_back(cost);
        if(!std::isfinite(cost)) throw std::runtime_error("fit_binary: cost diverged; lower the learning rate");
        if(converged_now(it, prev, cost, opt.tolerance)){ res.converged = true; break; }
        if(it == opt.max_iters) break;
        prev = cost;

        std::fill(grad.begin(), grad.end(), 0.0);
        for(int i = 0; i < n; ++i){
            const float* row = Xd + static_cast<std::size_t>(i) * d;
            for(int j = 0; j < d; ++j) grad[j] += row[j] * err[i];
        }
        for(int j = 0; j < d; ++j) res.theta[j] -= opt.learning_rate * grad[j] / n;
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
    const float* Xd = X.raw_data().data();
    std::vector<double> p(n);
    for(int i = 0; i < n; ++i) p[i] = sigmoid(row_dot(Xd + static_cast<std::size_t>(i) * d, theta));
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
    double s = 0.0;
    for(std::size_t j = 0; j < x.size(); ++j) s += theta[j] * x[j];
    return s;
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
    std::vector<int> yc(labels.size());
    for(int c = 0; c < num_classes; ++c){
        for(std::size_t i = 0; i < labels.size(); ++i) yc[i] = labels[i] == c ? 1 : 0;
        thetas.push_back(fit_binary(X, yc, opt).theta);
    }
    return thetas;
}

std::vector<int> LR::predict_one_vs_rest(const Tensor& X, const std::vector<std::vector<double>>& thetas){
    if(thetas.empty()) throw std::invalid_argument("predict_one_vs_rest: no models");
    std::vector<std::vector<double>> probs;
    for(const auto& t : thetas) probs.push_back(predict_proba(X, t));
    std::vector<int> out(probs[0].size());
    for(std::size_t i = 0; i < out.size(); ++i){
        int best = 0;
        for(std::size_t c = 1; c < probs.size(); ++c) if(probs[c][i] > probs[best][i]) best = static_cast<int>(c);
        out[i] = best;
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
            mx = std::max(mx, p[c]);
        }
        double sum = 0.0;
        for(double& v : p){ v = std::exp(v - mx); sum += v; }
        for(double& v : p) v /= sum;
    }
}

LR::SoftmaxResult LR::fit_softmax(const Tensor& X, const std::vector<int>& labels, int num_classes,
                                  const LinearRegression::GDOptions& opt){
    check_design(X, labels.size(), "fit_softmax");
    check_labels(labels, num_classes, "fit_softmax");
    check_options(opt, "fit_softmax");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    const float* Xd = X.raw_data().data();

    SoftmaxResult res;
    res.theta.assign(num_classes, std::vector<double>(d, 0.0));
    std::vector<std::vector<double>> grad(num_classes, std::vector<double>(d));
    std::vector<double> p(num_classes);
    double prev = 0.0;

    for(int it = 0; ; ++it){
        for(auto& g : grad) std::fill(g.begin(), g.end(), 0.0);
        double cost = 0.0;
        for(int i = 0; i < n; ++i){
            const float* row = Xd + static_cast<std::size_t>(i) * d;
            softmax_row(row, res.theta, p);
            cost -= std::log(std::max(p[labels[i]], 1e-300));
            for(int c = 0; c < num_classes; ++c){
                double e = p[c] - (labels[i] == c ? 1.0 : 0.0);
                for(int j = 0; j < d; ++j) grad[c][j] += row[j] * e;
            }
        }
        cost /= n;
        res.cost_history.push_back(cost);
        if(!std::isfinite(cost)) throw std::runtime_error("fit_softmax: cost diverged; lower the learning rate");
        if(converged_now(it, prev, cost, opt.tolerance)){ res.converged = true; break; }
        if(it == opt.max_iters) break;
        prev = cost;

        for(int c = 0; c < num_classes; ++c)
            for(int j = 0; j < d; ++j) res.theta[c][j] -= opt.learning_rate * grad[c][j] / n;
        res.iterations = it + 1;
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
    std::vector<std::vector<double>> out(n, std::vector<double>(theta.size()));
    for(int i = 0; i < n; ++i) softmax_row(Xd + static_cast<std::size_t>(i) * d, theta, out[i]);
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
