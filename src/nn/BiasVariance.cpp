#include "BiasVariance.hpp"
#include "LinearRegression.hpp"
#include <random>
#include <stdexcept>

namespace{
    void check_preds(const std::vector<std::vector<double>>& p, const std::vector<double>& f){
        if(p.empty() || f.empty()) throw std::invalid_argument("BiasVariance: need at least one round and one test point");
        for(const auto& row : p){
            if(row.size() != f.size()) throw std::invalid_argument("BiasVariance: every round must predict every test point");
        }
    }
}

BiasVariance::Decomposition BiasVariance::decompose(const std::vector<std::vector<double>>& p,
                                                    const std::vector<double>& f, double noise_variance){
    check_preds(p, f);
    if(noise_variance < 0.0) throw std::invalid_argument("BiasVariance::decompose: noise_variance must be >= 0");
    const std::size_t R = p.size(), M = f.size();
    Decomposition d;
    for(std::size_t j = 0; j < M; ++j){
        double mean = 0.0;
        for(std::size_t r = 0; r < R; ++r) mean += p[r][j];
        mean /= R;
        double var = 0.0;
        for(std::size_t r = 0; r < R; ++r){ double e = p[r][j] - mean; var += e * e; }
        d.bias_squared += (mean - f[j]) * (mean - f[j]);
        d.variance += var / R;
    }
    d.bias_squared /= M;
    d.variance /= M;
    d.noise = noise_variance;
    d.expected_error = d.bias_squared + d.variance + d.noise;
    return d;
}

double BiasVariance::mse_vs_truth(const std::vector<std::vector<double>>& p, const std::vector<double>& f){
    check_preds(p, f);
    double s = 0.0;
    for(const auto& row : p)
        for(std::size_t j = 0; j < f.size(); ++j) s += (row[j] - f[j]) * (row[j] - f[j]);
    return s / (p.size() * f.size());
}

Tensor BiasVariance::chebyshev_features(const std::vector<double>& x, int degree){
    if(x.empty()) throw std::invalid_argument("chebyshev_features: no points");
    if(degree < 0) throw std::invalid_argument("chebyshev_features: degree must be >= 0");
    const int n = static_cast<int>(x.size());
    Tensor X({n, degree + 1});
    float* D = X.raw_data().data();
    for(int i = 0; i < n; ++i){
        float* row = D + static_cast<std::size_t>(i) * (degree + 1);
        // Recurrence T_0 = 1, T_1 = x, T_{k+1} = 2x T_k - T_{k-1}
        double t_prev = 1.0, t = x[i];
        row[0] = 1.0f;
        if(degree >= 1) row[1] = static_cast<float>(t);
        for(int k = 2; k <= degree; ++k){
            double t_next = 2.0 * x[i] * t - t_prev;
            t_prev = t;
            t = t_next;
            row[k] = static_cast<float>(t);
        }
    }
    return X;
}

BiasVariance::PolyResult BiasVariance::polynomial_experiment(int degree, int n_train, int rounds, double noise_sd,
                                                             const std::vector<double>& x_test,
                                                             const std::function<double(double)>& f, unsigned seed){
    if(degree + 1 > n_train) throw std::invalid_argument("polynomial_experiment: need n_train >= degree + 1");
    if(rounds < 2) throw std::invalid_argument("polynomial_experiment: need at least 2 rounds to measure variance");
    if(noise_sd < 0.0) throw std::invalid_argument("polynomial_experiment: noise_sd must be >= 0");

    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> ux(-1.0, 1.0);
    std::normal_distribution<double> noise(0.0, noise_sd > 0.0 ? noise_sd : 1.0);
    auto draw_noise = [&]{ return noise_sd > 0.0 ? noise(gen) : 0.0; };

    std::vector<double> f_test(x_test.size());
    for(std::size_t j = 0; j < x_test.size(); ++j) f_test[j] = f(x_test[j]);
    Tensor X_test = chebyshev_features(x_test, degree);

    PolyResult res;
    res.degree = degree;
    std::vector<std::vector<double>> preds;
    for(int r = 0; r < rounds; ++r){
        std::vector<double> xs(n_train);
        std::vector<float> ys(n_train);
        for(int i = 0; i < n_train; ++i){
            xs[i] = ux(gen);
            ys[i] = static_cast<float>(f(xs[i]) + draw_noise());
        }
        Tensor X_train = chebyshev_features(xs, degree);
        std::vector<double> theta = LinearRegression::fit_normal_equation(X_train, ys);

        res.train_mse += LinearRegression::ss_res(ys, LinearRegression::predict(X_train, theta)) / n_train;
        std::vector<double> yhat = LinearRegression::predict(X_test, theta);
        double test = 0.0;
        for(std::size_t j = 0; j < yhat.size(); ++j){
            double y = f_test[j] + draw_noise();
            test += (yhat[j] - y) * (yhat[j] - y);
        }
        res.test_mse += test / yhat.size();
        preds.push_back(std::move(yhat));
    }
    res.train_mse /= rounds;
    res.test_mse /= rounds;
    res.d = decompose(preds, f_test, noise_sd * noise_sd);
    return res;
}
