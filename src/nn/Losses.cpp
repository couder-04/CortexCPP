#include "Losses.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace{
    constexpr double EPS = 1e-12;

    void check(const std::vector<double>& y, const std::vector<double>& yhat, const char* fn){
        if(y.size() != yhat.size()){
            throw std::invalid_argument(std::string(fn) + ": size mismatch ("
                + std::to_string(y.size()) + " vs " + std::to_string(yhat.size()) + ")");
        }
        if(y.empty()) throw std::invalid_argument(std::string(fn) + ": empty input");
    }

    double clip(double p){ return std::min(std::max(p, EPS), 1.0 - EPS); }
    double sign(double v){ return (v > 0) - (v < 0); }

    void check_hinge_labels(const std::vector<double>& y){
        for(double v : y) if(v != 1.0 && v != -1.0) throw std::invalid_argument("hinge: labels must be -1 or +1");
    }

    int samples_for(const std::vector<double>& y, int num_classes){
        if(num_classes < 2 || y.size() % num_classes != 0){
            throw std::invalid_argument("cross_entropy: size must be a multiple of num_classes (>= 2)");
        }
        return static_cast<int>(y.size()) / num_classes;
    }
}

double Losses::mae(const std::vector<double>& y, const std::vector<double>& yhat){
    check(y, yhat, "mae");
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i) s += std::fabs(yhat[i] - y[i]);
    return s / y.size();
}

double Losses::mse(const std::vector<double>& y, const std::vector<double>& yhat){
    check(y, yhat, "mse");
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i){ double r = yhat[i] - y[i]; s += r * r; }
    return s / y.size();
}

double Losses::huber(const std::vector<double>& y, const std::vector<double>& yhat, double delta){
    check(y, yhat, "huber");
    if(!(delta > 0.0)) throw std::invalid_argument("huber: delta must be > 0");
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i){
        double r = std::fabs(yhat[i] - y[i]);
        s += r <= delta ? 0.5 * r * r : delta * (r - 0.5 * delta);
    }
    return s / y.size();
}

double Losses::hinge(const std::vector<double>& y, const std::vector<double>& scores){
    check(y, scores, "hinge");
    check_hinge_labels(y);
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i) s += std::max(0.0, 1.0 - y[i] * scores[i]);
    return s / y.size();
}

double Losses::binary_cross_entropy(const std::vector<double>& y, const std::vector<double>& p){
    check(y, p, "binary_cross_entropy");
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i){
        double q = clip(p[i]);
        s -= y[i] * std::log(q) + (1.0 - y[i]) * std::log(1.0 - q);
    }
    return s / y.size();
}

double Losses::cross_entropy(const std::vector<double>& y, const std::vector<double>& p, int num_classes){
    check(y, p, "cross_entropy");
    int n = samples_for(y, num_classes);
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i) if(y[i] != 0.0) s -= y[i] * std::log(clip(p[i]));
    return s / n;
}

double Losses::value(const Loss& loss, const std::vector<double>& y, const std::vector<double>& yhat, int num_classes){
    switch(loss.kind){
        case Kind::MAE:                return mae(y, yhat);
        case Kind::MSE:                return mse(y, yhat);
        case Kind::Huber:              return huber(y, yhat, loss.huber_delta);
        case Kind::Hinge:              return hinge(y, yhat);
        case Kind::BinaryCrossEntropy: return binary_cross_entropy(y, yhat);
        case Kind::CrossEntropy:       return cross_entropy(y, yhat, num_classes);
    }
    throw std::invalid_argument("Losses::value: unknown loss");
}

std::vector<double> Losses::gradient(const Loss& loss, const std::vector<double>& y, const std::vector<double>& yhat,
                                     int num_classes){
    check(y, yhat, "Losses::gradient");
    const double n = static_cast<double>(y.size());
    std::vector<double> g(y.size());
    switch(loss.kind){
        case Kind::MAE:
            for(std::size_t i = 0; i < g.size(); ++i) g[i] = sign(yhat[i] - y[i]) / n;
            break;
        case Kind::MSE:
            for(std::size_t i = 0; i < g.size(); ++i) g[i] = 2.0 * (yhat[i] - y[i]) / n;
            break;
        case Kind::Huber:
            if(!(loss.huber_delta > 0.0)) throw std::invalid_argument("huber: delta must be > 0");
            for(std::size_t i = 0; i < g.size(); ++i){
                double r = yhat[i] - y[i];
                g[i] = (std::fabs(r) <= loss.huber_delta ? r : loss.huber_delta * sign(r)) / n;
            }
            break;
        case Kind::Hinge:
            check_hinge_labels(y);
            for(std::size_t i = 0; i < g.size(); ++i) g[i] = (y[i] * yhat[i] < 1.0 ? -y[i] : 0.0) / n;
            break;
        case Kind::BinaryCrossEntropy:
            for(std::size_t i = 0; i < g.size(); ++i){
                double q = clip(yhat[i]);
                g[i] = (q - y[i]) / (q * (1.0 - q) * n);
            }
            break;
        case Kind::CrossEntropy: {
            int samples = samples_for(y, num_classes);
            for(std::size_t i = 0; i < g.size(); ++i) g[i] = -y[i] / (clip(yhat[i]) * samples);
            break;
        }
    }
    return g;
}

std::string Losses::name(Kind k){
    switch(k){
        case Kind::MAE: return "MAE";
        case Kind::MSE: return "MSE";
        case Kind::Huber: return "Huber";
        case Kind::Hinge: return "Hinge";
        case Kind::BinaryCrossEntropy: return "BinaryCrossEntropy";
        case Kind::CrossEntropy: return "CrossEntropy";
    }
    return "?";
}
