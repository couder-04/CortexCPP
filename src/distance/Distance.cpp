#include "Distance.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace{
    void check_same_size(const std::vector<float>& a, const std::vector<float>& b, const char* fn){
        if(a.size() != b.size()){
            throw std::invalid_argument(std::string(fn) + ": vectors must have the same size ("
                + std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")");
        }
    }

    void check_non_empty(const std::vector<float>& a, const char* fn){
        if(a.empty()){
            throw std::invalid_argument(std::string(fn) + ": vectors must not be empty");
        }
    }

    constexpr double PI = 3.14159265358979323846;
    double deg_to_rad(double d){ return d * PI / 180.0; }

    // Counts |A ∩ B|, |A|, |B| for binary vectors (non-zero = present).
    void binary_counts(const std::vector<float>& a, const std::vector<float>& b,
                       std::size_t& both, std::size_t& in_a, std::size_t& in_b){
        both = in_a = in_b = 0;
        for(std::size_t i = 0; i < a.size(); ++i){
            bool pa = a[i] != 0.0f;
            bool pb = b[i] != 0.0f;
            in_a += pa;
            in_b += pb;
            both += (pa && pb);
        }
    }

    std::size_t set_intersection_size(const std::set<int>& a, const std::set<int>& b){
        std::size_t n = 0;
        auto ia = a.begin();
        auto ib = b.begin();
        while(ia != a.end() && ib != b.end()){ // both sets are sorted
            if(*ia < *ib) ++ia;
            else if(*ib < *ia) ++ib;
            else { ++n; ++ia; ++ib; }
        }
        return n;
    }

    double dice_from_counts(std::size_t both, std::size_t na, std::size_t nb){
        if(na + nb == 0) return 1.0;
        return 2.0 * static_cast<double>(both) / static_cast<double>(na + nb);
    }

    double jaccard_from_counts(std::size_t both, std::size_t na, std::size_t nb){
        std::size_t uni = na + nb - both;
        if(uni == 0) return 1.0;
        return static_cast<double>(both) / static_cast<double>(uni);
    }

    double checked_sum(const std::vector<float>& p, const char* fn){
        double s = 0.0;
        for(float v : p){
            if(v < 0.0f || !std::isfinite(v)){
                throw std::invalid_argument(std::string(fn) + ": distribution entries must be finite and non-negative");
            }
            s += v;
        }
        if(s <= 0.0){
            throw std::invalid_argument(std::string(fn) + ": distribution must have a positive sum");
        }
        return s;
    }
}

// ---------------- Lp family ----------------

double Distance::euclidean(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "euclidean");
    double s = 0.0;
    for(std::size_t i = 0; i < a.size(); ++i){
        double d = static_cast<double>(a[i]) - b[i];
        s += d * d;
    }
    return std::sqrt(s);
}

double Distance::manhattan(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "manhattan");
    double s = 0.0;
    for(std::size_t i = 0; i < a.size(); ++i){
        s += std::fabs(static_cast<double>(a[i]) - b[i]);
    }
    return s;
}

double Distance::cityblock(const std::vector<float>& a, const std::vector<float>& b){ return manhattan(a, b); }
double Distance::taxicab(const std::vector<float>& a, const std::vector<float>& b){ return manhattan(a, b); }

double Distance::chebyshev(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "chebyshev");
    double m = 0.0;
    for(std::size_t i = 0; i < a.size(); ++i){
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return m;
}

double Distance::minkowski(const std::vector<float>& a, const std::vector<float>& b, double p){
    check_same_size(a, b, "minkowski");
    if(std::isnan(p) || p <= 0.0){
        throw std::invalid_argument("minkowski: p must be > 0");
    }
    if(std::isinf(p)) return chebyshev(a, b);
    if(p == 1.0) return manhattan(a, b);
    if(p == 2.0) return euclidean(a, b);

    double s = 0.0;
    for(std::size_t i = 0; i < a.size(); ++i){
        s += std::pow(std::fabs(static_cast<double>(a[i]) - b[i]), p);
    }
    return std::pow(s, 1.0 / p);
}

// ---------------- Quaternions ----------------

double Distance::l1_norm(const Quaternion& q){
    return std::fabs(q.w) + std::fabs(q.x) + std::fabs(q.y) + std::fabs(q.z);
}

double Distance::quaternion_l1(const Quaternion& a, const Quaternion& b){
    return l1_norm({a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z});
}

double Distance::quaternion_rotation_l1(const Quaternion& a, const Quaternion& b){
    double minus = quaternion_l1(a, b);
    double plus  = l1_norm({a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z});
    return std::min(minus, plus);
}

// ---------------- Angular ----------------

double Distance::cosine_similarity(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "cosine_similarity");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for(std::size_t i = 0; i < a.size(); ++i){
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if(na == 0.0 || nb == 0.0){
        throw std::invalid_argument("cosine_similarity: undefined for a zero vector");
    }
    double c = dot / (std::sqrt(na) * std::sqrt(nb));
    return std::clamp(c, -1.0, 1.0); // guard against rounding just outside [-1, 1]
}

double Distance::cosine_distance(const std::vector<float>& a, const std::vector<float>& b){
    return 1.0 - cosine_similarity(a, b);
}

// ---------------- Geographic ----------------

double Distance::haversine(double lat1, double lon1, double lat2, double lon2, double radius){
    if(lat1 < -90.0 || lat1 > 90.0 || lat2 < -90.0 || lat2 > 90.0){
        throw std::invalid_argument("haversine: latitude must be in [-90, 90] degrees");
    }
    if(radius <= 0.0){
        throw std::invalid_argument("haversine: radius must be > 0");
    }
    double phi1 = deg_to_rad(lat1);
    double phi2 = deg_to_rad(lat2);
    double dphi = deg_to_rad(lat2 - lat1);
    double dlam = deg_to_rad(lon2 - lon1);

    double s1 = std::sin(dphi / 2.0);
    double s2 = std::sin(dlam / 2.0);
    double h  = s1 * s1 + std::cos(phi1) * std::cos(phi2) * s2 * s2;
    h = std::clamp(h, 0.0, 1.0); // rounding can push antipodal points past 1
    return 2.0 * radius * std::asin(std::sqrt(h));
}

// ---------------- Hamming ----------------

std::size_t Distance::hamming(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "hamming");
    std::size_t n = 0;
    for(std::size_t i = 0; i < a.size(); ++i) n += (a[i] != b[i]);
    return n;
}

std::size_t Distance::hamming(const std::string& a, const std::string& b){
    if(a.size() != b.size()){
        throw std::invalid_argument("hamming: strings must have the same length");
    }
    std::size_t n = 0;
    for(std::size_t i = 0; i < a.size(); ++i) n += (a[i] != b[i]);
    return n;
}

std::size_t Distance::hamming(unsigned long long a, unsigned long long b){
    unsigned long long x = a ^ b;
    std::size_t n = 0;
    while(x){ x &= x - 1; ++n; } // clears the lowest set bit each step
    return n;
}

double Distance::normalized_hamming(const std::vector<float>& a, const std::vector<float>& b){
    std::size_t n = hamming(a, b);
    if(a.empty()) return 0.0;
    return static_cast<double>(n) / static_cast<double>(a.size());
}

// ---------------- Set overlap ----------------

double Distance::sorensen_dice_index(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "sorensen_dice_index");
    std::size_t both, na, nb;
    binary_counts(a, b, both, na, nb);
    return dice_from_counts(both, na, nb);
}

double Distance::sorensen_dice_index(const std::set<int>& a, const std::set<int>& b){
    return dice_from_counts(set_intersection_size(a, b), a.size(), b.size());
}

double Distance::sorensen_dice_distance(const std::vector<float>& a, const std::vector<float>& b){
    return 1.0 - sorensen_dice_index(a, b);
}

double Distance::sorensen_dice_distance(const std::set<int>& a, const std::set<int>& b){
    return 1.0 - sorensen_dice_index(a, b);
}

double Distance::jaccard_index(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "jaccard_index");
    std::size_t both, na, nb;
    binary_counts(a, b, both, na, nb);
    return jaccard_from_counts(both, na, nb);
}

double Distance::jaccard_index(const std::set<int>& a, const std::set<int>& b){
    return jaccard_from_counts(set_intersection_size(a, b), a.size(), b.size());
}

double Distance::jaccard_distance(const std::vector<float>& a, const std::vector<float>& b){
    return 1.0 - jaccard_index(a, b);
}

double Distance::jaccard_distance(const std::set<int>& a, const std::set<int>& b){
    return 1.0 - jaccard_index(a, b);
}

// ---------------- Probability distributions ----------------

double Distance::bhattacharyya_coefficient(const std::vector<float>& p, const std::vector<float>& q){
    check_same_size(p, q, "bhattacharyya_coefficient");
    check_non_empty(p, "bhattacharyya_coefficient");
    double sp = checked_sum(p, "bhattacharyya_coefficient");
    double sq = checked_sum(q, "bhattacharyya_coefficient");

    double bc = 0.0;
    for(std::size_t i = 0; i < p.size(); ++i){
        bc += std::sqrt((p[i] / sp) * (q[i] / sq));
    }
    return std::min(bc, 1.0);
}

double Distance::bhattacharyya_distance(const std::vector<float>& p, const std::vector<float>& q){
    double bc = bhattacharyya_coefficient(p, q);
    if(bc <= 0.0) return std::numeric_limits<double>::infinity(); // no overlap
    if(bc >= 1.0) return 0.0;                                     // avoid -0 from -log(1)
    return -std::log(bc);
}

// ---------------- Sequences ----------------

double Distance::dtw(const std::vector<float>& a, const std::vector<float>& b, int window){
    if(a.empty() || b.empty()){
        throw std::invalid_argument("dtw: sequences must not be empty");
    }
    const long n = static_cast<long>(a.size());
    const long m = static_cast<long>(b.size());

    // A band narrower than the length difference cannot reach the end cell.
    long w = (window < 0) ? std::max(n, m) : std::max<long>(window, std::labs(n - m));

    const double INF = std::numeric_limits<double>::infinity();
    // Two rolling rows of the (n+1) x (m+1) cost matrix, so memory is O(m).
    std::vector<double> prev(m + 1, INF), curr(m + 1, INF);
    prev[0] = 0.0;

    for(long i = 1; i <= n; ++i){
        std::fill(curr.begin(), curr.end(), INF);
        long j_lo = std::max<long>(1, i - w);
        long j_hi = std::min<long>(m, i + w);
        for(long j = j_lo; j <= j_hi; ++j){
            double cost = std::fabs(static_cast<double>(a[i - 1]) - b[j - 1]);
            double best = std::min({prev[j], curr[j - 1], prev[j - 1]}); // insert, delete, match
            curr[j] = cost + best;
        }
        std::swap(prev, curr);
    }
    return prev[m];
}

// ---------------- Statistical ----------------

Tensor Distance::covariance(const Tensor& samples){
    const auto& shape = samples.get_shape();
    if(shape.size() != 2){
        throw std::invalid_argument("covariance: samples must be a 2D tensor {n_samples, n_features}");
    }
    const int n = shape[0];
    const int d = shape[1];
    if(n < 2){
        throw std::invalid_argument("covariance: need at least 2 samples");
    }

    std::vector<double> mean(d, 0.0);
    for(int i = 0; i < n; ++i)
        for(int j = 0; j < d; ++j)
            mean[j] += samples.at({i, j});
    for(int j = 0; j < d; ++j) mean[j] /= n;

    Tensor cov({d, d});
    for(int r = 0; r < d; ++r){
        for(int c = r; c < d; ++c){
            double s = 0.0;
            for(int i = 0; i < n; ++i){
                s += (samples.at({i, r}) - mean[r]) * (samples.at({i, c}) - mean[c]);
            }
            float v = static_cast<float>(s / (n - 1));
            cov.at({r, c}) = v;
            cov.at({c, r}) = v;
        }
    }
    return cov;
}

double Distance::mahalanobis(const std::vector<float>& x, const std::vector<float>& y, const Tensor& cov){
    check_same_size(x, y, "mahalanobis");
    check_non_empty(x, "mahalanobis");
    const int d = static_cast<int>(x.size());
    const auto& shape = cov.get_shape();
    if(shape.size() != 2 || shape[0] != d || shape[1] != d){
        throw std::invalid_argument("mahalanobis: cov must be a {d, d} tensor matching the vector size");
    }

    // Cholesky factorisation cov = L * L^T (fails unless cov is symmetric positive definite).
    std::vector<double> L(static_cast<std::size_t>(d) * d, 0.0);
    for(int i = 0; i < d; ++i){
        for(int j = 0; j <= i; ++j){
            if(std::fabs(cov.at({i, j}) - cov.at({j, i})) > 1e-5 * (1.0 + std::fabs(cov.at({i, j})))){
                throw std::invalid_argument("mahalanobis: covariance matrix must be symmetric");
            }
            double s = cov.at({i, j});
            for(int k = 0; k < j; ++k) s -= L[i * d + k] * L[j * d + k];
            if(i == j){
                if(s <= 0.0){
                    throw std::invalid_argument("mahalanobis: covariance matrix must be positive definite");
                }
                L[i * d + i] = std::sqrt(s);
            } else {
                L[i * d + j] = s / L[j * d + j];
            }
        }
    }

    // Solve L z = (x - y) by forward substitution; then distance = ||z||_2.
    // (x-y)^T cov^-1 (x-y) = (L^-1 (x-y))^T (L^-1 (x-y)), so no explicit inverse is needed.
    std::vector<double> z(d);
    double sq = 0.0;
    for(int i = 0; i < d; ++i){
        double s = static_cast<double>(x[i]) - y[i];
        for(int k = 0; k < i; ++k) s -= L[i * d + k] * z[k];
        z[i] = s / L[i * d + i];
        sq += z[i] * z[i];
    }
    return std::sqrt(sq);
}
