#pragma once
#include "Tensor.hpp"
#include <cstddef>
#include <set>
#include <string>
#include <vector>

// Distance and similarity measures.
//
// Vector functions take std::vector<float>; for a Tensor pass t.raw_data().
// All accumulation is done in double and results are returned as double.
// Every function throws std::invalid_argument on mismatched sizes or invalid input.
//
// Note: not every measure here is a true metric (identity, symmetry, triangle inequality).
//  - Cosine distance, Sorensen-Dice distance, Bhattacharyya distance and DTW
//    break the triangle inequality. They are still widely used as dissimilarities.

namespace Distance{

    // ---- Lp family ----
    double euclidean(const std::vector<float>& a, const std::vector<float>& b);   // L2
    double manhattan(const std::vector<float>& a, const std::vector<float>& b);   // L1
    double cityblock(const std::vector<float>& a, const std::vector<float>& b);   // alias of manhattan
    double taxicab(const std::vector<float>& a, const std::vector<float>& b);     // alias of manhattan
    double chebyshev(const std::vector<float>& a, const std::vector<float>& b);   // L-infinity
    // p >= 1 gives a metric; p = INFINITY gives chebyshev. 0 < p < 1 is allowed but is not a metric.
    double minkowski(const std::vector<float>& a, const std::vector<float>& b, double p);

    // ---- Quaternions (L1 norm) ----
    struct Quaternion{
        double w, x, y, z;
    };
    double l1_norm(const Quaternion& q);                                  // |w|+|x|+|y|+|z|
    double quaternion_l1(const Quaternion& a, const Quaternion& b);       // ||a - b||_1
    // q and -q are the same rotation, so this returns min(||a-b||_1, ||a+b||_1).
    double quaternion_rotation_l1(const Quaternion& a, const Quaternion& b);

    // ---- Angular ----
    double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b); // in [-1, 1]
    double cosine_distance(const std::vector<float>& a, const std::vector<float>& b);   // 1 - similarity

    // ---- Geographic ----
    constexpr double EARTH_RADIUS_KM = 6371.0088; // mean Earth radius
    // Latitude/longitude in degrees; result is in the units of `radius`.
    double haversine(double lat1, double lon1, double lat2, double lon2,
                     double radius = EARTH_RADIUS_KM);

    // ---- Hamming ----
    // Number of positions at which equal-length inputs differ.
    std::size_t hamming(const std::vector<float>& a, const std::vector<float>& b);
    std::size_t hamming(const std::string& a, const std::string& b);
    std::size_t hamming(unsigned long long a, unsigned long long b); // differing bits
    // Fraction of differing positions, in [0, 1]. Empty inputs give 0.
    double normalized_hamming(const std::vector<float>& a, const std::vector<float>& b);

    // ---- Set overlap ----
    // NOTE: with brace literals, name the type to pick an overload,
    // e.g. jaccard_index(std::vector<float>{1,0,1}, std::vector<float>{1,1,0}).
    // Vector versions treat any non-zero entry as "present" (binary vectors).
    // Two empty sets are defined as identical (index 1, distance 0).
    double sorensen_dice_index(const std::vector<float>& a, const std::vector<float>& b);
    double sorensen_dice_index(const std::set<int>& a, const std::set<int>& b);
    double sorensen_dice_distance(const std::vector<float>& a, const std::vector<float>& b);
    double sorensen_dice_distance(const std::set<int>& a, const std::set<int>& b);

    double jaccard_index(const std::vector<float>& a, const std::vector<float>& b);
    double jaccard_index(const std::set<int>& a, const std::set<int>& b);
    double jaccard_distance(const std::vector<float>& a, const std::vector<float>& b);
    double jaccard_distance(const std::set<int>& a, const std::set<int>& b);

    // ---- Probability distributions ----
    // Inputs must be non-negative with a positive sum; they are normalised to sum to 1.
    double bhattacharyya_coefficient(const std::vector<float>& p, const std::vector<float>& q); // in [0, 1]
    double bhattacharyya_distance(const std::vector<float>& p, const std::vector<float>& q);    // -ln(BC), INFINITY if disjoint

    // ---- Sequences ----
    // Dynamic time warping with |a_i - b_j| cost. Sequences may differ in length.
    // window < 0 means unconstrained; otherwise a Sakoe-Chiba band of that half-width.
    double dtw(const std::vector<float>& a, const std::vector<float>& b, int window = -1);

    // ---- Statistical ----
    // Sample covariance (n-1 denominator). samples is a 2D tensor of shape {n_samples, n_features}.
    Tensor covariance(const Tensor& samples);
    // sqrt((x-y)^T * cov^-1 * (x-y)). cov is a 2D {d, d} tensor that must be symmetric positive definite.
    double mahalanobis(const std::vector<float>& x, const std::vector<float>& y, const Tensor& cov);
}
