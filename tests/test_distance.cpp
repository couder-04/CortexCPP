#include "Distance.hpp"
#include "Tensor.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>

static int failures = 0;

static void check(const char* name, double got, double expected, double tol = 1e-6){
    bool ok = (std::isinf(expected) && got == expected) || std::fabs(got - expected) <= tol;
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << ": got " << got << ", expected " << expected << "\n";
    if(!ok) ++failures;
}

static void check_throws(const char* name, const std::function<void()>& fn){
    bool threw = false;
    try{ fn(); } catch(const std::invalid_argument&){ threw = true; }
    std::cout << (threw ? "[PASS] " : "[FAIL] ") << name << " throws invalid_argument\n";
    if(!threw) ++failures;
}

int main(){
    std::vector<float> a = {1, 2, 3};
    std::vector<float> b = {4, 6, 3};

    std::cout << "--- Lp family ---\n";
    check("euclidean", Distance::euclidean(a, b), 5.0);
    check("manhattan", Distance::manhattan(a, b), 7.0);
    check("cityblock", Distance::cityblock(a, b), 7.0);
    check("taxicab", Distance::taxicab(a, b), 7.0);
    check("chebyshev", Distance::chebyshev(a, b), 4.0);
    check("minkowski p=1", Distance::minkowski(a, b, 1), 7.0);
    check("minkowski p=2", Distance::minkowski(a, b, 2), 5.0);
    check("minkowski p=3", Distance::minkowski(a, b, 3), std::cbrt(27.0 + 64.0));
    check("minkowski p=inf", Distance::minkowski(a, b, INFINITY), 4.0);
    check_throws("size mismatch", []{ Distance::euclidean({1, 2}, {1}); });
    check_throws("minkowski p=0", []{ Distance::minkowski({1}, {2}, 0); });

    std::cout << "\n--- Quaternions (L1) ---\n";
    Distance::Quaternion q1{1, 0, 0, 0};
    Distance::Quaternion q2{0, 1, 0, 0};
    Distance::Quaternion neg_q1{-1, 0, 0, 0};
    check("l1_norm", Distance::l1_norm({1, -2, 3, -4}), 10.0);
    check("quaternion_l1", Distance::quaternion_l1(q1, q2), 2.0);
    check("quaternion_l1 q vs -q", Distance::quaternion_l1(q1, neg_q1), 2.0);
    check("rotation_l1 q vs -q", Distance::quaternion_rotation_l1(q1, neg_q1), 0.0);

    std::cout << "\n--- Cosine ---\n";
    check("cosine_similarity orthogonal", Distance::cosine_similarity({1, 0}, {0, 1}), 0.0);
    check("cosine_similarity parallel", Distance::cosine_similarity({1, 2}, {2, 4}), 1.0);
    check("cosine_similarity opposite", Distance::cosine_similarity({1, 1}, {-1, -1}), -1.0);
    check("cosine_distance orthogonal", Distance::cosine_distance({1, 0}, {0, 1}), 1.0);
    check_throws("cosine zero vector", []{ Distance::cosine_similarity({0, 0}, {1, 1}); });

    std::cout << "\n--- Haversine ---\n";
    check("same point", Distance::haversine(10, 20, 10, 20), 0.0);
    // Quarter of the equator: pi/2 * R
    check("equator 90 deg", Distance::haversine(0, 0, 0, 90), M_PI / 2 * Distance::EARTH_RADIUS_KM, 1e-6);
    check("pole to pole", Distance::haversine(90, 0, -90, 0), M_PI * Distance::EARTH_RADIUS_KM, 1e-6);
    // London -> Paris, roughly 343.5 km
    check("London-Paris (km)", Distance::haversine(51.5074, -0.1278, 48.8566, 2.3522), 343.5, 1.0);
    check_throws("bad latitude", []{ Distance::haversine(91, 0, 0, 0); });

    std::cout << "\n--- Hamming ---\n";
    check("hamming vectors", Distance::hamming(std::vector<float>{1, 0, 1, 1}, std::vector<float>{1, 1, 0, 1}), 2.0);
    check("hamming strings", Distance::hamming(std::string("karolin"), std::string("kathrin")), 3.0);
    check("hamming bits", Distance::hamming(0b1011101ULL, 0b1001001ULL), 2.0);
    check("normalized hamming", Distance::normalized_hamming({1, 0, 1, 1}, {1, 1, 0, 1}), 0.5);
    check_throws("hamming length mismatch", []{ Distance::hamming(std::string("ab"), std::string("abc")); });

    std::cout << "\n--- Sorensen-Dice ---\n";
    std::set<int> s1 = {1, 2, 3, 4};
    std::set<int> s2 = {3, 4, 5};
    check("dice index (sets)", Distance::sorensen_dice_index(s1, s2), 2.0 * 2 / 7);
    check("dice distance (sets)", Distance::sorensen_dice_distance(s1, s2), 1.0 - 4.0 / 7);
    using V = std::vector<float>;
    check("dice index (binary)", Distance::sorensen_dice_index(V{1, 1, 0, 1}, V{1, 0, 0, 1}), 2.0 * 2 / 5);
    check("dice both empty", Distance::sorensen_dice_index(std::set<int>{}, std::set<int>{}), 1.0);

    std::cout << "\n--- Jaccard ---\n";
    check("jaccard index (sets)", Distance::jaccard_index(s1, s2), 2.0 / 5);
    check("jaccard distance (sets)", Distance::jaccard_distance(s1, s2), 3.0 / 5);
    check("jaccard index (binary)", Distance::jaccard_index(V{1, 1, 0, 1}, V{1, 0, 0, 1}), 2.0 / 3);
    check("jaccard disjoint", Distance::jaccard_distance(std::set<int>{1}, std::set<int>{2}), 1.0);

    std::cout << "\n--- Bhattacharyya ---\n";
    check("BC identical", Distance::bhattacharyya_coefficient({0.2f, 0.3f, 0.5f}, {0.2f, 0.3f, 0.5f}), 1.0, 1e-6);
    check("distance identical", Distance::bhattacharyya_distance({0.2f, 0.3f, 0.5f}, {0.2f, 0.3f, 0.5f}), 0.0, 1e-6);
    check("BC unnormalised input", Distance::bhattacharyya_coefficient({1, 1}, {2, 2}), 1.0, 1e-6);
    check("BC {.5,.5} vs {1,0}", Distance::bhattacharyya_coefficient({0.5f, 0.5f}, {1, 0}), std::sqrt(0.5), 1e-6);
    check("distance disjoint", Distance::bhattacharyya_distance({1, 0}, {0, 1}), INFINITY);
    check_throws("negative probability", []{ Distance::bhattacharyya_distance({-1, 2}, {1, 1}); });

    std::cout << "\n--- DTW ---\n";
    check("dtw identical", Distance::dtw({1, 2, 3}, {1, 2, 3}), 0.0);
    // Same shape, one sample repeated: warping absorbs it
    check("dtw time-shifted", Distance::dtw({1, 2, 3}, {1, 1, 2, 3}), 0.0);
    check("dtw simple", Distance::dtw({0, 0, 0}, {1, 1, 1}), 3.0);
    // Hand-computed: a={1,3,4}, b={1,2,4}: path (1,1)(3,2)(4,4) -> 0+1+0
    check("dtw hand example", Distance::dtw({1, 3, 4}, {1, 2, 4}), 1.0);
    // window=0 forces the diagonal: equals the L1 distance for equal-length sequences
    check("dtw window 0", Distance::dtw({1, 2, 3, 4}, {2, 2, 2, 2}, 0), 4.0);
    check("dtw window 0 unequal lengths still reaches end", Distance::dtw({1, 2, 3}, {1, 2, 3, 3}, 0), 0.0);
    check_throws("dtw empty", []{ Distance::dtw({}, {1}); });

    std::cout << "\n--- Mahalanobis ---\n";
    Tensor I({2, 2});
    I.at({0, 0}) = 1; I.at({1, 1}) = 1;
    check("identity cov == euclidean", Distance::mahalanobis({0, 0}, {3, 4}, I), 5.0);

    Tensor diag({2, 2});
    diag.at({0, 0}) = 4; diag.at({1, 1}) = 9;
    check("diagonal cov", Distance::mahalanobis({0, 0}, {2, 3}, diag), std::sqrt(2.0), 1e-6);

    Tensor full({2, 2});
    full.at({0, 0}) = 2; full.at({0, 1}) = 1;
    full.at({1, 0}) = 1; full.at({1, 1}) = 2;
    // inv = 1/3 * [[2,-1],[-1,2]]; diff=(1,1): (2-1-1+2)/3 = 2/3
    check("correlated cov", Distance::mahalanobis({0, 0}, {1, 1}, full), std::sqrt(2.0 / 3.0), 1e-6);

    Tensor samples({4, 2});
    float pts[4][2] = {{0, 0}, {2, 0}, {0, 2}, {2, 2}};
    for(int i = 0; i < 4; ++i) for(int j = 0; j < 2; ++j) samples.at({i, j}) = pts[i][j];
    Tensor cov = Distance::covariance(samples);
    check("covariance [0][0]", cov.at({0, 0}), 4.0 / 3.0, 1e-6);
    check("covariance [0][1]", cov.at({0, 1}), 0.0, 1e-6);

    Tensor singular({2, 2});
    singular.at({0, 0}) = 1; singular.at({0, 1}) = 1;
    singular.at({1, 0}) = 1; singular.at({1, 1}) = 1;
    check_throws("singular cov", [&]{ Distance::mahalanobis({0, 0}, {1, 1}, singular); });

    std::cout << "\n" << (failures == 0 ? "All distance tests passed." : "Some distance tests FAILED.")
              << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
