# Change log — 2026-11-29

Everything added or changed in this session, for review. Nothing in the existing `Layer` / `sequential` framework was modified apart from the `<cmath>` fix below.

All new tests pass with no compiler warnings (264 checks across 5 programs).

---

## 1. Distance metrics

Files: `include/Distance.hpp`, `src/distance/Distance.cpp`, `tests/test_distance.cpp` (57 checks)

Namespace `Distance`. Vector functions take `std::vector<float>` (pass `tensor.raw_data()` for a `Tensor`) and return `double`. Bad input throws `std::invalid_argument`.

| Measure | Functions |
| --- | --- |
| Euclidean | `euclidean` |
| Manhattan / city block / taxicab | `manhattan`, `cityblock`, `taxicab` |
| Chebyshev | `chebyshev` |
| Minkowski | `minkowski(a, b, p)`; `p = INFINITY` gives Chebyshev |
| Quaternion L1 | `Quaternion` struct, `l1_norm`, `quaternion_l1`, `quaternion_rotation_l1` (treats q and −q as the same rotation) |
| Cosine | `cosine_similarity`, `cosine_distance` |
| Haversine | `haversine(lat1, lon1, lat2, lon2, radius)`, degrees in, km by default |
| Hamming | `hamming` for vectors, strings and integer bits; `normalized_hamming` |
| Sørensen–Dice | `sorensen_dice_index`, `sorensen_dice_distance` for `std::set<int>` or 0/1 vectors |
| Jaccard | `jaccard_index`, `jaccard_distance`, same inputs |
| Bhattacharyya | `bhattacharyya_coefficient`, `bhattacharyya_distance` (inputs normalised to sum to 1) |
| Dynamic time warping | `dtw(a, b, window)`, optional Sakoe–Chiba band |
| Mahalanobis | `mahalanobis(x, y, cov)` via Cholesky, plus `covariance(samples)` |

Review notes:
- With brace literals, Dice and Jaccard need the type spelled out (`std::vector<float>{...}`), because `{...}` also matches `std::set<int>`.
- Cosine distance, Dice distance, Bhattacharyya distance and DTW are not true metrics (they break the triangle inequality). The header says so.

---

## 2. Linear regression

Files: `include/LinearRegression.hpp`, `src/regression/LinearRegression.cpp`, `tests/test_linear_regression.cpp` (65 checks)

Namespace `LinearRegression`.

- **One variable:** `fit_simple(x, y)` → `{theta0, theta1}` with θ₁ = cov(x, y) / var(x), θ₀ = ȳ − θ₁x̄. Helpers `mean`, `variance`, `covariance`.
- **R²:** `ss_res`, `ss_tot`, `r2_score` (throws when y is constant).
- **Many variables:** `add_bias_column()` builds the n × (k+1) design matrix.
  - `fit_normal_equation()` solves (XᵀX)θ = Xᵀy by Gaussian elimination.
  - `fit_normal_equation_inverse()` computes θ = (XᵀX)⁻¹XᵀY step by step.
- **Matrix helpers:** `transpose`, `matmul`, `inverse` (Gauss–Jordan).
- **Gradient descent:** `fit_gradient_descent(X, y, GDOptions)` → θ, cost per iteration, iteration count, converged flag. Throws `std::runtime_error` if the cost diverges. `mse_cost()` is J(θ) = 1/(2n)·Σ(Xθ − y)².
- **Scaling:** `standardize()` returns z-scored features with their means and standard deviations.

Review notes:
- Hot loops read `Tensor::raw_data()` directly, because `Tensor::at({i, j})` allocates a vector on every call.
- Matrix maths runs in `double`. `transpose` / `matmul` / `inverse` return `Tensor` (float), so their results carry float rounding.

---

## 3. Logistic regression

Files: `include/LogisticRegression.hpp`, `src/regression/LogisticRegression.cpp`, `tests/test_logistic_regression.cpp` (37 checks)

Namespace `LogisticRegression`. Reuses `LinearRegression::GDOptions` and `add_bias_column`.

- **Sigmoid:** overflow-safe `sigmoid`, and `logit` (its inverse).
- **Binary:** `fit_binary` (gradient descent on cross-entropy), `binary_cross_entropy`, `predict_proba`, `predict_class(threshold)`.
- **Thresholds:** `Confusion` (accuracy, precision, recall, false-positive rate, F1), `confusion_at`, `threshold_sweep`, `best_f1_threshold`.
- **Class boundary:** `decision_value`, `boundary_x2` (the line θᵀx = logit(threshold) for 2-feature models).
- **Multiclass:** `fit_one_vs_rest` / `predict_one_vs_rest`, and softmax regression `fit_softmax` / `predict_proba_softmax` / `predict_softmax`. `pairwise_boundary_x2` gives the boundary between two classes. `accuracy` helper.

---

## 4. Optimizers

Files:
- New: `include/Optimizer.hpp`, `include/Nesterov.hpp`, `include/Adagrad.hpp`, `include/RMSProp.hpp`, `src/optim/Optimizer.cpp`, `src/optim/Nesterov.cpp`, `src/optim/Adagrad.cpp`, `src/optim/RMSProp.cpp`
- Previously empty, now filled: `include/SGD.hpp`, `include/Momentum.hpp`, `include/Adam.hpp`, `src/optim/SGD.cpp`, `src/optim/Momentum.cpp`, `src/optim/Adam.cpp`
- Test: `tests/test_optimizers.cpp` (47 checks)

Namespace `Optim`. Every optimizer derives from `Optimizer` and works on a flat `std::vector<double>` of parameters: `opt.step(params, grads)`.

| Optimizer | Update |
| --- | --- |
| `SGD` | θ ← θ − lr·g |
| `Momentum` | v ← βv − lr·g; θ ← θ + v. `use_sutskever_schedule(beta_max)` applies β_t = min(1 − 2^(−1 − log₂(⌊t/250⌋ + 1)), β_max) |
| `Nesterov` | Look-ahead momentum, written so it only needs the gradient at the current params (the PyTorch / Keras form). `true_params()` recovers θ |
| `Adagrad` | Running sum of g²; step lr·g / (√G + ε) |
| `RMSProp` | Decaying average of g² |
| `Adam` | First and second moments, with bias correction m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ). It can be switched off |

Learning-rate schedules (`set_schedule`): `constant_lr`, `exponential_decay` (smooth or staircase), `exponential_decay_continuous`, `step_decay`, `inverse_time_decay`.

Review notes:
- A test confirms the Nesterov rewrite matches textbook look-ahead NAG to 1e-12, with and without the Sutskever schedule.
- RMSProp with a constant rate bounces around the minimum at about ±lr/2. The test checks that, and that exponential decay fixes it.
- These are separate from the framework's planned optimizers in PLAN.md, which need a parameter list from `sequential`.

---

## 5. Neural net

Files: `include/Activations.hpp`, `include/Losses.hpp`, `include/NeuralNet.hpp`, `include/BiasVariance.hpp`, `src/nn/Activations.cpp`, `src/nn/Losses.cpp`, `src/nn/NeuralNet.cpp`, `src/nn/BiasVariance.cpp`, `tests/test_neural_net.cpp` (58 checks)

- **Activations** (namespace `Activations`): sigmoid, tanh, ReLU, identity, softmax, each with its derivative.
- **Losses** (namespace `Losses`): MAE, MSE, Huber (δ), hinge (labels ±1), binary cross-entropy, multiclass cross-entropy. `value()` and `gradient()` dispatch on `Losses::Kind`.
- **NeuralNet:** a fully connected network.
  - `NeuralNet({in, hidden..., out}, {activations...})`, with He init for ReLU layers and Xavier for the rest.
  - `forward`, `predict`, `loss`, `gradients` (backprop), `train_step`, and `train` (mini-batch, any `Optim::Optimizer`).
  - All parameters live in one flat vector.
  - Sigmoid + BCE and softmax + cross-entropy use the stable fused gradient (a − y)/N. Softmax with any other loss uses its full Jacobian.
- **Bias–variance** (namespace `BiasVariance`): `decompose()` gives bias², variance, noise and expected error. `polynomial_experiment()` fits polynomials of a chosen degree to many noisy resamples, using `chebyshev_features()` so high degrees stay well conditioned.

Review notes:
- This is separate from the `Layer` / `sequential` classes, which are still forward-only. PLAN.md plans an autograd engine before adding `backward()` to them, so they were left alone.
- The gradient check compares backprop with finite differences for every parameter across 7 activation and loss pairings. It shifts parameters by 0.05 first to stay off the ReLU kink at z = 0 (biases start at 0).

---

## 6. Benchmark: normal equation vs gradient descent

Files: `benchmarks/bench_regression.cpp`, `benchmarks/results/sweep_features.csv`, `benchmarks/results/sweep_samples.csv`, `benchmarks/results/gd_convergence.csv`

The program times both fits as features k grow (n = 2000) and as samples n grow (k = 20), using the best of 7 runs with `-O2`. It also records gradient descent's cost above the optimum per iteration for α ∈ {0.01, 0.05, 0.2, 0.8}.

Findings (one machine):
- Gradient descent first beats the normal equation at k = 300 (27.1 ms vs 29.1 ms).
- It falls behind again at k = 800 because its iterations climb from about 20 to 139 as k approaches n.
- Against samples, both grow linearly, with gradient descent about 3.5× slower at k = 20.
- Both reach the same cost at every size.

---

## 7. Changes to existing files

- `src/layers/Sigmoid.cpp`, `src/layers/Softmax.cpp`, `src/layers/Tanh.cpp`: added `#include <cmath>`. They used `exp` / `tanh` without it, which broke building all of `src/` together. `GELU.cpp` already includes `math.h` and was left as is.
- `README.md`: rewritten to describe the layer framework and the new modules, building, tests, the benchmark and the roadmap.

---

## Not included in this commit

- `.DS_Store` changes (macOS metadata, already modified before this session).
- `tests/test_distance` and `tests/test_linear_regression`: compiled programs produced by the VS Code build task.
