<p align="center"><img src=".github/banner.svg" width="100%" alt="CortexCPP: Machine learning from scratch in C++17" /></p>

# <img src="cortexcpp-icon-1024.png" alt="CortexCPP icon" width="44"> CortexCPP

![CortexCPP: deep learning from scratch in C++17, zero dependencies](cortexcpp-social-preview.png)

CortexCPP is a deep learning and machine learning library written from scratch in C++17, with no dependencies beyond the standard library.

It has two parts:

- **A layer framework** for designing CNN and MLP architectures. It builds a model from layers, infers shapes, rejects invalid stacks, and reports parameters and FLOPs. Layers run forward only, so these models cannot be trained yet.
- **Classic ML and neural-net modules** that work and train today: distance metrics, linear and logistic regression, gradient-based optimizers, and a small neural network with backprop.

The roadmap, and an honest account of what each part can and cannot do, is in [PLAN.md](PLAN.md).

## What's inside

### Layer framework

| Area | Contents |
| --- | --- |
| Tensor | `Tensor` (contiguous `float` storage, shape, strides, reshape) and `TensorUtils` (zeros, ones, random, mean, variance, min, max) |
| Layers | Linear, ReLU, LeakyReLU, Sigmoid, Tanh, GELU, Softmax, Flatten, Conv2D, MaxPool2D, BatchNorm1D/2D, Dropout. Conv, pooling, batch norm and dropout check shapes but don't run forward yet |
| Model | `sequential` stacks layers and runs `forward()` |
| Analysis | Shape inference, architecture validator, parameter counter, model summary, FLOPs (partial), architecture analyzer with suggestions |
| Builder | `LayerFactory` builds layers from strings such as `linear 128` or `conv 3 16 3` |

### ML and neural-net modules

| Module | Header | Contents |
| --- | --- | --- |
| Distances | [`Distance.hpp`](include/Distance.hpp) | Euclidean, Manhattan, Chebyshev, Minkowski, quaternion L1, cosine, Haversine, Hamming, Sørensen–Dice, Jaccard, Bhattacharyya, DTW, Mahalanobis |
| Linear regression | [`LinearRegression.hpp`](include/LinearRegression.hpp) | One variable via cov/var; R², SS_res, SS_tot; normal equation θ = (XᵀX)⁻¹Xᵀy (solved directly or by explicit inverse); batch gradient descent; feature standardization |
| Logistic regression | [`LogisticRegression.hpp`](include/LogisticRegression.hpp) | Sigmoid and logit; binary fit; confusion matrix, precision, recall, F1 and threshold sweeps; decision boundaries; one-vs-rest and softmax multiclass |
| Optimizers | [`Optimizer.hpp`](include/Optimizer.hpp) | SGD, Momentum (with the Sutskever et al. 2013 schedule), Nesterov, Adagrad, RMSProp, Adam (bias correction optional); exponential, step and 1/t learning-rate decay |
| Activations | [`Activations.hpp`](include/Activations.hpp) | Sigmoid, tanh, ReLU, identity, softmax, and their derivatives |
| Losses | [`Losses.hpp`](include/Losses.hpp) | MAE, MSE, Huber, hinge, binary and multiclass cross-entropy, each with its gradient |
| Neural net | [`NeuralNet.hpp`](include/NeuralNet.hpp) | Fully connected network with hand-written backprop, He/Xavier initialization, and mini-batch training with any optimizer above |
| Bias–variance | [`BiasVariance.hpp`](include/BiasVariance.hpp) | Splits test error into bias², variance and noise, with a polynomial-degree experiment |

A short example:

```cpp
#include "NeuralNet.hpp"
#include "Adam.hpp"

// Learn XOR: 2 inputs -> 4 tanh units -> 1 sigmoid output
NeuralNet net({2, 4, 1}, {Activations::Kind::Tanh, Activations::Kind::Sigmoid});
Optim::Adam opt(0.05);
std::vector<double> loss_per_epoch = net.train(X, Y, Losses::Kind::BinaryCrossEntropy, opt, 1000);
```

## Building

There is no CMake project yet. Compile a program together with the sources it uses, from the repo root:

```sh
clang++ -std=c++17 -O2 -Iinclude your_program.cpp src/*/*.cpp -o your_program
```

In VS Code, the **Build Active File** task does the same for the open file.

## Tests

Each file in `tests/` is a standalone program that prints `[PASS]` / `[FAIL]` lines. For example:

```sh
clang++ -std=c++17 -Iinclude tests/test_neural_net.cpp src/*/*.cpp -o test_neural_net && ./test_neural_net
```

| Test | Checks |
| --- | --- |
| `test_distance.cpp` | 57 |
| `test_linear_regression.cpp` | 65 |
| `test_logistic_regression.cpp` | 37 |
| `test_optimizers.cpp` | 47 |
| `test_neural_net.cpp` | 58 |

The neural-net test compares backprop against finite differences for every parameter. Several tests deliberately trigger errors to check they are reported, so a debugger set to break on C++ exceptions will pause at `__cxa_throw`. Press continue.

## Benchmark: normal equation vs gradient descent

[`benchmarks/bench_regression.cpp`](benchmarks/bench_regression.cpp) times both ways of fitting linear regression and writes CSV files to [`benchmarks/results/`](benchmarks/results/).

```sh
clang++ -std=c++17 -O2 -Iinclude benchmarks/bench_regression.cpp \
    src/regression/LinearRegression.cpp src/tensor/Tensor.cpp -o bench_regression && ./bench_regression
```

The normal equation costs O(n·d² + d³) and gradient descent O(T·n·d), where d = k + 1 columns and T is the number of iterations. On one machine, with n = 2000 samples:

| Features k | Normal equation | Gradient descent | GD iterations |
| ---: | ---: | ---: | ---: |
| 20 | 0.16 ms | 0.64 ms | 23 |
| 200 | 13.0 ms | 15.0 ms | 44 |
| 300 | 29.1 ms | 27.1 ms | 51 |
| 800 | 230 ms | 247 ms | 139 |

Gradient descent catches up around k = 300. As k approaches n, the problem becomes worse conditioned, so gradient descent needs more iterations and falls behind again. Both methods reach the same cost at every size.

## Roadmap

Next for the layer framework: real forward passes for conv, pooling, batch norm and dropout, then an autograd engine so those layers can train. See [PLAN.md](PLAN.md).

## License

See [LICENSE](LICENSE).
