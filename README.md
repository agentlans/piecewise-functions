# Piecewise Functions

A lightweight, dependency-free Python library for evaluating, composing, integrating, and plotting **piecewise constant** and **piecewise linear** functions. Designed for high performance and numerical accuracy, it is ideal for simulations, data analysis, and signal processing.

## 🚀 Key Features

* **Robust Math:** Full support for Piecewise Constant and Piecewise Linear functions.
* **High Performance:** Optimized for both scalar and batched evaluations.
* **Calculus Ready:** Compute exact antiderivatives for piecewise constant functions.
* **Flexible Composition:** Compose multiple functions using standard operations (sum, max, etc.) or standard functional composition ( $f(g(x))$ ).
* **Intuitive Solving:** Solve inverse lookups ($f(x) = y$) efficiently.
* **Visuals:** Optional Matplotlib support for publication-quality plotting.
* **Lightweight:** Zero mandatory dependencies; pure Python.

## 📥 Installation

```bash
pip install git+https://github.com/agentlans/piecewise-functions.git

```

For plotting capabilities:

```bash
pip install "piecewise-functions[plot] @ git+https://github.com/agentlans/piecewise-functions.git"

```

## 📐 Mathematical Convention

The library uses a strictly increasing list of breakpoints $T = [T_0, T_1, \dots, T_{n-1}]$ to partition the real line into **right-continuous half-open intervals**:

* $(-\infty, T_0)$
* $[T_0, T_1)$
* $[T_1, T_2)$
* $\dots$
* $[T_{n-1}, \infty)$

Every real number belongs to exactly one interval.

### Function Definitions

* **Piecewise Constant:** $f(x) = C_i$ for $x \in I_i$.
* **Piecewise Linear:** $f(x) = M_i x + B_i$ for $x \in I_i$.

## ⚡ Quick Start

### Piecewise Constant

```python
from piecewise_functions import PiecewiseConstant

f = PiecewiseConstant(
    breakpoints=[0.0, 1.0],
    constants=[1.0, 2.0, 3.0]
)

print(f(0.5))  # Output: 2.0
print(f(10.0)) # Output: 3.0

```

### Piecewise Linear

```python
from piecewise_functions import PiecewiseLinear

g = PiecewiseLinear(
    breakpoints=[0.0, 2.0],
    slopes=[1.0, -1.0, 0.5],
    intercepts=[0.0, 2.0, -1.0]
)

print(g(1.5)) # Output: 0.5

```

## 🛠 Core Operations

### Evaluation

Evaluates at single points or arrays. When input arrays are pre-sorted, evaluation is optimized to linear time.

```python
y = f([0.5, 1.5, 2.5])

```

### Inverse Lookup (`solve`)

Finds the smallest $x$ such that $f(x) = y$. Returns $-\infty$ if the match is in the first interval or $\infty$ if no solution exists.

### Integration

Generates an exact antiderivative as a `PiecewiseLinear` object:

```python
F = f.antiderivative(a=0.0)

```

### Composition

Supports arithmetic combination (sum, max, etc.) and functional composition:

```python
# Arithmetic composition
h = PiecewiseConstant.compose([f1, f2], max)

# Functional composition: h(x) = f(g(x))
h = f.compose(g)

```

## 📈 Visualization

Visualize your functions with automated handling of right-continuous endpoints and asymptotic behavior.

```python
f.plot()

```

## 📊 Performance

| Operation | Complexity |
| --- | --- |
| **Scalar Evaluation** | $O(\log n)$ |
| **Sorted Batch Evaluation** | $O(n + m)$ |
| **Unsorted Batch Evaluation** | $O(m \log m)$ |
| **Constant Composition** | $O(N \log m)$ |

*Note: $n$ = breakpoints per function, $m$ = number of points/functions, $N$ = total breakpoints.*

## 📋 Requirements

* Python 3.8+
* No mandatory dependencies.

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
