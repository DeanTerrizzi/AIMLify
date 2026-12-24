---
id: ntk
title: The Neural Tangent Kernel and Lazy Training
summary: What happens to a neural network as it gets infinitely wide. Linearising around the initialisation, the neural tangent kernel and its deterministic infinite-width limit, global convergence and spectral bias, lazy training at any width, why kernel-regime networks can't learn features, and where the NTK is still a useful tool.
minutes: 28
xp: 130
tags: neural tangent kernel, lazy training, infinite width, spectral bias, learning theory
added: 0.5.0
---

The Latent Space track described the neural tangent kernel in a paragraph: very wide networks behave like linear models in their parameters, so training becomes kernel regression. This lesson derives it, computes the kernel for a two-layer network, and explains both what it predicts correctly and why it isn't the whole story.

## Linearising a network

Expand a network's output to first order around its initial parameters $\theta_0$:

$$f(x; \theta) \approx f(x; \theta_0) + \nabla_\theta f(x; \theta_0)^\top (\theta - \theta_0)$$

The right-hand side is *linear in the parameters*, with features $\nabla_\theta f(x; \theta_0)$: one feature per parameter. Train with gradient flow on the squared loss $\tfrac12\sum_i (f(x_i) - y_i)^2$. By the chain rule, each output then moves according to

$$\frac{d f(x)}{dt} = -\eta \sum_i \Theta(x, x_i)\,\big(f(x_i) - y_i\big)$$

where the **neural tangent kernel** is the inner product of the gradient features:

$$\Theta(x, x') = \nabla_\theta f(x)^\top \nabla_\theta f(x')$$

On the training set, collect the residuals into $r = f(X) - y$ and the kernel into the matrix $\Theta$. If $\Theta$ stays fixed during training, the dynamics are linear and solve exactly: $r(t) = e^{-\eta\Theta t}\, r(0)$.

## The infinite-width limit

Jacot and others (2018) proved that $\Theta$ does stay fixed in a particular limit. Use the **NTK parameterisation**: weights drawn from $N(0, 1)$, with each layer's output divided by the square root of its width. As every width goes to infinity:
1. the kernel at initialisation converges to a **deterministic** kernel $\Theta_\infty$ that depends only on the architecture, not on the random draw;
2. the kernel **stays constant** throughout training.

Training the infinitely wide network is then exactly kernel regression with $\Theta_\infty$. Lee and others (2019) showed that wide networks of any depth evolve as their linearisations. At initialisation the network's output is itself a Gaussian process, the **NNGP**: Neal (1996) showed this for one hidden layer, and Lee and others (2018) and Matthews and others (2018) for deep networks.

For a two-layer ReLU network $f(x) = \tfrac{1}{\sqrt m}\sum_j a_j\,\mathrm{relu}(w_j^\top x)$ with standard normal weights, the limit kernel has a closed form. Let $\theta$ be the angle between $x$ and $x'$. The output-layer gradients contribute

$$\frac{\|x\|\|x'\|}{2\pi}\big(\sin\theta + (\pi - \theta)\cos\theta\big)$$

and the hidden-layer gradients contribute $x^\top x' \cdot \tfrac{\pi - \theta}{2\pi}$. These are the **arc-cosine kernels** of Cho and Saul (2009).

## What the kernel view predicts

- **Global convergence.** If the kernel matrix on the training set has smallest eigenvalue $\lambda_{\min} > 0$, the residual shrinks at least like $e^{-\eta\lambda_{\min}t}$: training reaches zero loss whatever the random initialisation. Du and others (2019) turned this into proofs that gradient descent finds global minima of sufficiently wide networks.
- **Spectral bias.** Expand the residual in the kernel's eigenvectors. The component along an eigenvector with eigenvalue $\lambda$ decays like $e^{-\eta\lambda t}$, so large-eigenvalue directions are fitted first. For typical NTKs those are smooth, low-frequency functions. Networks learn coarse structure first and fine detail later, and struggle with high-frequency targets (Rahaman and others, 2019; Basri and others, 2020).
- **Generalisation.** The trained network's predictions are those of kernel regression with $\Theta_\infty$, so kernel learning theory, including eigenvalue decay and effective degrees of freedom from the kernels lesson, predicts what it can learn from a given number of samples.

## Lazy training

Chizat and others (2019) showed the kernel regime isn't really about width. Scale any model's output by a large factor $\alpha$, compensating so the initial output stays reasonable, and the parameters need to move only $O(1/\alpha)$ to change the output by $O(1)$. The model then trains **lazily**: its tangent features barely change, and it behaves like its linearisation. In the NTK parameterisation the width plays the role of $\alpha$, and the relative change in the weights during training shrinks like $1/\sqrt{m}$.

## The limits of the kernel regime

Lazy training is a real regime, but it's not where deep learning gets its power:
- **Performance.** The first exact convolutional NTK reached 77% on CIFAR-10 (Arora and others, 2019), and an improved infinite-width kernel with data augmentation reached 89% (Li and others, 2019). Trained ResNets exceed 95%.
- **No feature learning.** The kernel is fixed, so the representation never adapts to the data. Transfer learning, which reuses learned features, has no counterpart. Neither does the emergence of interpretable features.
- **Sample complexity.** For some simple targets, such as functions that depend on a few directions of a high-dimensional input, kernel methods need vastly more samples than networks that learn those directions (Ghorbani and others, 2019; Allen-Zhu and Li, 2019).

Real networks of practical width leave the lazy regime early in training. Describing the regime they do operate in is the subject of the next lesson.

## Where the NTK is still useful

- **Analysis.** Kernel eigenvalues predict whether an architecture is trainable at all and which functions it learns fastest.
- **Fine-tuning.** Fine-tuning moves a pre-trained model's weights only a little. Malladi and others (2023) found that prompt-based fine-tuning of language models is often well described by the empirical NTK of the pre-trained model.
- **Data attribution.** Methods that ask which training examples influenced a prediction, such as TRAK (Park and others, 2023), linearise the model in exactly this way.

The `neural-tangents` library (Novak and others, 2020) computes infinite-width kernels for many architectures.

:::exercise
id: ntk
title: The tangent kernel of a two-layer network
--- prompt
The network is $f(x) = \tfrac{1}{\sqrt m}\sum_j a_j\,\mathrm{relu}(w_j^\top x)$ with hidden weights `W` of shape `(m, d)` and output weights `a` of shape `(m,)`. Inputs are the rows of `X`. Implement:

- `forward(X, W, a)` returns the outputs.
- `empirical_ntk(X, W, a)` returns the $n \times n$ kernel $\frac1m\Big[\sum_j \mathrm{relu}(w_j^\top x)\,\mathrm{relu}(w_j^\top x') + x^\top x' \sum_j a_j^2\,\mathbf 1[w_j^\top x > 0]\,\mathbf 1[w_j^\top x' > 0]\Big]$.
- `analytic_ntk(X)` returns the infinite-width kernel from the lesson. Clip the cosine of the angle to $[-1, 1]$ before taking `arccos`.
- `train(X, y, W, a, eta, steps)` runs full-batch gradient descent on $\tfrac12\sum_i (f(x_i) - y_i)^2$, updating both `W` and `a`, and returns `(W, a, residuals)`, where `residuals` lists the residual vector $f(X) - y$ before each step and after the last, so it has `steps + 1` entries. Don't modify the inputs.
- `linear_prediction(Theta, r0, eta, steps)` returns $(I - \eta\Theta)^{\text{steps}}\, r_0$, the residual a fixed kernel predicts.
--- starter
import numpy as np

def forward(X, W, a):
    return np.maximum(X @ W.T, 0) @ a

def empirical_ntk(X, W, a):
    return X @ X.T

def analytic_ntk(X):
    return X @ X.T

def train(X, y, W, a, eta, steps):
    r = forward(X, W, a) - y
    return W, a, [r] * (steps + 1)

def linear_prediction(Theta, r0, eta, steps):
    return r0
--- solution
import numpy as np

def forward(X, W, a):
    return np.maximum(X @ W.T, 0) @ a / np.sqrt(len(a))

def empirical_ntk(X, W, a):
    H = X @ W.T
    A = np.maximum(H, 0)
    G = (H > 0) * a
    return (A @ A.T + (G @ G.T) * (X @ X.T)) / len(a)

def analytic_ntk(X):
    norms = np.linalg.norm(X, axis=1)
    cos = np.clip((X @ X.T) / np.outer(norms, norms), -1, 1)
    theta = np.arccos(cos)
    k1 = np.outer(norms, norms) / (2 * np.pi) * (np.sin(theta) + (np.pi - theta) * cos)
    k0 = (np.pi - theta) / (2 * np.pi)
    return k1 + (X @ X.T) * k0

def train(X, y, W, a, eta, steps):
    W, a = W.copy(), a.copy()
    s = np.sqrt(len(a))
    residuals = []
    for _ in range(steps + 1):
        H = X @ W.T
        A = np.maximum(H, 0)
        r = A @ a / s - y
        residuals.append(r)
        if len(residuals) == steps + 1:
            break
        ga = A.T @ r / s
        gW = (((H > 0) * a) * r[:, None]).T @ X / s
        a = a - eta * ga
        W = W - eta * gW
    return W, a, residuals

def linear_prediction(Theta, r0, eta, steps):
    r = np.asarray(r0, float)
    for _ in range(steps):
        r = r - eta * Theta @ r
    return r
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(10, 3))
X /= np.linalg.norm(X, axis=1, keepdims=True)
y = np.sin(3 * X[:, 0])
K = analytic_ntk(X)
assert np.allclose(np.diag(K), 1), "For unit inputs, each half of the kernel contributes 1/2 on the diagonal"
W, a = rng.normal(size=(20000, 3)), rng.normal(size=20000)
emp = empirical_ntk(X, W, a)
assert np.max(np.abs(emp - K)) < 0.03, f"At width 20,000 the random kernel is close to the deterministic limit; max gap {np.max(np.abs(emp - K)):.3f}"
small = empirical_ntk(X, rng.normal(size=(16, 3)), rng.normal(size=16))
assert np.max(np.abs(small - K)) > 0.1, "At width 16 it isn't"
def run(m, seed):
    g = np.random.default_rng(seed)
    W0, a0 = g.normal(size=(m, 3)), g.normal(size=m)
    Theta0 = empirical_ntk(X, W0, a0)
    W1, a1, res = train(X, y, W0, a0, 0.2, 300)
    move = np.sqrt(np.sum((W1 - W0) ** 2) + np.sum((a1 - a0) ** 2)) / np.sqrt(np.sum(W0 ** 2) + np.sum(a0 ** 2))
    kernel_shift = np.linalg.norm(empirical_ntk(X, W1, a1) - Theta0) / np.linalg.norm(Theta0)
    return W0, a0, Theta0, res, move, kernel_shift
W0, a0, Theta0, res, move_wide, shift_wide = run(8192, 1)
assert len(res) == 301 and np.allclose(res[0], forward(X, W0, a0) - y), "Residuals before every step and after the last"
assert np.linalg.norm(res[-1]) < 0.05 * np.linalg.norm(res[0]), "The wide network fits the training set"
pred = linear_prediction(Theta0, res[0], 0.2, 300)
assert np.linalg.norm(res[-1] - pred) < 0.1 * np.linalg.norm(res[0]), "The fixed initial kernel predicts the whole training run"
*_, move_narrow, shift_narrow = run(32, 1)
assert move_wide < 0.02 and move_narrow > 4 * move_wide, f"Lazy training: the wide network's weights move {move_wide:.4f} of their size, the narrow one's {move_narrow:.3f}"
assert shift_wide < 0.03 and shift_narrow > 3 * shift_wide, f"The wide kernel barely changes ({shift_wide:.3f}); the narrow one learns ({shift_narrow:.3f})"
vals, vecs = np.linalg.eigh(Theta0)
coef0, coefT = vecs.T @ res[0], vecs.T @ res[60]
assert abs(coefT[-1]) < 0.01 * abs(coef0[-1]) and abs(coefT[0]) > 0.5 * abs(coef0[0]), "Spectral bias: the top eigen-direction is fitted long before the bottom one"
--- hint
With `H = X @ W.T`, `A = relu(H)` and `G = (H > 0) * a`, the kernel is `(A @ A.T + (G @ G.T) * (X @ X.T)) / m`. The gradient for `a` is `A.T @ r / sqrt(m)`, and for `W` it is `(G * r[:, None]).T @ X / sqrt(m)`.
:::

:::quiz
Q: Under what conditions does a network's tangent kernel stay fixed during training?
+ At infinite width, with the NTK parameterisation
- Whenever the loss is convex in the network's outputs
- Only for linear networks, because they have no activations
E: Jacot and others (2018) proved the infinite-width result; Chizat and others (2019) showed that large output scaling has the same effect at any width. The general name for this is the lazy regime.

Q: The NTK on a training set has smallest eigenvalue 0.5, and gradient flow runs with η = 1. Roughly how fast must the training residual shrink?
+ At least like e^(−0.5t)
- Like 1/t
- It may not shrink at all
E: With a fixed kernel, r(t) = e^(−ηΘt) r(0), and every component decays at least as fast as the smallest eigenvalue allows.

Q: What is spectral bias?
+ Residual components along large-eigenvalue directions of the kernel, typically smooth functions, are fitted first
- Networks only learn functions with a large norm
- Training is biased towards the eigenvectors of the data covariance
E: Each eigen-component decays like e^(−ηλt), so low-frequency structure is learned before fine detail.

Q: Why does the kernel regime fail to explain transfer learning?
+ The kernel is fixed, so no new features are learned
- Kernels can't be used for classification, which most transfer learning needs
- Infinite networks can't be trained
E: Feature learning, which the NTK regime excludes by design, is what transfer learning reuses.

Q: In the NTK parameterisation, how does the relative change in a network's weights during training scale with the width m?
+ Like 1/√m
- Like m
- It doesn't depend on m
E: That's why very wide networks train lazily: each weight moves very little while the output still changes by O(1).
:::
