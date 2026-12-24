---
id: em-hmms
title: Expectation–Maximisation and Hidden Markov Models
summary: Fitting models with hidden variables. Why latent variables make the likelihood hard, EM as coordinate ascent on the evidence lower bound, Gaussian mixtures and their degenerate solutions, hidden Markov models with the forward algorithm, forward–backward and Baum–Welch, and the line from HMMs to Kalman filters, state space models and VAEs.
minutes: 30
xp: 140
tags: em algorithm, latent variables, gaussian mixtures, hidden markov models, baum-welch, graphical models
added: 0.5.0
---

Many models explain data through **hidden variables**: the cluster a point came from, the state of a system that emits noisy observations, the topic behind a word. If you knew the hidden values, fitting the model would be easy counting. If you knew the model, inferring the hidden values would be easy inference. **Expectation–maximisation** (EM) alternates between the two, and it never makes the likelihood worse.

## Why latent variables make the likelihood hard

With hidden $z$, the likelihood of an observation sums over the possibilities: $p(x \mid \theta) = \sum_z p(x, z \mid \theta)$. The log of a sum doesn't split into separate terms, so there's usually no closed-form maximum and the log-likelihood is non-convex. A mixture of two Gaussians already has at least two equally good optima, one for each way of labelling the components.

## EM as coordinate ascent

For *any* distribution $q(z)$ over the hidden variables, the log-likelihood splits into two parts:

$$\log p(x \mid \theta) = \mathrm{ELBO}(q, \theta) + \mathrm{KL}\big(q(z) \,\|\, p(z \mid x, \theta)\big)$$

where the **evidence lower bound** is $\mathrm{ELBO} = \mathbb{E}_q[\log p(x, z \mid \theta)] - \mathbb{E}_q[\log q(z)]$. The KL term is never negative, so the ELBO is a lower bound. EM maximises it one coordinate at a time:
- **E-step**: set $q(z) = p(z \mid x, \theta_{\text{old}})$, the exact posterior. The KL term becomes zero, so the bound touches the log-likelihood.
- **M-step**: maximise $\mathbb{E}_q[\log p(x, z \mid \theta)]$ over $\theta$. This is the complete-data log-likelihood weighted by the posterior, and it is usually solved by weighted counting.

The M-step raises the ELBO. The log-likelihood is at least the ELBO, which now exceeds its old value, which equalled the old log-likelihood. So **every EM iteration increases the log-likelihood or leaves it unchanged**. EM converges to a stationary point, which may be a local optimum. Good initialisation, such as k-means++ seeding, and several restarts are standard.

## Gaussian mixtures

For a mixture of $K$ Gaussians with weights $\pi_k$, the E-step computes each point's **responsibilities**, the posterior probability of each component:

$$r_{ik} = \frac{\pi_k\, N(x_i; \mu_k, \sigma_k^2)}{\sum_j \pi_j\, N(x_i; \mu_j, \sigma_j^2)}$$

The M-step refits each component to the points weighted by their responsibilities. With $N_k = \sum_i r_{ik}$, the new weight is $N_k/n$, the new mean is $\sum_i r_{ik} x_i / N_k$, and the new variance is $\sum_i r_{ik}(x_i - \mu_k)^2 / N_k$.

Two cautions:
- **The likelihood is unbounded.** Put one component on a single data point and shrink its variance towards zero, and the likelihood goes to infinity. A variance floor or a prior on the variances, giving MAP-EM, prevents this collapse.
- **k-means is a limit of EM.** Fix all variances equal and let them shrink to zero, and the responsibilities become hard 0-or-1 assignments: exactly k-means.

## Hidden Markov models

A **hidden Markov model** (HMM) has hidden states $z_1, \dots, z_T$ forming a Markov chain with initial distribution $\pi$ and transition matrix $A$, and each state emits an observation $x_t$ with probabilities $B_{z_t, x_t}$. Three problems have efficient dynamic-programming solutions:
1. **Likelihood.** The **forward algorithm** computes $\alpha_t(j) = p(x_1, \dots, x_t, z_t = j)$ with the recursion $\alpha_t(j) = B_{j, x_t}\sum_i \alpha_{t-1}(i) A_{ij}$, so $p(x) = \sum_j \alpha_T(j)$ in $O(TK^2)$. Normalise $\alpha_t$ at each step to avoid underflow; the log-likelihood is then the sum of the logs of the normalisers.
2. **Decoding.** The Viterbi algorithm from the previous lesson finds the most probable state sequence.
3. **Learning.** **Baum–Welch** is EM for HMMs. The E-step runs forward–backward to get the state posteriors $\gamma_t(i) = P(z_t = i \mid x)$ and the pairwise posteriors $\xi_t(i, j) = P(z_t = i, z_{t+1} = j \mid x)$. The M-step sets $\pi$ to $\gamma_1$, each row of $A$ in proportion to the expected transition counts $\sum_t \xi_t(i, j)$, and each row of $B$ in proportion to the expected emission counts.

HMMs dominated speech recognition for decades, with Gaussian-mixture emissions, until Hinton and others (2012) showed that replacing the mixtures with deep networks cut error rates sharply. End-to-end neural models later replaced the HMM entirely. In bioinformatics, profile HMMs remain the standard tool for finding protein families, as in the HMMER software.

## From HMMs to state space models

Make the hidden state continuous and everything Gaussian and linear, and the HMM becomes a **linear dynamical system**. Its forward algorithm is the **Kalman filter** and its forward–backward pass is the Kalman smoother. They track spacecraft, phones and robots with the same recursions you just saw. The state space models behind recent long-sequence architectures, such as S4 and Mamba from the Latent Space track, are also linear dynamical systems. Their parameters are learned by gradient descent, and in Mamba they depend on the input.

## Beyond exact EM

When the exact posterior is intractable, the E-step can be replaced:
- **Variational EM** restricts $q$ to a tractable family, such as mean field, and maximises the ELBO over it.
- **Monte Carlo EM** approximates the expectation with samples.
- **The variational autoencoder** is amortised variational EM. An encoder network outputs $q(z \mid x)$ for every input in one pass, a decoder network defines $p(x \mid z)$, and both are trained together by gradient ascent on the ELBO.

:::exercise
id: em-hmm
title: Mixtures and hidden Markov models
--- prompt
Implement the following:

- `gmm_em(x, weights, means, variances, iters)` runs EM for a one-dimensional Gaussian mixture from the given starting values, flooring variances at `1e-6`. Return `(weights, means, variances, history)`, where `history` lists the log-likelihood before each iteration.
- `hmm_loglik(pi, A, B, obs)` returns $\log p(x)$ by the scaled forward algorithm. `obs` is a list of symbol indices and `B[j, k]` is the probability that state `j` emits symbol `k`.
- `hmm_posteriors(pi, A, B, obs)` returns the `(T, K)` array $\gamma_t(i) = P(z_t = i \mid x)$ by forward–backward. Normalise the messages at every step.
- `baum_welch(pi, A, B, obs, iters)` runs Baum–Welch and returns `(pi, A, B, history)`, with `history` the log-likelihood before each iteration.
--- starter
import math
import numpy as np

def gmm_em(x, weights, means, variances, iters):
    return np.asarray(weights, float), np.asarray(means, float), np.asarray(variances, float), [0.0] * iters

def hmm_loglik(pi, A, B, obs):
    return float(sum(math.log(B[:, o].mean()) for o in obs))

def hmm_posteriors(pi, A, B, obs):
    g = np.array([B[:, o] for o in obs], float)
    return g / g.sum(axis=1, keepdims=True)

def baum_welch(pi, A, B, obs, iters):
    return pi, A, B, [hmm_loglik(pi, A, B, obs)] * iters
--- solution
import math
import numpy as np

def _normal(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)

def gmm_em(x, weights, means, variances, iters):
    x = np.asarray(x, float)
    w, m, v = (np.asarray(a, float).copy() for a in (weights, means, variances))
    history = []
    for _ in range(iters):
        dens = w[None, :] * _normal(x[:, None], m[None, :], v[None, :])
        total = dens.sum(axis=1)
        history.append(float(np.sum(np.log(total))))
        r = dens / total[:, None]
        Nk = r.sum(axis=0)
        w = Nk / len(x)
        m = (r * x[:, None]).sum(axis=0) / Nk
        v = np.maximum((r * (x[:, None] - m[None, :]) ** 2).sum(axis=0) / Nk, 1e-6)
    return w, m, v, history

def _forward(pi, A, B, obs):
    T, K = len(obs), len(pi)
    alpha, c = np.zeros((T, K)), np.zeros(T)
    a = pi * B[:, obs[0]]
    for t in range(T):
        if t > 0:
            a = (alpha[t - 1] @ A) * B[:, obs[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c

def hmm_loglik(pi, A, B, obs):
    return float(np.sum(np.log(_forward(pi, A, B, obs)[1])))

def _backward(A, B, obs, c):
    T, K = len(obs), A.shape[0]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, obs[t + 1]] * beta[t + 1]) / c[t + 1]
    return beta

def hmm_posteriors(pi, A, B, obs):
    alpha, c = _forward(pi, A, B, obs)
    g = alpha * _backward(A, B, obs, c)
    return g / g.sum(axis=1, keepdims=True)

def baum_welch(pi, A, B, obs, iters):
    pi, A, B = (np.asarray(a, float).copy() for a in (pi, A, B))
    obs = list(obs)
    history = []
    for _ in range(iters):
        alpha, c = _forward(pi, A, B, obs)
        history.append(float(np.sum(np.log(c))))
        beta = _backward(A, B, obs, c)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros_like(A)
        for t in range(len(obs) - 1):
            x = alpha[t][:, None] * A * (B[:, obs[t + 1]] * beta[t + 1])[None, :]
            xi += x / x.sum()
        pi = gamma[0]
        A = xi / xi.sum(axis=1, keepdims=True)
        newB = np.zeros_like(B)
        for t, o in enumerate(obs):
            newB[:, o] += gamma[t]
        B = newB / newB.sum(axis=1, keepdims=True)
    return pi, A, B, history
--- tests
import itertools
import math
import numpy as np
rng = np.random.default_rng(0)
x = np.concatenate([rng.normal(-2, 0.5, 600), rng.normal(3, 1.0, 1400)])
w, m, v, hist = gmm_em(x, [0.5, 0.5], [-1.0, 1.0], [1.0, 1.0], 100)
assert len(hist) == 100 and all(b >= a - 1e-9 for a, b in zip(hist, hist[1:])), "EM never decreases the log-likelihood"
assert np.allclose(w, [0.3, 0.7], atol=0.02) and np.allclose(m, [-2, 3], atol=0.1) and np.allclose(np.sqrt(v), [0.5, 1.0], atol=0.1), f"Recovered weights {np.round(w, 3)}, means {np.round(m, 2)}, sds {np.round(np.sqrt(v), 2)}"
_, _, v_c, h_c = gmm_em(np.array([0.0, 1.0, 2.0, 10.0]), [0.5, 0.5], [1.0, 10.0], [1.0, 1.0], 50)
assert v_c[1] == 1e-6 and h_c[-1] > h_c[0] + 5, "A component that grabs a single point collapses to the variance floor, and the likelihood shoots up"
pi = np.array([0.6, 0.4])
A = np.array([[0.8, 0.2], [0.3, 0.7]])
B = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
obs = [0, 2, 1, 2, 2]
def joint(z):
    p = pi[z[0]] * B[z[0], obs[0]]
    for t in range(1, len(obs)):
        p *= A[z[t - 1], z[t]] * B[z[t], obs[t]]
    return p
paths = list(itertools.product(range(2), repeat=5))
px = sum(joint(z) for z in paths)
assert abs(hmm_loglik(pi, A, B, obs) - math.log(px)) < 1e-12, "The forward algorithm matches the sum over all 32 state paths"
brute = np.array([[sum(joint(z) for z in paths if z[t] == k) for k in range(2)] for t in range(5)]) / px
assert np.allclose(hmm_posteriors(pi, A, B, obs), brute), "Forward–backward posteriors match brute force"
z, seq = 0, []
for _ in range(400):
    seq.append(int(rng.choice(3, p=B[z])))
    z = int(rng.choice(2, p=A[z]))
start = (np.array([0.5, 0.5]), np.array([[0.6, 0.4], [0.4, 0.6]]), np.array([[0.4, 0.35, 0.25], [0.25, 0.35, 0.4]]))
pi2, A2, B2, h = baum_welch(*start, seq, 40)
assert all(b >= a - 1e-8 for a, b in zip(h, h[1:])) and h[-1] > h[0] + 3, f"Baum–Welch climbs steadily, from {h[0]:.1f} to {h[-1]:.1f}"
assert np.allclose(A2.sum(axis=1), 1) and np.allclose(B2.sum(axis=1), 1), "Rows stay probability distributions"
assert hmm_loglik(pi2, A2, B2, seq) > hmm_loglik(pi, A, B, seq) - 5, "The fitted model explains the data about as well as the true one"
pi1, _, _, _ = baum_welch(pi, A, B, obs, 1)
assert np.allclose(pi1, brute[0]), "The new initial distribution is the posterior of the first state"
--- hint
In the forward pass, `(alpha[t - 1] @ A) * B[:, obs[t]]` gives the unnormalised α. For ξ, the joint of z_t = i and z_{t+1} = j is proportional to `alpha[t][i] * A[i, j] * B[j, obs[t+1]] * beta[t+1][j]`; normalise each t's matrix before adding it up.
:::

:::quiz
Q: Why can't the log-likelihood decrease during EM?
+ The M-step raises a lower bound that touches it
- Because the log-likelihood is convex, so that every update must go uphill
- Because the M-step uses gradient descent with a small step
E: The E-step makes the ELBO equal the log-likelihood, the M-step raises the ELBO, and the log-likelihood is never below the ELBO. log p(x|θ) = ELBO + KL, with the KL zero right after the E-step and never negative.

Q: A Gaussian mixture's likelihood grows without limit during EM. What has happened?
+ A component has collapsed onto a single data point
- The data contain too many points, so their likelihoods add up without limit
- EM has found the global maximum
E: Its variance is shrinking to zero, so its density there grows without bound. The likelihood is unbounded for Gaussian mixtures. A variance floor or a prior on the variances prevents it.

Q: An HMM has K = 10 states and a sequence of length T = 1,000. About how many multiply-adds does the forward algorithm need, counting T·K²?
= 100000 ~ 20000
E: T·K² = 1,000 × 100 = 100,000, against 10¹⁰⁰⁰ terms for the naive sum over state paths.

Q: What is the Kalman filter, in the language of this lesson?
+ The forward algorithm for a linear-Gaussian model
- A neural network for time series, trained by backpropagation through time
- The M-step of Baum–Welch, applied to one observation at a time
E: The hidden state is continuous, and the dynamics and observations are linear with Gaussian noise. The Kalman smoother is the corresponding forward–backward pass.

Q: In what sense is a VAE related to EM?
+ It's variational EM with an encoder that does the E-step
- It's exactly EM with a mixture of Gaussians, with one component per pixel
- It uses the forward algorithm
E: This is called amortised inference: the encoder outputs an approximate posterior, and it's trained together with the decoder on the ELBO. Instead of optimising q separately for each data point, the encoder predicts it in one pass.
:::
