---
id: diffusion-models
title: Diffusion Models
summary: Generate by learning to remove noise. The forward noising process, noise prediction, the link to score matching, DDPM and DDIM sampling, classifier-free guidance, latent diffusion, flow matching and memorisation.
minutes: 26
xp: 120
tags: diffusion, generative models, score matching, flow matching
---

Diffusion models generate images, video, audio and even molecules by learning one deceptively simple skill: **removing a little noise**. Start from pure static, denoise step by step, and a sample emerges. They overtook GANs because they train stably (a plain regression loss, no adversarial game) and cover the data's diversity well.

## The forward process: destroying data

Take a data point $x_0$ and add a little Gaussian noise at each of $T$ steps (typically 1,000), following a **noise schedule** $\beta_1, \dots, \beta_T$. With $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$, you can jump straight to any step:

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon, \qquad \varepsilon \sim \mathcal N(0, I).$$

As $t$ grows, $\bar\alpha_t$ shrinks towards 0: the signal fades and $x_T$ is essentially pure noise. The ratio $\bar\alpha_t/(1-\bar\alpha_t)$ is the **signal-to-noise ratio**, falling steadily with $t$.

## Training: predict the noise

A network $\varepsilon_\theta(x_t, t)$ learns to predict the noise that was added. The training loop (Ho et al., 2020) is almost embarrassingly simple:

1. Pick a training example $x_0$, a random step $t$ and random noise $\varepsilon$.
2. Form $x_t$ with the formula above.
3. Minimise $\lVert \varepsilon - \varepsilon_\theta(x_t, t)\rVert^2$.

Predicting the noise is equivalent to estimating the **score** $\nabla_x \log p_t(x)$, the direction in which the noisy data density increases: the score equals $-\varepsilon/\sqrt{1 - \bar\alpha_t}$. This links diffusion to score-based generative modelling (Song and Ermon), and both are special cases of a continuous-time stochastic differential equation view.

## Sampling: running it backwards

Given a noisy $x_t$ and the predicted noise $\hat\varepsilon$, you can estimate the clean data directly:

$$\hat x_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\,\hat\varepsilon}{\sqrt{\bar\alpha_t}}.$$

- **DDPM** sampling takes all $T$ small stochastic steps, adding fresh noise each time: high quality, but slow.
- **DDIM** (Song et al., 2020) uses a deterministic update that jumps between non-adjacent steps, $x_{t'} = \sqrt{\bar\alpha_{t'}}\,\hat x_0 + \sqrt{1 - \bar\alpha_{t'}}\,\hat\varepsilon$, needing only 20 to 50 network evaluations.
- **Distillation** and **consistency models** compress sampling further, to between one and four steps.

:::widget diffusion
{"shape": "spiral", "steps": 40}
:::

The lab uses the mathematically perfect denoiser for its training points, so it reproduces them almost exactly. Real networks learn a smoother denoiser, and that imperfection is what lets them **generalise** to new samples. The exception is an image that appears many times in the training data. There the network can come close to the perfect denoiser and memorise it: Carlini et al. (2023) targeted Stable Diffusion's most duplicated training images and extracted near-copies of about a hundred of them.

## Guidance: following the prompt

To generate from a text prompt $c$, the network also receives $c$ (through cross-attention). **Classifier-free guidance** trains one network both with and without the condition (dropping $c$ at random during training) and at sampling time extrapolates away from the unconditional prediction:

$$\hat\varepsilon = \varepsilon_\theta(x_t) + w\,\big(\varepsilon_\theta(x_t, c) - \varepsilon_\theta(x_t)\big).$$

A guidance weight $w > 1$ improves prompt adherence and image quality at the cost of diversity: one of the most-used dials in practice.

## Modern systems

- **Latent diffusion** runs the process in a compressed autoencoder latent (previous lessons), making high-resolution generation affordable.
- **Architectures** moved from convolutional U-Nets to **diffusion transformers** (DiT), which scale the way language models do and underpin recent image and video models.
- **Flow matching** and rectified flow learn a velocity field that carries noise to data along nearly straight paths. They're closely related to diffusion, often sample in fewer steps, and are used in Stable Diffusion 3 and Flux.

:::exercise
id: diffusion-ddim
title: Noise schedules and DDIM steps
--- prompt
Implement the core maths of a diffusion model, with steps indexed `t = 0 … T-1`:

- `make_schedule(T=1000, beta_start=1e-4, beta_end=0.02)` returns `(betas, alpha_bars)`: a linear schedule and its cumulative product $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$.
- `q_sample(x0, t, eps, alpha_bars)` returns $\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$.
- `predict_x0(xt, t, eps_hat, alpha_bars)` inverts it.
- `ddim_step(xt, t, t_prev, eps_hat, alpha_bars)` returns $\sqrt{\bar\alpha_{t'}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t'}}\,\hat\varepsilon$, where $t' =$ `t_prev`, and $\bar\alpha_{t'} = 1$ when `t_prev` is `-1` (fully denoised).
--- starter
import numpy as np

def make_schedule(T=1000, beta_start=1e-4, beta_end=0.02):
    betas = np.linspace(beta_start, beta_end, T)
    return betas, 1 - betas

def q_sample(x0, t, eps, alpha_bars):
    return np.asarray(x0, dtype=float)

def predict_x0(xt, t, eps_hat, alpha_bars):
    return np.asarray(xt, dtype=float)

def ddim_step(xt, t, t_prev, eps_hat, alpha_bars):
    return np.asarray(xt, dtype=float)
--- solution
import numpy as np

def make_schedule(T=1000, beta_start=1e-4, beta_end=0.02):
    betas = np.linspace(beta_start, beta_end, T)
    return betas, np.cumprod(1 - betas)

def q_sample(x0, t, eps, alpha_bars):
    ab = alpha_bars[t]
    return np.sqrt(ab) * np.asarray(x0, dtype=float) + np.sqrt(1 - ab) * np.asarray(eps, dtype=float)

def predict_x0(xt, t, eps_hat, alpha_bars):
    ab = alpha_bars[t]
    return (np.asarray(xt, dtype=float) - np.sqrt(1 - ab) * np.asarray(eps_hat, dtype=float)) / np.sqrt(ab)

def ddim_step(xt, t, t_prev, eps_hat, alpha_bars):
    x0_hat = predict_x0(xt, t, eps_hat, alpha_bars)
    ab_prev = alpha_bars[t_prev] if t_prev >= 0 else 1.0
    return np.sqrt(ab_prev) * x0_hat + np.sqrt(1 - ab_prev) * np.asarray(eps_hat, dtype=float)
--- tests
import numpy as np
betas, ab = make_schedule()
assert len(ab) == 1000 and np.all(np.diff(ab) < 0), "alpha_bar should fall at every step"
assert abs(ab[0] - (1 - 1e-4)) < 1e-12 and ab[-1] < 1e-4, "The data is almost completely destroyed by the last step"
snr = ab / (1 - ab)
assert np.all(np.diff(snr) < 0), "The signal-to-noise ratio decreases with t"
rng = np.random.default_rng(0)
x0, eps = rng.normal(size=5), rng.normal(size=5)
xt = q_sample(x0, 600, eps, ab)
assert np.allclose(predict_x0(xt, 600, eps, ab), x0), "predict_x0 should invert q_sample when given the true noise"
steps = [999, 800, 600, 400, 200, 0, -1]
x = q_sample(x0, 999, eps, ab)
for t, t_prev in zip(steps[:-1], steps[1:]):
    x = ddim_step(x, t, t_prev, eps, ab)
    if t_prev >= 0:
        assert np.allclose(x, q_sample(x0, t_prev, eps, ab)), "With a perfect noise prediction, each DDIM step lands exactly on the forward process"
assert np.allclose(x, x0), "Six DDIM steps with a perfect noise predictor recover the data exactly"
--- hint
`np.cumprod(1 - betas)` gives alpha_bar. In `ddim_step`, first compute x̂₀ with `predict_x0`, then re-noise it to level `t_prev` using the same predicted noise.
:::

:::quiz
Q: In the forward process, what happens to the signal-to-noise ratio ᾱ/(1 − ᾱ) as t increases?
+ It falls towards zero
- It rises
- It stays constant
E: Each step adds noise, so the data's share shrinks until x_T is essentially pure noise.

Q: The diffusion training loss is…
+ A simple regression: predict the added noise with squared error
- An adversarial game between two networks
- Exact log-likelihood computed by an ODE solver
E: That simplicity is a big reason diffusion trains more stably than GANs.

Q: What does raising the classifier-free guidance weight do?
+ Follows the prompt more closely, with less variety
- Speeds up sampling, because fewer steps are needed to reach a clean image
- Removes the need for a text encoder
E: It extrapolates away from the unconditional prediction towards the conditional one.

Q: Why can DDIM sample in far fewer steps than DDPM?
+ It can jump between distant noise levels
- It uses a smaller network for most of the steps
- It skips the noise schedule, and starts from an image
E: Its update is deterministic. Each step estimates x̂₀ and re-noises it straight to the next chosen level.
:::
