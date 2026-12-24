---
id: gans
title: Generative Adversarial Networks
summary: A forger and a detective trained against each other. The minimax game, the optimal discriminator, the non-saturating loss trick, mode collapse and instability, Wasserstein GANs, FID, and where GANs still matter.
minutes: 22
xp: 100
tags: gans, generative models, adversarial training, fid
---

For several years GANs produced the most realistic images in machine learning, including photorealistic faces of people who don't exist. Diffusion models have since taken over most image generation, but the adversarial idea lives on inside many modern systems, and GAN training dynamics remain a favourite interview topic.

## The game

Two networks compete:

- The **generator** $G$ maps random noise $z$ to a sample $G(z)$.
- The **discriminator** $D$ outputs the probability that its input is real rather than generated.

Goodfellow et al. (2014) framed training as a minimax game:

$$\begin{aligned} \min_G \max_D \; & \mathbb E_{x \sim p_{\text{data}}}\big[\log D(x)\big] \\ & + \mathbb E_{z}\big[\log\big(1 - D(G(z))\big)\big] \end{aligned}$$

$D$ gets better at spotting fakes; $G$ gets better at fooling $D$. Training alternates gradient steps on each.

## What the game optimises

For a fixed generator, the best discriminator is

$$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)},$$

and plugging it back in shows the generator is minimising the **Jensen–Shannon divergence** between the data and generated distributions. At the global optimum $p_g = p_{\text{data}}$ and $D$ outputs $\tfrac12$ everywhere. In practice that equilibrium is hard to reach.

## The non-saturating trick

Early in training, fakes are obviously fake, so $D(G(z)) \approx 0$. The generator's minimax loss $\log(1 - D(G(z)))$ is then nearly flat, and its gradient almost vanishes, exactly when the generator most needs a learning signal. The fix used in practice: train $G$ to **maximise** $\log D(G(z))$ instead. The optimum is the same, but the gradient is strong when the generator is losing. You'll verify the difference numerically in the exercise.

## Why GANs are hard to train

- **Mode collapse**: the generator finds a few outputs that fool the discriminator and produces only those, ignoring the diversity of the data.
- **Instability**: the two networks can oscillate instead of converging, since a game has no single loss to watch fall.
- **Vanishing gradients**: if the discriminator wins too decisively, the generator receives little useful signal.

Remedies that became standard:

- **Wasserstein GAN** (WGAN) replaces the JS divergence with the earth mover's distance, which gives useful gradients even when the distributions don't overlap. It requires a Lipschitz-constrained "critic", enforced first by weight clipping and then by a **gradient penalty** (WGAN-GP).
- **Spectral normalisation** constrains each discriminator layer's largest singular value: a cheap, effective stabiliser.
- **Architecture and scale**: progressive growing, and StyleGAN's style-based generator, produced the famous high-resolution faces.

## Measuring generative models

There's no likelihood to report, so image GANs are judged by sample statistics. The **Fréchet Inception Distance** (FID) embeds real and generated images with a pretrained Inception network, fits a Gaussian to each set of features, and measures the distance between the two Gaussians. Lower is better, and it captures both quality and diversity. It's also sensitive to sample size and implementation details, so compare FIDs only when computed the same way. Precision and recall for generative models separate the two: precision asks whether samples look real, recall asks whether they cover the data.

## Where GANs still matter

- **Speed**: a GAN generates in a single forward pass, while diffusion needs many steps. Adversarial losses are used to **distil** diffusion models into one- to four-step generators.
- **Adversarial losses inside other models**: the autoencoders behind latent diffusion are trained with an adversarial loss so their decoded images are sharp, and many neural audio vocoders are GANs.
- **Super-resolution and image-to-image translation**, where sharp detail matters more than diversity.

:::exercise
id: gan-losses
title: GAN losses and the saturating gradient
--- prompt
Working with discriminator **logits** (so $D = \sigma(\text{logit})$), write `d_loss(real_logits, fake_logits)`, the discriminator's binary cross-entropy averaged over each batch: mean of $-\log\sigma(\text{real})$ plus mean of $-\log(1 - \sigma(\text{fake}))$. Then write `g_loss(fake_logits, saturating=False)`: the non-saturating loss, mean of $-\log\sigma(\text{fake})$, or with `saturating=True` the original minimax loss, mean of $\log(1 - \sigma(\text{fake}))$. Use `np.logaddexp(0, x)` (softplus) so huge logits don't overflow: $-\log\sigma(x) = \text{softplus}(-x)$ and $-\log(1 - \sigma(x)) = \text{softplus}(x)$.
--- starter
import numpy as np

def d_loss(real_logits, fake_logits):
    return 0.0

def g_loss(fake_logits, saturating=False):
    return 0.0
--- solution
import numpy as np

def softplus(x):
    return np.logaddexp(0, x)

def d_loss(real_logits, fake_logits):
    real = np.asarray(real_logits, dtype=float)
    fake = np.asarray(fake_logits, dtype=float)
    return float(np.mean(softplus(-real)) + np.mean(softplus(fake)))

def g_loss(fake_logits, saturating=False):
    fake = np.asarray(fake_logits, dtype=float)
    if saturating:
        return float(np.mean(-softplus(fake)))
    return float(np.mean(softplus(-fake)))
--- tests
import numpy as np
assert abs(d_loss([0.0], [0.0]) - 2 * np.log(2)) < 1e-12, "At equilibrium (D = 0.5 everywhere) the discriminator loss is 2 ln 2"
assert d_loss([10.0, 12.0], [-10.0, -11.0]) < 1e-3, "A confident, correct discriminator has a tiny loss"
assert np.isfinite(d_loss([1000.0], [-1000.0])) and np.isfinite(d_loss([-1000.0], [1000.0])), "Use softplus so extreme logits don't overflow"
assert abs(g_loss([0.0]) - np.log(2)) < 1e-12, "The non-saturating loss at D = 0.5 is ln 2"
h = 1e-5
grad = lambda sat: (g_loss([-8.0 + h], sat) - g_loss([-8.0 - h], sat)) / (2 * h)
g_sat, g_ns = grad(True), grad(False)
assert g_sat < 0 and g_ns < 0, "Both losses should push the fake's logit up"
assert abs(g_ns) > 100 * abs(g_sat), "When D confidently rejects a fake (logit −8), the saturating loss's gradient nearly vanishes"
assert abs(d_loss([1.0, 3.0], [-1.0, 0.0, 2.0]) - 1.2254) < 1e-3, "Average over each batch separately, then add the two averages"
assert abs(g_loss([-1.0, 0.0, 2.0]) - 0.7111) < 1e-3, "Average the non-saturating loss over the batch"
assert abs(g_loss([-1.0, 0.0, 2.0], saturating=True) + 1.0444) < 1e-3, "The saturating loss is the average of log(1 - D), so it's negative"
--- hint
softplus(x) = log(1 + eˣ) = `np.logaddexp(0, x)`. The discriminator loss is `mean(softplus(-real)) + mean(softplus(fake))`. The saturating generator loss is log(1 − σ(x)) = −softplus(x).
:::

:::quiz
Q: For a fixed generator, what does the optimal discriminator output at a point x?
+ p_data(x) / (p_data(x) + p_g(x))
- Always 0.5, because it can't tell real samples from fakes
- p_g(x)
E: At the global optimum p_g = p_data, so this becomes 0.5 everywhere.

Q: What is mode collapse?
+ The generator makes only a few kinds of output
- The discriminator stops learning once it's always right
- The loss becomes NaN, and the training has to be restarted
E: Fooling the discriminator with a few good outputs is easier than covering the whole distribution.

Q: Why do practitioners train the generator to maximise log D(G(z)) instead of minimising log(1 − D(G(z)))?
+ It gives strong gradients early in training
- It changes the optimum to a better one, where the generator covers all the data
- It removes the need for a discriminator
E: The fixed point is the same, with much better gradients when the discriminator easily rejects the fakes.

Q: What does a lower Fréchet Inception Distance indicate?
+ Images with statistics closer to real ones
- A model that needs fewer parameters per image
- A sampler that needs fewer steps for each image
E: FID compares the means and covariances of Inception features for real and generated sets.
:::
