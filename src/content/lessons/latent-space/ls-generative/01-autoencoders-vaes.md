---
id: autoencoders-vaes
title: Autoencoders and Variational Autoencoders
summary: Compress, then reconstruct. Autoencoders and their uses, why their latent spaces are hard to sample, and how the VAE fixes that with a probabilistic encoder, the ELBO and the reparameterisation trick. Plus VQ-VAEs and latent diffusion.
minutes: 22
xp: 100
tags: autoencoders, vae, generative models, latent space
---

A **latent space** is a compact set of coordinates that captures what matters about the data. Autoencoders learn one by forcing data through a bottleneck. Variational autoencoders turn that latent space into something you can **sample** from, which makes them generative models, and their encoders now sit inside most image and video generators.

## Autoencoders

An **encoder** maps an input $x$ to a low-dimensional code $z$, a **decoder** maps $z$ back, and training minimises the reconstruction error $\lVert x - \hat x\rVert^2$. The bottleneck forces the code to keep the most important structure.

- A **linear** autoencoder trained with squared error learns the same subspace as PCA. Nonlinear layers let it capture curved structure that PCA can't.
- **Denoising** autoencoders reconstruct clean inputs from corrupted ones, which makes them learn robust features (and foreshadows diffusion models).
- **Anomaly detection**: inputs unlike the training data reconstruct poorly, so the reconstruction error is an anomaly score.
- **Sparse** autoencoders, which allow a large code but only a few active units, are now a key tool for interpreting the internals of language models (see the Interpretability & Robustness module).

:::widget pca
{"angle": 30, "ratio": 0.3}
:::

## Why you can't just sample a plain autoencoder

Nothing in the training objective organises the latent space. Codes for training examples may sit in scattered clumps with gaps between them, so decoding a random $z$, or the midpoint between two codes, often gives garbage.

## The variational autoencoder

The VAE (Kingma and Welling, 2013) makes the model probabilistic:

- The encoder outputs a **distribution** $q_\phi(z \mid x) = \mathcal N(\mu(x), \text{diag}\,\sigma^2(x))$ instead of a single point.
- The decoder defines $p_\theta(x \mid z)$, and the prior over codes is $p(z) = \mathcal N(0, I)$.
- Training maximises the **evidence lower bound** from the approximate inference lesson:

$$\begin{aligned} \text{ELBO} &= \underbrace{\mathbb E_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big]}_{\text{reconstruction}} \\[0.8em] &\quad - \underbrace{\text{KL}\big(q_\phi(z \mid x)\,\Vert\,p(z)\big)}_{\text{stay close to the prior}} \end{aligned}$$

The KL term pulls every encoding towards the standard normal, so codes overlap and fill the space smoothly. To generate, sample $z \sim \mathcal N(0, I)$ and decode. For diagonal Gaussians the KL has a closed form:

$$\text{KL} = \tfrac12 \sum_j \big(\sigma_j^2 + \mu_j^2 - 1 - \log\sigma_j^2\big).$$

Sampling $z$ isn't differentiable, so the **reparameterisation trick** writes $z = \mu + \sigma \odot \varepsilon$ with $\varepsilon \sim \mathcal N(0, I)$, and gradients flow through $\mu$ and $\sigma$. In practice the encoder outputs $\log\sigma^2$ ("logvar") for numerical stability.

## Strengths and weaknesses

- **Smooth, structured latents**: interpolating between two codes gives plausible in-between samples, and directions in the latent space often correspond to meaningful attributes.
- **Blurry samples**: a Gaussian likelihood rewards averaging over plausible outputs, so VAE images tend to be soft.
- **Posterior collapse**: a very powerful decoder (such as an autoregressive one) can learn to ignore $z$, driving the KL to zero. KL annealing (ramping its weight up from zero) and "free bits" help.
- **β-VAE** weights the KL term by $\beta > 1$, trading reconstruction quality for more **disentangled** latent factors.

## Where autoencoders live today

- **VQ-VAE** replaces the Gaussian latent with the nearest entry in a learned **codebook**, producing discrete tokens. Image and audio tokenisers built this way let transformers model images and sound as sequences.
- **Latent diffusion** (Stable Diffusion and its successors) trains an autoencoder that compresses images about 8× in each spatial dimension, then runs the expensive diffusion process in that small latent space. The autoencoder's decoder turns the final latent back into pixels.

:::exercise
id: vae-kl-reparam
title: The VAE's KL term and reparameterisation
--- prompt
Write `kl_to_standard_normal(mu, logvar)` returning $\text{KL}(\mathcal N(\mu, \text{diag}\,e^{\text{logvar}}) \Vert \mathcal N(0, I))$ summed over dimensions, and `reparameterize(mu, logvar, eps)` returning $\mu + e^{\text{logvar}/2} \odot \varepsilon$. The tests compare your closed-form KL with a Monte Carlo estimate built from your reparameterised samples.
--- starter
import numpy as np

def kl_to_standard_normal(mu, logvar):
    return 0.0

def reparameterize(mu, logvar, eps):
    return np.asarray(mu, dtype=float)
--- solution
import numpy as np

def kl_to_standard_normal(mu, logvar):
    mu = np.asarray(mu, dtype=float)
    logvar = np.asarray(logvar, dtype=float)
    return float(0.5 * np.sum(np.exp(logvar) + mu ** 2 - 1 - logvar))

def reparameterize(mu, logvar, eps):
    return np.asarray(mu, dtype=float) + np.exp(0.5 * np.asarray(logvar, dtype=float)) * np.asarray(eps, dtype=float)
--- tests
import numpy as np
assert kl_to_standard_normal([0.0, 0.0], [0.0, 0.0]) == 0.0, "A distribution equal to the prior has zero KL"
assert abs(kl_to_standard_normal([1.0], [0.0]) - 0.5) < 1e-12, "Shifting the mean by 1 costs 0.5 nats"
mu, logvar = np.array([0.5, -1.0]), np.array([-0.5, 0.7])
rng = np.random.default_rng(0)
z = reparameterize(mu, logvar, rng.normal(size=(200000, 2)))
assert np.allclose(z.mean(0), mu, atol=0.02) and np.allclose(z.std(0), np.exp(0.5 * logvar), atol=0.02), "Samples should have mean mu and std exp(logvar / 2)"
var = np.exp(logvar)
log_q = np.sum(-0.5 * np.log(2 * np.pi * var) - (z - mu) ** 2 / (2 * var), axis=1)
log_p = np.sum(-0.5 * np.log(2 * np.pi) - z ** 2 / 2, axis=1)
assert abs(np.mean(log_q - log_p) - kl_to_standard_normal(mu, logvar)) < 0.02, "The closed-form KL should match the Monte Carlo estimate E[log q − log p]"
--- hint
KL = 0.5 × sum(exp(logvar) + mu² − 1 − logvar). The standard deviation is `exp(0.5 * logvar)`.
:::

:::quiz
Q: What does the KL term in the VAE objective encourage?
+ Encodings close to the standard normal prior
- Perfect reconstructions of the training images
- A larger latent dimension, so that less is lost
E: Without it, the encoder could scatter codes anywhere, as a plain autoencoder does. A smooth latent space is one you can sample from.

Q: A linear autoencoder trained with squared error learns the same subspace as which method?
+ PCA
- k-means
- t-SNE
E: Its optimal code spans the top principal components, though not necessarily the same basis.

Q: What is posterior collapse?
+ The decoder ignores the latent code
- The encoder outputs infinite variance, so training has to stop
- The model memorises its data
E: A powerful decoder can do without the code, and the KL term drops to zero. The latents then carry no information about the input.

Q: Why does Stable Diffusion run diffusion in an autoencoder's latent space?
+ The latent is much smaller than the image
- Pixels can't be diffused, as they're whole numbers
- Latents are always discrete, so there's less to guess
E: That makes each denoising step far cheaper. The autoencoder handles perceptual detail; diffusion handles the content in a compact space.
:::
