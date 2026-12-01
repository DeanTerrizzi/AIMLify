---
id: generative
title: Generative Models
description: Autoencoders, VAEs, GANs, diffusion and decoding.
icon: Palette
---

Q: Autoencoder
A: An encoder compresses the input to a low-dimensional code and a decoder reconstructs it, trained on reconstruction error. A linear autoencoder learns the PCA subspace.

Q: The VAE objective (ELBO)
A: $\E_{q(z \mid x)}[\log p(x \mid z)] - \text{KL}(q(z \mid x)\,\Vert\,p(z))$: reconstruct well while keeping encodings close to the prior so the latent space can be sampled.

Q: KL divergence from a diagonal Gaussian to the standard normal
A: $\tfrac12\sum_j(\sigma_j^2 + \mu_j^2 - 1 - \log\sigma_j^2)$.

Q: The reparameterisation trick
A: Sample $z = \mu + \sigma \odot \varepsilon$ with $\varepsilon \sim \mathcal N(0, I)$, so gradients flow through $\mu$ and $\sigma$.

Q: Posterior collapse
A: A powerful decoder ignores the latent code and the KL term drops to zero. Mitigations: KL annealing, free bits, weaker decoders.

Q: The GAN minimax game
A: $\min_G\max_D\ \E[\log D(x)] + \E[\log(1 - D(G(z)))]$. At the optimum the generator matches the data distribution and $D = \tfrac12$ everywhere.

Q: The non-saturating generator loss
A: Train $G$ to maximise $\log D(G(z))$ instead of minimising $\log(1 - D(G(z)))$: same fixed point, strong gradients when fakes are easy to spot.

Q: Mode collapse
A: The generator produces only a few kinds of output that fool the discriminator, ignoring the data's diversity.

Q: Wasserstein GAN
A: Uses the earth mover's distance with a Lipschitz-constrained critic (gradient penalty or spectral normalisation), giving useful gradients even when distributions don't overlap.

Q: The diffusion forward process in closed form
A: $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon$, with $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$.

Q: The DDPM training objective
A: Predict the added noise: minimise $\lVert\varepsilon - \varepsilon_\theta(x_t, t)\rVert^2$ over random examples, steps and noise.

Q: Classifier-free guidance
A: $\hat\varepsilon = \varepsilon_{\text{uncond}} + w(\varepsilon_{\text{cond}} - \varepsilon_{\text{uncond}})$. Larger $w$ follows the prompt more closely, with less diversity.

Q: Latent diffusion
A: Run diffusion in a compressed autoencoder latent space (Stable Diffusion's is 8× smaller per side) to make high-resolution generation affordable.

Q: FID
A: The Fréchet distance between Gaussians fitted to Inception features of real and generated images. Lower is better; only compare FIDs computed the same way.

Q: Temperature, top-k and top-p
A: Temperature rescales logits (below 1 sharpens, above 1 flattens). Top-k keeps the $k$ most likely tokens; top-p keeps the smallest set whose probability reaches $p$.
