---
topic: generative
---

:::problem
id: gen-vae-kl
title: The KL Term for One Dimension
difficulty: 1
tags: vae, kl divergence
answer: 0.5
tolerance: 0.5%
source: AIMLify
--- prompt
A VAE encoder outputs $\mu = 1$ and $\sigma = 1$ for a one-dimensional latent. What is $\text{KL}\big(\mathcal N(\mu, \sigma^2) \,\Vert\, \mathcal N(0, 1)\big)$ in nats?
--- hint
$\text{KL} = \tfrac12(\sigma^2 + \mu^2 - 1 - \log\sigma^2)$.
--- solution
$\tfrac12(1 + 1 - 1 - 0) = 0.5$ nats. Only the shifted mean costs anything here; the variance already matches the prior.
:::

:::problem
id: gen-reparam
title: Why Reparameterise?
difficulty: 1
tags: vae, reparameterisation
source: Kingma and Welling (2013)
--- prompt
Why does a VAE sample its latent as $z = \mu + \sigma \odot \varepsilon$ with $\varepsilon \sim \mathcal N(0, I)$, instead of sampling $z \sim \mathcal N(\mu, \sigma^2)$ directly?
--- choices
+ So gradients can flow through $\mu$ and $\sigma$ to the encoder during backpropagation
- To make sampling faster
- To avoid needing a prior
- Because Gaussian sampling is impossible on GPUs
--- hint
Can you differentiate through a random draw?
--- solution
Moving the randomness into $\varepsilon$ makes $z$ a deterministic, differentiable function of the encoder's outputs, so standard backpropagation works and the gradient estimates have low variance.
:::

:::problem
id: gen-optimal-discriminator
title: The Optimal Discriminator
difficulty: 1
tags: gan, theory
answer: 0.3/(0.3 + 0.1)
tolerance: 0.5%
source: Goodfellow et al. (2014)
--- prompt
At some point $x$, the data density is 0.3 and the generator's density is 0.1. What does the optimal GAN discriminator output there?
--- hint
$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$.
--- solution
$0.3/(0.3 + 0.1) = 0.75$. The discriminator is fairly sure points here are real, which pushes the generator to put more mass in this region. At equilibrium the densities match and $D^* = 0.5$ everywhere.
:::

:::problem
id: gen-mode-collapse
title: Every Sample Looks the Same
difficulty: 1
tags: gan, mode collapse
source: Classic
--- prompt
A GAN trained on handwritten digits produces sharp images, but nearly all of them are 1s and 7s. What is this failure called?
--- choices
+ Mode collapse
- Posterior collapse
- Overfitting
- Vanishing gradients
--- hint
The generator covers only a few modes of the data distribution.
--- solution
In mode collapse, the generator finds a few outputs that fool the discriminator and stops covering the rest of the distribution. Remedies include Wasserstein losses with gradient penalties, spectral normalisation, minibatch discrimination and, in practice, switching to diffusion models, which cover modes well. (Posterior collapse is the VAE failure where the decoder ignores the latent.)
:::

:::problem
id: gen-diffusion-signal
title: How Much Signal Is Left?
difficulty: 2
tags: diffusion, noise schedule
answer: 0.99^100
tolerance: 0.5%
source: AIMLify
--- prompt
A diffusion model uses a constant noise level $\beta_t = 0.01$ for 100 steps. What is $\bar\alpha_{100} = \prod_t (1 - \beta_t)$, the fraction of the original signal's variance remaining?
--- hint
Multiply $(1 - 0.01)$ by itself 100 times.
--- solution
$0.99^{100} \approx 0.366$. Then $x_{100} = \sqrt{0.366}\,x_0 + \sqrt{0.634}\,\varepsilon \approx 0.605\,x_0 + 0.796\,\varepsilon$: the image is still clearly visible under the noise, so real schedules use more steps or larger $\beta$ values to reach almost pure noise.
:::

:::problem
id: gen-cfg
title: Classifier-Free Guidance by Hand
difficulty: 1
tags: diffusion, guidance
answer: 0.2 + 3*(0.5 - 0.2)
tolerance: 0.5%
source: AIMLify
--- prompt
At one step, for one pixel, the unconditional noise prediction is 0.2 and the prompt-conditioned prediction is 0.5. With guidance weight $w = 3$, what is the guided prediction $\varepsilon_{\text{uncond}} + w(\varepsilon_{\text{cond}} - \varepsilon_{\text{uncond}})$?
--- hint
The difference between the conditional and unconditional predictions is 0.3.
--- solution
$0.2 + 3 \times 0.3 = 1.1$. Guidance extrapolates beyond the conditional prediction, strengthening whatever the prompt changes. Higher weights follow the prompt more closely but reduce diversity and can oversaturate images.
:::

:::problem
id: gen-fid
title: Reading FID
difficulty: 1
tags: evaluation, fid
source: Heusel et al. (2017)
--- prompt
Model A has an FID of 4.1 and model B has 12.7, both computed the same way on the same dataset. What can you conclude?
--- choices
+ A's samples are statistically closer to the real data, so probably better
- Model B is better, because a higher score means that more of the real images are covered
- Model A has fewer parameters
- Model A was trained for longer
--- hint
FID is a distance between two feature distributions.
--- solution
FID fits a Gaussian to Inception features of real and of generated images and measures the Fréchet distance between them, so lower is better. Only compare FIDs computed with the same sample size, preprocessing and implementation, and check samples by eye as well.
:::

:::problem
id: gen-latent-compression
title: Compression in Latent Diffusion
difficulty: 2
tags: latent diffusion, autoencoders
answer: (512*512*3)/(64*64*4)
tolerance: 0
source: AIMLify
--- prompt
A latent diffusion model's autoencoder maps a $512 \times 512 \times 3$ image to a $64 \times 64 \times 4$ latent. By what factor does this reduce the number of values the diffusion model works on?
--- hint
Compare the element counts.
--- solution
$\frac{512 \cdot 512 \cdot 3}{64 \cdot 64 \cdot 4} = \frac{786{,}432}{16{,}384} = 48$. Every denoising step is correspondingly cheaper, which is what made high-resolution text-to-image generation practical on consumer GPUs.
:::

:::problem
id: gen-ddim
title: Fewer Sampling Steps
difficulty: 2
tags: diffusion, sampling, ddim
source: Song et al. (2020)
--- prompt
A diffusion model was trained with 1,000 noise levels. Which sampler lets you generate good images in about 25 network evaluations without retraining?
--- choices
+ DDIM, which takes deterministic steps between non-adjacent noise levels
- DDPM ancestral sampling with all 1,000 steps
- Greedy decoding
- Beam search
--- hint
One sampler predicts the clean image and jumps straight to a much lower noise level.
--- solution
DDIM estimates $\hat x_0$ from the noise prediction, then re-noises it directly to the next chosen level, so it can skip most steps. Distillation and consistency models reduce this further, to one to four steps, but they require extra training.
:::

:::problem
id: gen-softmax-sample
title: Probability of the Top Token
difficulty: 2
tags: sampling, softmax, decoding
answer: exp(2)/(exp(2) + exp(1) + 1)
tolerance: 0.5%
source: AIMLify
--- prompt
A tiny language model's logits for the next token are 2, 1 and 0. At temperature 1, what is the probability of sampling the first token?
--- hint
Apply the softmax.
--- solution
$$\frac{e^2}{e^2 + e^1 + e^0} = \frac{7.389}{11.107} \approx 0.665.$$
At temperature 0.5 the logits double to 4, 2 and 0, and the top token's probability rises to about 0.87.
:::

:::problem
id: gen-gan-jsd-value
title: The GAN Objective at the Optimal Discriminator
difficulty: 4
tags: gan, theory, divergences
answer: -ln(4) + 2*0.1
tolerance: 0.5%
source: Goodfellow et al. (2014)
--- prompt
With the discriminator at its optimum, the GAN minimax objective (in nats) equals $-\log 4 + 2\,\text{JSD}(p_{\text{data}} \Vert p_g)$. If the Jensen–Shannon divergence between the data and the generator is 0.1 nats, what is the objective's value?
--- hint
$\log 4 \approx 1.386$.
--- solution
$-\log 4 + 2 \times 0.1 \approx -1.386 + 0.2 = -1.186$. The objective reaches its minimum, $-\log 4$, exactly when $p_g = p_{\text{data}}$. When the two distributions barely overlap, the JSD saturates at $\log 2$ and its gradients vanish, one motivation for Wasserstein GANs.
:::
