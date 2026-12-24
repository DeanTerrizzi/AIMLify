---
id: image-video-generation
title: Image and Video Generation
summary: How text-to-image and text-to-video systems are put together. The latent autoencoder and text encoders, classifier-free guidance in practice, from U-Nets to diffusion transformers, sampling in a few steps, control and personalisation, editing, video models, evaluation with FID, CLIP score and human preference, and provenance.
minutes: 26
xp: 95
tags: diffusion, text-to-image, video-generation, fid, classifier-free-guidance, controlnet
added: 0.5.0
---

The diffusion lesson explained the core idea: learn to remove noise, then generate by denoising pure noise step by step. This lesson looks at the full systems built around that idea: the products that turn a sentence into a photograph-quality image or a video clip in seconds, and the techniques that make them controllable, fast and measurable.

## The parts of a text-to-image system

A modern text-to-image model has three main parts.

### 1. A latent autoencoder

Denoising millions of pixels at every step is expensive, so most systems work in a compressed **latent space**. An autoencoder, trained beforehand and then frozen, compresses each image and decodes it back:

- Stable Diffusion's original autoencoder maps a 512 × 512 × 3 image to a 64 × 64 × 4 latent: 8× smaller per side and **48× fewer values**.
- The decoder is trained with perceptual and adversarial losses, so it restores sharp textures that a plain pixel loss would blur.
- Later systems use latents with more channels (16 rather than 4) to keep finer detail, such as small text, while compressing just as much spatially.

The diffusion model never sees pixels. It learns to generate latents, and the decoder turns the final latent into an image.

### 2. Text encoders

The prompt is turned into a sequence of vectors by one or more frozen text encoders. Early systems used CLIP's text encoder. Larger language encoders, such as T5, understand long and detailed prompts much better, including spelling out text to render in the image. Many systems combine several encoders.

### 3. The denoising network

The denoiser takes a noisy latent, the noise level and the text vectors, and predicts the noise (or a related target). The text usually enters through **cross-attention**: queries come from image positions, and keys and values from the text tokens.

Architectures moved from convolutional **U-Nets** to **diffusion transformers (DiT)**, which cut the latent into patches and process them as tokens, like a vision transformer. Transformers scale more predictably with compute, and some designs process image and text tokens together in one joint attention. Many recent models also train with **flow matching**, which learns straight paths from noise to data and samples in fewer steps.

## Classifier-free guidance in practice

**Classifier-free guidance (CFG)** trains one network to predict noise both with the prompt and, by dropping the prompt about 10% of the time, without it. At sampling time, both predictions are made and extrapolated away from the unconditional one:

$$\hat{\epsilon} = \epsilon_\emptyset + w\,(\epsilon_c - \epsilon_\emptyset)$$

Here $\epsilon_c$ is the prediction with the prompt, $\epsilon_\emptyset$ without it, and $w$ is the guidance scale.

- $w = 1$ is plain conditional sampling. Typical values are around 4 to 8.
- Higher $w$ follows the prompt more closely, but images become oversaturated, high-contrast and less varied.
- **Negative prompts** replace the empty prompt with text describing what to avoid ("blurry, watermark"), so guidance pushes away from it.
- Guidance doubles the work per step, because the network runs twice. Distilled models learn to produce the guided result in one pass.

## Fewer sampling steps

The original samplers needed hundreds or thousands of network evaluations per image. Production systems need far fewer:

- **Better solvers** treat sampling as solving a differential equation, and get good images in 20 to 50 steps.
- **Distillation** trains a student to match many teacher steps in one, through progressive distillation, consistency models or adversarial training. This brings generation down to 1 to 4 steps, fast enough for real-time use, at some cost in diversity and detail.

## Control and personalisation

A prompt alone is a blunt instrument. Common ways to steer generation:

- **Image-to-image and inpainting.** Start denoising from a noised version of an existing image, rather than pure noise, to restyle it. The amount of noise sets how much changes. Inpainting regenerates only a masked region and keeps the rest.
- **ControlNet** adds a trainable copy of the denoiser's encoder that takes a condition image, such as edges, a depth map or a human pose. It feeds into the frozen model through layers initialised to zero, so training starts from the original model's behaviour and the control is learned gradually.
- **Personalisation.** A few photos of a subject or style can be learned with a **LoRA** adapter (see the fine-tuning lessons), by fine-tuning on a new identifier token, or by learning a new word embedding. Image prompt adapters inject the features of a reference image directly, with no training at all.
- **Instruction-based editing.** Models trained on before-and-after image pairs follow edits such as "make it winter".

## Video generation

Video adds time, and with it two hard problems: a huge amount of data, and **consistency** (objects must keep their shape, identity and motion from frame to frame).

- Video latents compress across time as well as space, for example by 4× in time and 8× along each side.
- Diffusion transformers turn these latents into **spacetime patches**, and attend across frames as well as within them. Full spacetime attention is very expensive, so some models alternate spatial and temporal attention.
- Models are often trained on images and videos together, at mixed lengths, resolutions and aspect ratios. Image data teaches appearance, and video teaches motion.
- Clips are typically seconds long. Longer videos are made by extending clips or generating keyframes first, and keeping characters and scenes consistent across shots is still an open problem.

Video models are sometimes called "world simulators", because generating plausible video requires some grasp of 3-D structure, physics and object permanence. They still make physically impossible errors: objects appearing from nowhere, hands merging, liquids misbehaving.

## Measuring generated images

Evaluation is notoriously hard, because there is no single right output.

**FID (Fréchet Inception Distance)** compares the distribution of generated images with that of real ones. Both sets are passed through an image classifier (Inception-v3), and a Gaussian is fitted to each set of features. FID is the Fréchet distance between the two Gaussians:

$$\text{FID} = \lVert \mu_r - \mu_g \rVert^2 + \operatorname{Tr}\big(\Sigma_r + \Sigma_g - 2 (\Sigma_r \Sigma_g)^{1/2}\big)$$

Lower is better. FID captures both quality and diversity, since dropping modes changes the covariance. But it needs thousands of images to be stable, it depends on a classifier trained on ImageNet, and it can disagree with human judgement.

Other measures fill the gaps:

- **CLIP score** measures prompt faithfulness: the cosine similarity between CLIP embeddings of each image and its prompt, scaled by 100 and averaged. It inherits CLIP's blind spots with counting and composition.
- **Compositional benchmarks** check specific skills with automated detectors: the right number of objects, colours bound to the right objects, spatial relations, rendered text.
- **Human preference** remains the gold standard. Large-scale side-by-side comparisons, as in public arenas, rank models, and preference models trained on human ratings are used both to evaluate and to fine-tune generators.

## Provenance, safety and rights

Photorealistic generation creates real risks: misinformation, non-consensual imagery, fraud, and the copying of artists' styles or copyrighted characters.

- **Provenance.** Content credentials (the C2PA standard) attach signed metadata describing how an image was made. Invisible **watermarks** embedded by the generator survive mild editing but not determined removal. Neither proves that an unlabelled image is real.
- **Safety filters** screen prompts and outputs, and training data is filtered to reduce harmful content.
- **Data rights** are contested. Models are trained on scraped images whose creators may not have consented, and lawsuits and opt-out schemes are ongoing.

:::exercise
id: gen-fid
title: FID, guidance and CLIP score
--- prompt
Write three functions:

- `fid(feats_a, feats_b)`: each argument has shape `(n, d)`, one feature vector per image. Fit a Gaussian to each set, using the mean and `np.cov(x, rowvar=False)`, and return the Fréchet distance between them. Compute the matrix square root with `scipy.linalg.sqrtm` and keep only its real part, since rounding can leave tiny imaginary parts.
- `cfg(eps_uncond, eps_cond, w)`: return the classifier-free guidance combination.
- `clip_score(image_emb, text_emb)`: for `n` image–prompt pairs, return the mean over pairs of `max(100 × cosine similarity, 0)`.
--- starter
import numpy as np
from scipy.linalg import sqrtm


def fid(feats_a, feats_b):
    mu_a, mu_b = np.mean(feats_a, axis=0), np.mean(feats_b, axis=0)
    return float(np.sum((mu_a - mu_b) ** 2))


def cfg(eps_uncond, eps_cond, w):
    return eps_cond


def clip_score(image_emb, text_emb):
    return 0.0
--- solution
import numpy as np
from scipy.linalg import sqrtm


def fid(feats_a, feats_b):
    a = np.asarray(feats_a, dtype=float)
    b = np.asarray(feats_b, dtype=float)
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = np.real(sqrtm(cov_a @ cov_b))
    return float(np.sum((mu_a - mu_b) ** 2) + np.trace(cov_a + cov_b - 2 * root))


def cfg(eps_uncond, eps_cond, w):
    eps_uncond = np.asarray(eps_uncond, dtype=float)
    return eps_uncond + w * (np.asarray(eps_cond, dtype=float) - eps_uncond)


def clip_score(image_emb, text_emb):
    i = np.asarray(image_emb, dtype=float)
    t = np.asarray(text_emb, dtype=float)
    cos = np.sum(i * t, axis=1) / (np.linalg.norm(i, axis=1) * np.linalg.norm(t, axis=1))
    return float(np.mean(np.maximum(100 * cos, 0)))
--- tests
import numpy as np

rng = np.random.default_rng(0)
a = rng.normal(size=(4000, 3)) @ np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
assert abs(fid(a, a)) < 1e-6, "Identical feature sets have FID 0"

b = 2 * a + 1
mu = a.mean(axis=0)
expected = np.sum((mu + 1) ** 2) + np.trace(np.cov(a, rowvar=False))
assert abs(fid(a, b) - expected) < 1e-6, f"Expected {expected:.4f}, got {fid(a, b):.4f}"

c = a - a.mean(axis=0)
d = 3 * c
assert fid(c, d) > 1, "Same mean but different spread must still give a positive FID: include the covariance term"

eu, ec = np.array([0.2, -0.1]), np.array([0.5, 0.3])
assert np.allclose(cfg(eu, ec, 0), eu), "w = 0 gives the unconditional prediction"
assert np.allclose(cfg(eu, ec, 1), ec), "w = 1 gives the conditional prediction"
assert np.allclose(cfg(eu, ec, 7.5), eu + 7.5 * (ec - eu)), "Guidance extrapolates past the conditional prediction"

img = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
txt = np.array([[2.0, 0.0], [0.0, -1.0], [1.0, 0.0]])
assert abs(clip_score(img, txt) - (100 + 0 + 100 / np.sqrt(2)) / 3) < 1e-9, "Clip negative similarities at 0 and average over pairs"
--- hint
For FID, `np.cov(x, rowvar=False)` gives the `d × d` covariance, and `np.real(sqrtm(cov_a @ cov_b))` the matrix square root. For guidance, start from the unconditional prediction and move `w` times the difference towards the conditional one.
:::

:::quiz
Q: An autoencoder compresses a 512 × 512 × 3 image into a 64 × 64 × 4 latent. How many times fewer values does the diffusion model work with?
= 48
E: 786,432 / 16,384 = 48.

Q: With classifier-free guidance, the unconditional prediction is 0.2 and the conditional one is 0.5. What is the guided value at w = 3?
= 1.1 ~ 0.001
E: 0.2 + 3 × (0.5 − 0.2) = 1.1, beyond either prediction.

Q: What typically happens when the guidance scale is set very high?
+ Images follow the prompt closely but become oversaturated and less varied
- Images become blurrier and ignore the prompt
- Sampling becomes faster
- The model stops needing a text encoder
E: Guidance trades diversity and naturalness for prompt adherence.

Q: What does FID compare?
+ The mean and covariance of image-classifier features for generated images against those for real images
- Each generated image with its prompt
- The pixel values of each generated image with its nearest training image
- How quickly two models generate images
E: Lower is better, and it needs thousands of images to be reliable.

Q: How does ControlNet add a new kind of condition, such as a pose or edge map, without damaging the original model?
+ It trains a copy of the encoder beside the frozen model
- It retrains the entire model from scratch with the new condition
- It writes the condition into the text prompt as a list of numbers
- It replaces the autoencoder
E: The copy feeds into the original through zero-initialised layers. At the start of training these add nothing, so the model begins exactly as it was.

Q: Why do video models compress latents across time as well as space?
+ There are far too many values across all the frames
- Videos have no spatial detail that would need to be kept
- Compression across time guarantees physical realism too
- Text encoders can only read the prompts of short videos
E: Compressing them makes attention over space and time affordable. Spacetime patches let a transformer model motion and appearance together.
:::
