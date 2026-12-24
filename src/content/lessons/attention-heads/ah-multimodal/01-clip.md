---
id: clip
title: "CLIP: Learning to See from Language"
summary: How one contrastive model learned a shared space for images and text from web captions. CLIP's training recipe, zero-shot classification with prompts and prompt ensembles, robustness, its many uses in search, data filtering and generation, its blind spots, and successors such as SigLIP.
minutes: 24
xp: 90
tags: clip, multimodal, contrastive-learning, zero-shot, siglip
added: 0.5.0
---

Classic image classifiers learn a fixed list of labels from hand-labelled examples: ImageNet's 1,000 classes took years of human effort to build. Yet the web already holds billions of images with text next to them: alt text, captions, titles. In 2021, **CLIP** (Contrastive Language–Image Pretraining) showed how to learn from them at scale. The result was a model that recognises almost any concept you can describe in words, with no task-specific training at all.

## Training: match images to their captions

CLIP has two encoders:

- an **image encoder**, either a ResNet or a vision transformer;
- a **text encoder**, a transformer.

Each maps its input to a vector in the same shared space, scaled to unit length. Training uses a batch of $N$ image–caption pairs. Compute all $N \times N$ cosine similarities between the images and the captions, multiply them by a learned scale (one over a temperature), and treat the result as two classification problems:

- each image must pick out its own caption among the $N$ in the batch;
- each caption must pick out its own image.

The loss is the average of the two cross-entropies. It is the same InfoNCE idea as in the self-supervised vision lesson, but the positive pair is an image and its text instead of two views of one image.

The scale of the original is part of the story:

- **400 million** image–text pairs collected from the web;
- batches of **32,768**, so each image is contrasted with 32,767 wrong captions at every step;
- a temperature learned during training, with the scale capped at 100 to keep training stable.

The authors first tried to train a model to *generate* each image's caption word by word. It learned far more slowly. Matching is easier than writing: the model only has to tell which caption goes with which image, not reproduce exact wording.

## Zero-shot classification

Once trained, CLIP can classify images into categories it was never trained on:

1. Write one text prompt per class, such as "a photo of a dog." and "a photo of a cat.".
2. Embed the prompts with the text encoder. These vectors act as the weights of a linear classifier.
3. Embed the image, and predict the class whose prompt vector is most similar.

No labelled examples are needed, and changing the label set means writing new prompts. The largest CLIP matched the ImageNet accuracy of the original supervised ResNet-50, about 76%, without using any of ImageNet's 1.28 million labelled training images.

The lab trains a miniature version on pictures of coloured shapes. Watch the matching pairs light up along the diagonal, then see how well it names combinations of colour and shape that were never in its training data.

:::widget image-text
:::

### Prompts matter

A bare class name is ambiguous ("crane" the bird or the machine?) and unlike typical captions. Two simple tricks helped a lot:

- **Prompt templates.** "A photo of a {label}." raised ImageNet accuracy by about 1.3 points over the bare label. Domain-specific templates help more, such as "a satellite photo of {label}." or "a photo of {label}, a type of pet.".
- **Prompt ensembles.** Embed many templates per class ("a blurry photo of a {label}.", "a drawing of a {label}.", "a close-up photo of a {label}." and so on), average the normalised embeddings, and normalise again. With 80 templates, ImageNet accuracy rose by another 3.5 points, at no extra cost per image, because the averaged class vectors are computed once.

### Robust to shifts

Models trained on ImageNet often lose a lot of accuracy on sketches, cartoons or unusual photos of the same classes. Zero-shot CLIP lost far less: on several such shifted test sets, it beat ImageNet models of equal ImageNet accuracy by wide margins. The diversity of web data, rather than the architecture, appears to be the reason.

Fine-tuning CLIP on ImageNet raises ImageNet accuracy but gives back much of that robustness. A simple remedy is to average the weights of the fine-tuned and zero-shot models, which keeps most of both benefits (see the model merging lesson).

## What the shared space is used for

CLIP's embeddings became a basic building block:

- **Search.** Embed a photo collection once; then any text query, or an example image, retrieves matching photos.
- **Data filtering.** Large open image–text datasets kept only the pairs whose CLIP similarity passed a threshold, removing captions unrelated to their images.
- **Image generation.** Early text-to-image systems such as Stable Diffusion used a CLIP text encoder to turn prompts into conditioning vectors.
- **Vision-language models.** Many VLMs use a CLIP-style vision encoder to turn images into features an LLM can read (next lesson).
- **Evaluation.** The *CLIP score*, the similarity between a generated image and its prompt, is a common automatic measure of prompt faithfulness.

## Blind spots

CLIP learned from captions, and inherits their gaps:

- **Composition.** CLIP often behaves like a bag of words: "a horse riding an astronaut" and "an astronaut riding a horse" get similar embeddings. Benchmarks that swap word order to test relations, attributes and counting show CLIP-style models near chance on many items.
- **Counting and fine detail.** Captions rarely say exactly how many objects there are, or name the precise model of a car or species of bird, so CLIP is weak at both.
- **Typographic attacks.** CLIP reads text in images very well, sometimes too well. A paper label saying "iPod" stuck on an apple can make it classify the apple as an iPod.
- **Social bias.** Web data carries stereotypes. The original authors found that CLIP put photos of people into offensive or crime-related categories at rates that differed by race and gender, a reminder to audit zero-shot classifiers before using them on people.

## After CLIP

- **ALIGN** (2021) used 1.8 billion noisier pairs with minimal filtering, and showed that scale can make up for noise.
- **OpenCLIP** reproduced CLIP on open datasets of up to billions of pairs, made the models public and measured how performance scales with data, model size and compute.
- **Better data.** Later work found that how the pairs are chosen matters as much as how many there are. Balancing concepts and filtering with trained models gave better results from fewer pairs.
- **SigLIP** (2023) replaced the softmax over the whole batch with a **sigmoid loss**. Each image–text pair becomes an independent yes-or-no question: do these match? No normalisation across the batch is needed, which simplifies distributed training and works better with smaller batches. SigLIP encoders are now common in VLMs.

:::exercise
id: clip-zero-shot
title: Zero-shot classification and the CLIP loss
--- prompt
Write three functions with NumPy:

- `class_vectors(text_emb)`: `text_emb` has shape `(classes, templates, d)`, holding the embedding of every prompt template for every class. Scale each embedding to unit length, average over templates, and scale each average to unit length again. Return shape `(classes, d)`.
- `predict(image_emb, class_vecs)`: scale the `(n, d)` image embeddings to unit length and return, for each image, the index of the most similar class vector.
- `clip_loss(image_emb, text_emb, temperature)`: for `n` matching pairs, scale both sets to unit length, form the `(n, n)` logits as cosine similarity divided by the temperature, and return the mean of the image-to-text and text-to-image cross-entropies, where pair `i` is the right answer for row and column `i`. It must stay finite for tiny temperatures.
--- starter
import numpy as np


def class_vectors(text_emb):
    return np.asarray(text_emb).mean(axis=1)


def predict(image_emb, class_vecs):
    return np.zeros(len(image_emb), dtype=int)


def clip_loss(image_emb, text_emb, temperature):
    return 0.0
--- solution
import numpy as np


def _unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def class_vectors(text_emb):
    return _unit(_unit(text_emb).mean(axis=1))


def predict(image_emb, class_vecs):
    return np.argmax(_unit(image_emb) @ np.asarray(class_vecs).T, axis=1)


def _cross_entropy_diagonal(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return -np.mean(np.diag(log_probs))


def clip_loss(image_emb, text_emb, temperature):
    logits = _unit(image_emb) @ _unit(text_emb).T / temperature
    return (_cross_entropy_diagonal(logits) + _cross_entropy_diagonal(logits.T)) / 2
--- tests
import numpy as np
from scipy.special import log_softmax

T = np.array([
    [[10.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.1]],
])
V = np.asarray(class_vectors(T))
assert V.shape == (2, 3), f"Expected shape (2, 3), got {V.shape}"
assert np.allclose(np.linalg.norm(V, axis=1), 1), "Class vectors should have unit length"
expected0 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
assert np.allclose(V[0], expected0), "Normalise each template embedding before averaging, so a long vector can't dominate"

imgs = np.array([[5.0, 4.0, 0.1], [0.0, 1.0, 3.0], [0.2, 0.0, -1.0]])
assert list(np.asarray(predict(imgs, V))) == [0, 1, 0]

rng = np.random.default_rng(0)
I = rng.normal(size=(6, 4))
X = I + 0.3 * rng.normal(size=(6, 4))
def ref(I, X, t):
    In = I / np.linalg.norm(I, axis=1, keepdims=True)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    L = In @ Xn.T / t
    return -(np.mean(np.diag(log_softmax(L, axis=1))) + np.mean(np.diag(log_softmax(L.T, axis=1)))) / 2
assert abs(clip_loss(I, X, 0.07) - ref(I, X, 0.07)) < 1e-9, "Average the image-to-text and text-to-image cross-entropies"
same = clip_loss(I, I, 1.0)
assert abs(same - ref(I, I, 1.0)) < 1e-9
tiny = clip_loss(I, X, 1e-4)
assert np.isfinite(tiny), "Subtract each row's maximum before exponentiating, so tiny temperatures don't overflow"
assert abs(tiny - ref(I, X, 1e-4)) < 1e-6 * max(1.0, abs(ref(I, X, 1e-4)))
--- hint
Write a helper that scales vectors to unit length along the last axis. For the loss, a numerically stable log-softmax subtracts each row's maximum before exponentiating; the loss for one direction is minus the mean of the diagonal of the log-softmax matrix. Use the transposed logits for the other direction.
:::

:::quiz
Q: CLIP trained with batches of 32,768 image–text pairs. How many wrong captions is each image contrasted with at every step?
= 32767
E: Every other caption in the batch serves as a negative.

Q: How does CLIP classify an image into classes it was never trained on?
+ It picks the class whose text embedding is closest to the image's
- It generates a caption for the image, and then searches it for the name of each class
- It fine-tunes on a few labelled examples of each class first
- It compares the image with stored training images of each class
E: Each class gets a text prompt, such as "a photo of a dog". The prompt embeddings act as the weights of a linear classifier, written in words.

Q: An image has cosine similarity 0.30 with the prompt for class A and 0.25 with class B. With CLIP's logit scale of 100, what probability does the softmax give class A?
= 0.993 ~ 0.002
E: The logits are 30 and 25, so P(A) = 1 / (1 + e^(−5)) ≈ 0.993. The temperature turns small cosine differences into confident predictions.

Q: What is a prompt ensemble?
+ Averaging several templates for each class
- Several CLIP models voting on each image, with equal weights
- A prompt that lists every class at once
- Asking an LLM to rewrite the image's caption
E: The normalised text embeddings are combined into one class vector. Averaging smooths out the quirks of any single wording, and costs nothing per image.

Q: A paper label reading "iPod" is stuck on an apple, and CLIP now says the photo shows an iPod. What is this called?
+ A typographic attack
- Prompt ensembling
- Mode collapse
- Exposure bias
E: CLIP learned to read text in images from its captions, and the written word can outweigh the object.

Q: What does SigLIP change compared with CLIP?
+ It scores each image–text pair on its own
- It removes the text encoder, and reads text as pixels
- It trains only on ImageNet labels, which are cleaner
- It generates captions instead of matching them
E: It uses a sigmoid, so no softmax over the whole batch is needed. Independent yes-or-no decisions simplify distributed training and work well with smaller batches.
:::
