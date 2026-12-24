---
id: vision-language-models
title: Vision-Language Models
summary: How language models learned to see. Connecting a vision encoder to an LLM with a projector, a resampler or cross-attention, the two-stage training recipe, high resolution through tiling and token budgets, video, natively multimodal models, evaluation pitfalls, and hallucination.
minutes: 26
xp: 95
tags: vlm, multimodal, llava, visual-instruction-tuning, image-tokens, hallucination
added: 0.5.0
---

A vision-language model (VLM) takes images and text in, and writes text out. Show it a photo of a fridge and ask for a recipe; hand it a scanned invoice and ask for the total; give it a screenshot and ask which button to press. VLMs now read documents, charts, diagrams and user interfaces well enough to power real products, and they are the "eyes" of computer-use agents.

## The basic design: encoder, connector, LLM

Most VLMs are built from three parts:

1. A **vision encoder**, usually a pretrained CLIP- or SigLIP-style vision transformer, turns the image into a grid of patch features.
2. A **connector** maps those features into the LLM's token-embedding space.
3. A pretrained **LLM** reads the resulting "image tokens" alongside the text tokens and writes the answer.

The connectors differ in how they hand over the image:

| Connector | Example | How it works |
|---|---|---|
| Projector | LLaVA (2023) | A linear layer or small MLP maps each patch feature to one LLM token |
| Learned queries | BLIP-2 (2023) | A small transformer with 32 learned query vectors pulls a fixed set of tokens out of the image |
| Cross-attention | Flamingo (2022) | New cross-attention layers inside a frozen LLM attend to the image features |

The simple **projector** won out in open models. It keeps every patch, so fine detail survives, and it is easy to train. Its cost is the number of tokens: a 336 × 336 image with 14-pixel patches becomes a 24 × 24 grid, which is **576 tokens** for a single small image.

Flamingo's design had an advantage of its own: it was trained on web pages with images and text interleaved, so it could learn new tasks from a few examples given in the prompt, just as LLMs do.

### Natively multimodal models

Rather than bolting an encoder onto a finished LLM, some models are trained on mixed images and text from the start. Image patches can be embedded directly into the transformer, or turned into discrete tokens from a learned codebook so that the model can also *generate* images token by token. The leading proprietary assistants are described by their makers as natively multimodal, handling images, audio and text in one network.

## Training in two stages

The recipe popularised by LLaVA is cheap and effective:

1. **Alignment.** Freeze the vision encoder and the LLM, and train only the projector on a few hundred thousand image–caption pairs. The projector learns to translate visual features into the "language" the LLM already understands.
2. **Visual instruction tuning.** Unfreeze the LLM (the vision encoder usually stays frozen) and train on multimodal conversations: questions about images, detailed descriptions, reasoning about what is shown. The original LLaVA created 158,000 such conversations by giving a text-only LLM the captions and object boxes of images and asking it to write the dialogues.

Later models mainly improved the **data**. They added OCR, documents, charts, tables, screenshots, maths diagrams, grounding data (questions answered with bounding boxes), and much more synthetic data. Many also unfreeze the vision encoder in later stages, and finish with preference training, as text LLMs do.

## Resolution and the token budget

Reading a receipt or a dense chart needs far more pixels than 336 × 336. But a vision transformer is trained at a fixed input size, and image tokens are expensive: they fill the LLM's context and slow down every response.

**Dynamic tiling** (often called "AnyRes") handles large images with a fixed-size encoder:

1. Choose a grid of tiles, such as 2 × 2 or 3 × 1, whose shape fits the image's aspect ratio, within a maximum tile count.
2. Resize the image to fill that grid, cut it into tiles, and encode each tile separately at the encoder's native resolution.
3. Add a downscaled **thumbnail** of the whole image, so the model also sees the global layout.

A 2 × 2 grid plus a thumbnail at 576 tokens each costs 2,880 tokens. To keep that affordable, models **merge neighbouring patches**: grouping each 2 × 2 block of patch features into one token cuts the count by 4×, often with little loss.

Some models skip fixed tiles altogether. They feed patches from an image at its native resolution and aspect ratio, and use 2-D position encodings so the model knows where each patch sits.

The practical lesson for building on VLMs: **image tokens are a cost you control.** Downscale images when fine detail doesn't matter, crop to the region of interest when it does, and measure how accuracy and latency change.

## Video

A video is a sequence of images, so the simplest approach samples frames, for example one per second, and encodes each one. A minute of video at even 64 tokens per frame is 3,840 tokens. Models therefore pool tokens across space and time, pick frames adaptively, or compress with encoders trained on video. Understanding *what happened when*, such as the order of events, remains harder than describing a single frame.

## Evaluating VLMs

Common benchmarks test different skills:

- **Documents and text:** DocVQA, ChartQA, TextVQA, OCR-focused tests.
- **Expert reasoning:** MMMU (college-level questions across disciplines, with diagrams), MathVista.
- **General ability:** multiple-choice suites covering perception and reasoning.
- **Hallucination:** POPE asks yes-or-no questions ("Is there a dog in the image?") about objects that are or aren't present.

Two pitfalls deserve attention:

- **Blind baselines.** Many benchmark questions can be answered from the text alone, using common sense or language patterns. Always check how a model scores with the image removed. A high score that barely drops without the image says little about vision.
- **Contamination.** Benchmark images and questions leak into web-scale training data. As with text LLMs, build a private test set from your own use case.

## Hallucination and grounding

VLMs sometimes describe things that aren't there: a fork beside a plate, because forks usually are. The language model's priors outvote weak visual evidence. Hallucination is worse for small objects, cluttered scenes, long descriptions and leading questions.

What helps:

- **Grounding.** Train and prompt models to point at their evidence with boxes or coordinates. A claim tied to a location can be checked.
- **Preference training** on pairs of faithful and hallucinated answers.
- **Higher resolution and cropping**, so the evidence is actually visible.
- **Verification** in the application: cross-check extracted fields (does the invoice total equal the sum of the line items?) and ask for "not visible" answers rather than guesses.

Grounding is also the core skill of **GUI agents**. To use a computer, a model must look at a screenshot and output where to click. Accurate pointing at small interface elements, at high resolution, is what separates usable computer-use agents from frustrating ones.

:::exercise
id: vlm-anyres
title: Choosing a tile grid
--- prompt
Implement dynamic tiling.

`best_grid(width, height, max_tiles, tile=336)` considers every grid of `cols × rows` tiles with `cols, rows ≥ 1` and `cols * rows ≤ max_tiles`. For each, the canvas is `cols * tile` pixels wide and `rows * tile` high:

- the image is scaled by `scale = min(canvas_w / width, canvas_h / height)` to fit the canvas, giving a resized size of `int(width * scale)` by `int(height * scale)`;
- its **effective resolution** is the resized area, but never more than the original area `width * height` (upscaling adds no detail);
- the **wasted area** is the canvas area minus the effective resolution.

Return `(cols, rows)` for the grid with the highest effective resolution, breaking ties by the smallest wasted area.

`image_tokens(width, height, max_tiles, tile=336, patch=14, merge=1)` returns the total number of image tokens: every tile of the best grid, plus one thumbnail, each giving `(tile // patch) ** 2` patches, divided by `merge ** 2` when neighbouring `merge × merge` patches are combined into one token.
--- starter
def best_grid(width, height, max_tiles, tile=336):
    return (1, 1)


def image_tokens(width, height, max_tiles, tile=336, patch=14, merge=1):
    return (tile // patch) ** 2
--- solution
def best_grid(width, height, max_tiles, tile=336):
    best, best_key = None, None
    for cols in range(1, max_tiles + 1):
        for rows in range(1, max_tiles // cols + 1):
            canvas_w, canvas_h = cols * tile, rows * tile
            scale = min(canvas_w / width, canvas_h / height)
            effective = min(int(width * scale) * int(height * scale), width * height)
            wasted = canvas_w * canvas_h - effective
            key = (effective, -wasted)
            if best_key is None or key > best_key:
                best, best_key = (cols, rows), key
    return best


def image_tokens(width, height, max_tiles, tile=336, patch=14, merge=1):
    cols, rows = best_grid(width, height, max_tiles, tile)
    return (cols * rows + 1) * (tile // patch) ** 2 // merge ** 2
--- tests
assert tuple(best_grid(336, 336, 6)) == (1, 1), "A small square image needs one tile: bigger grids only add waste"
assert tuple(best_grid(1344, 672, 6)) == (3, 2), f"A 2:1 image with up to 6 tiles: expected (3, 2), got {best_grid(1344, 672, 6)}"
assert tuple(best_grid(672, 2016, 6)) == (1, 3), "A tall 1:3 image fits a single column of three tiles"
assert tuple(best_grid(1344, 1344, 4)) == (2, 2)
assert tuple(best_grid(1344, 1344, 9)) == (3, 3), "With more tiles allowed, a large image uses them"
assert image_tokens(1344, 672, 6) == 7 * 576, "Six tiles plus a thumbnail, 576 tokens each"
assert image_tokens(1344, 672, 6, merge=2) == 7 * 144, "Merging 2 × 2 patches cuts tokens by 4"
assert image_tokens(336, 336, 6) == 2 * 576, "Even a one-tile image gets a thumbnail"
assert tuple(best_grid(2016, 336, 6)) == (6, 1) and tuple(best_grid(336, 2016, 6)) == (1, 6), "A 6:1 panorama uses a single row of six tiles, and a 1:6 one a single column"
--- hint
Loop over `cols` from 1 to `max_tiles`, and `rows` from 1 to `max_tiles // cols`. Comparing tuples `(effective, -wasted)` picks the highest effective resolution and, among equals, the least waste.
:::

:::quiz
Q: A ViT encoder with 14-pixel patches reads a 336 × 336 image. How many image tokens does a LLaVA-style projector pass to the LLM?
= 576
E: 336 / 14 = 24 patches per side, and 24 × 24 = 576.

Q: In the first stage of LLaVA-style training, what is trained?
+ Only the projector, on image–caption pairs
- Only the vision encoder, on the labels of ImageNet, until it matches the language model
- The whole model, on conversations
- Only the LLM, on text without images
E: The vision encoder and the LLM stay frozen. The projector learns to translate visual features into token embeddings the LLM already understands.

Q: A VLM tiles an image into a 2 × 2 grid and adds a thumbnail, with 576 tokens per tile. How many image tokens is that?
= 2880
E: Five tiles in total (four plus the thumbnail) × 576 = 2,880.

Q: Why should you check a VLM benchmark score with the images removed?
+ Many questions can be answered from the text alone
- Removing images makes the benchmark harder for humans
- Images leak the answers into the prompt
- It measures the speed of the vision encoder and nothing else
E: A "blind" baseline separates visual understanding from language priors.

Q: What does the POPE benchmark measure?
+ Whether a model reports objects that aren't there
- How accurately a model outlines objects at the pixel level
- How fast a model processes each of the frames in a video
- How good the images are that a model generates from text
E: It asks yes-or-no questions about objects. Asking about absent objects reveals whether a model reports what it expects rather than what it sees.

Q: Why do many VLMs merge each 2 × 2 block of patch features into one token?
+ To cut the number of image tokens by four at little cost
- To increase the image resolution, because every token then covers a smaller patch
- Because LLMs can only read square images
- To remove the need for a vision encoder
E: Image tokens are expensive, and neighbouring patches carry overlapping information.
:::
