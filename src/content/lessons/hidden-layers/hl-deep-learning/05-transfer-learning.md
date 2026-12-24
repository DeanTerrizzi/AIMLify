---
id: transfer-learning
title: Transfer Learning and Fine-Tuning
summary: Reusing pretrained models: feature extraction, linear probes, full and partial fine-tuning, learning rates, catastrophic forgetting and when to use each.
minutes: 18
xp: 70
tags: transfer learning, fine-tuning, pretrained models
---

Training a large model from scratch takes enormous data and compute. Fortunately you rarely need to. A model pretrained on a broad task (ImageNet classification, next-token prediction on web text) has already learned general features: edges and textures, syntax and facts. **Transfer learning** reuses those features for your problem, often with a few hundred or a few thousand labelled examples instead of millions. It's how most real-world deep learning gets done.

## The options, from cheapest to most flexible

| Approach | What you train | Data needed | Risk |
|---|---|---|---|
| **Zero-/few-shot prompting** (language models) | Nothing; you describe the task in the prompt | None to a handful | Limited control |
| **Feature extraction** (linear probe) | A small head (often logistic regression) on frozen features | Small | Underfits if the features don't fit your domain |
| **Partial fine-tuning** | The last few layers plus the head | Moderate | Modest |
| **Parameter-efficient fine-tuning** (LoRA, adapters) | Small added modules; the base stays frozen | Moderate | Low memory cost; strong results |
| **Full fine-tuning** | Everything | Larger | Overfitting and catastrophic forgetting |

## Making fine-tuning work

- **Lower learning rates.** Pretrained weights are already good; large steps destroy them. Learning rates 10–100× smaller than for training from scratch are typical, sometimes smaller still for early layers (**discriminative learning rates**).
- **Train the head first.** A randomly initialised head sends large, noisy gradients into the pretrained body. Train the head alone for a while, then unfreeze.
- **Match the preprocessing.** Use the same input normalisation, image size or tokenizer the model was pretrained with.
- **Watch validation closely.** Fine-tuning on small data overfits fast; use early stopping.

## Catastrophic forgetting

Fine-tuning on a narrow task can erase general abilities the model had before. A language model fine-tuned on legal documents may get worse at everything else. Mitigations: lower learning rates, fewer steps, mixing in some general data, parameter-efficient methods (the base weights don't change at all) and regularising towards the original weights.

## Which approach when?

- **Little labelled data, domain close to pretraining**: a linear probe on good embeddings is a fast, strong baseline.
- **Moderate data, a different domain** (medical images, legal text): fine-tune, at least partially.
- **Large language models**: start with prompting and retrieval; fine-tune (often with LoRA) when you need consistent formats or behaviour, lower latency, or a smaller model to match a larger one. The LLM Engineering module discusses this choice in depth.

:::callout interview Interview insight
"You have 2,000 labelled chest X-rays. How would you build a classifier?" A strong answer: start from an ImageNet-pretrained (or, better, a medical-imaging-pretrained) model, train a linear probe as a baseline, then fine-tune with a small learning rate, heavy augmentation and early stopping. Use patient-level splits, report sensitivity and specificity with confidence intervals, and validate on data from a different hospital.
:::

:::quiz
Q: Why do fine-tuning learning rates tend to be much smaller than when training from scratch?
+ Large updates would destroy what's been learned
- Small learning rates make training faster than large ones
- The optimiser requires it when it starts from trained weights
E: You want to adjust useful features, not overwrite them.

Q: What is catastrophic forgetting?
+ A fine-tuned model losing abilities it had before fine-tuning
- A model forgetting its training data after deployment
- The loss of weights when saving a checkpoint
E: Updating all weights for a narrow task can overwrite general knowledge.

Q: You have 300 labelled examples in a domain similar to the pretraining data. What is a sensible first approach?
+ A linear probe on frozen pretrained features
- Full fine-tuning of every layer for 100 epochs
- Training a new model from scratch
E: With very little data, a small head on strong features is fast, robust and hard to overfit.

Q: Why train the new classification head before unfreezing the pretrained layers?
+ A random head sends large, noisy gradients into the pretrained body
- Heads train faster on GPUs
- It's required for any convolutional network
E: Once the head is sensible, the gradients reaching the body are meaningful.
:::
