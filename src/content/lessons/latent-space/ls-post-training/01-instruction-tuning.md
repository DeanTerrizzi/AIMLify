---
id: instruction-tuning
title: From Base Model to Assistant with Instruction Tuning
summary: What post-training adds to a pretrained model. The training pipeline, chat templates, supervised fine-tuning with loss masking, where instruction data comes from, why a little high-quality data goes a long way, and the risks.
minutes: 22
xp: 100
tags: post-training, instruction tuning, sft, chat templates, llm
---

A freshly pretrained language model is a brilliant autocomplete engine, not an assistant. Ask it a question and it may continue with three more questions, as if completing a quiz sheet. **Post-training** turns that raw capability into a model that follows instructions, holds conversations, uses tools and declines harmful requests. It costs a small fraction of pretraining compute, yet it decides much of what users experience.

## The pipeline

A typical modern recipe:

1. **Pretraining** on trillions of tokens of text and code: knowledge and skills.
2. **Supervised fine-tuning** (SFT), also called instruction tuning, on example conversations: format and behaviour.
3. **Preference optimisation** (RLHF, DPO and relatives; the next two lessons): nudging the model towards responses people prefer.
4. **Reinforcement learning with verifiable rewards** for reasoning, maths and code (lesson 4).

The stages are often repeated and interleaved, and each one has its own evaluations.

## Chat templates

Conversations are serialised into one token sequence using special tokens that mark roles and turns, something like:

```
<|system|>You are a helpful assistant.<|end|>
<|user|>What is 2 + 2?<|end|>
<|assistant|>4<|end|>
```

Every model family has its own template, and using the wrong one at inference time silently degrades quality, a common bug when serving open models. Tool calls and tool results get their own roles or tags in the same way.

## Supervised fine-tuning

SFT is ordinary next-token prediction on curated conversations, with one important twist: **loss masking**. The loss is computed only on the **assistant's** tokens. The model must read the system prompt and user message, but it shouldn't be trained to *generate* them: that would teach it to imitate users and waste capacity. In code, the labels for prompt tokens are set to an ignore value (often −100 in PyTorch) so they contribute nothing to the loss.

Other practical details: sequences are **packed** together to avoid wasting compute on padding, learning rates are much lower than in pretraining, and one to a few epochs is typical, since more causes overfitting.

## Where instruction data comes from

- **Human-written demonstrations**: high quality, expensive, slow.
- **Converted datasets**: existing NLP tasks rewritten as instructions. Google's FLAN work (Wei et al., 2021) showed that instruction tuning on many tasks improves zero-shot performance on unseen ones.
- **Synthetic data**: a strong model writes instructions and answers (Self-Instruct, Alpaca), or a model's own outputs are filtered by quality checks, verifiers or reward models. Most modern post-training data is at least partly synthetic.
- **Distillation**: training a smaller model on a larger model's outputs transfers a surprising amount of capability, including reasoning (subject to the larger model's licence terms).

## Quality beats quantity

The LIMA study (Zhou et al., 2023) fine-tuned a 65B model on just 1,000 carefully curated examples and got responses people often rated as competitive with far more heavily tuned systems. Its authors proposed the **superficial alignment hypothesis**: the knowledge comes from pretraining, and SFT mostly teaches the format and style of responses. The practical lesson is to spend effort on diverse, correct, well-formatted data rather than sheer volume.

## Risks

- **Teaching hallucination**: fine-tuning on answers that require knowledge the model doesn't have can teach it to make things up confidently.
- **Catastrophic forgetting**: narrow fine-tuning can erode general capabilities. Mixing in general data and keeping the learning rate low help.
- **Safety regressions**: even fine-tuning on benign data can weaken a model's refusal behaviour, so re-run safety evaluations after every fine-tune.

:::exercise
id: sft-masked-loss
title: The SFT loss with prompt masking
--- prompt
Write `masked_next_token_loss(logits, tokens, loss_mask)`. `logits` has shape `(T, V)`, where row `t` is the model's prediction for the token **after** position `t`; `tokens` is the sequence of `T` token ids; `loss_mask[t]` is 1 if token `t` is an assistant token to learn and 0 otherwise. Use rows `0 … T−2` to predict tokens `1 … T−1`, weight each target's cross-entropy by its mask value, and return the average over the masked targets. Use a stable log-softmax.
--- starter
import numpy as np

def masked_next_token_loss(logits, tokens, loss_mask):
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-np.mean(logp[np.arange(len(tokens)), tokens]))
--- solution
import numpy as np

def masked_next_token_loss(logits, tokens, loss_mask):
    logits = np.asarray(logits, dtype=float)
    tokens = np.asarray(tokens)
    mask = np.asarray(loss_mask, dtype=float)[1:]
    z = logits[:-1] - logits[:-1].max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    nll = -logp[np.arange(len(tokens) - 1), tokens[1:]]
    return float(np.sum(nll * mask) / np.sum(mask))
--- tests
import numpy as np
V = 10
tokens = np.array([1, 4, 2, 7, 3, 5])
mask = np.array([0, 0, 0, 1, 1, 1])
assert abs(masked_next_token_loss(np.zeros((6, V)), tokens, mask) - np.log(V)) < 1e-9, "Uniform predictions give a loss of ln V"
perfect = np.full((6, V), -20.0)
for t in range(5):
    perfect[t, tokens[t + 1]] = 20.0
assert masked_next_token_loss(perfect, tokens, mask) < 1e-9, "Row t predicts token t + 1: a perfect next-token predictor has zero loss (check your shift)"
bad_prompt = perfect.copy()
bad_prompt[0] = 0.0
bad_prompt[1] = 0.0
assert masked_next_token_loss(bad_prompt, tokens, mask) < 1e-9, "Mistakes on prompt tokens must not count"
bad_answer = perfect.copy()
bad_answer[3] = 0.0
assert abs(masked_next_token_loss(bad_answer, tokens, mask) - np.log(V) / 3) < 1e-6, "One uniform prediction among three assistant targets gives a loss of ln(V) / 3"
--- hint
Shift first: predictions are `logits[:-1]`, targets are `tokens[1:]`, and the mask that matters is `loss_mask[1:]`. Then average the negative log-probabilities over the positions where the mask is 1.
:::

:::quiz
Q: Why is the SFT loss usually computed only on the assistant's tokens?
+ The model should learn to produce responses, not prompts
- Prompt tokens can't be tokenised in the same way as the tokens of an answer
- It makes the model ignore the prompt
E: The prompt is still read as context; it just isn't a training target.

Q: What did the LIMA study suggest?
+ A small, carefully chosen set can go a long way
- Instruction tuning needs millions of examples to work
- Pretraining is unnecessary if the examples are good
E: The study's "superficial alignment hypothesis" says that most knowledge comes from pretraining, and SFT mainly teaches format and style.

Q: You serve an open model with another family's chat template. What is the likely result?
+ Worse and sometimes erratic responses, with no error
- An immediate crash, because the tokenizer refuses any symbols that it doesn't know
- Better responses
E: Templates are part of the model's training distribution, and the special tokens no longer match it.

Q: Which practice helps reduce catastrophic forgetting during fine-tuning?
+ Mixing in general-purpose data
- Training for many more epochs on it
- Removing the chat template from the data
E: Narrow data at high learning rates overwrites general skills.
:::
