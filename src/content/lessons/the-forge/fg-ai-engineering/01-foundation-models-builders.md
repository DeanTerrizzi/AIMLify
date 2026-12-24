---
id: foundation-models-builders
title: Building on Foundation Models
summary: What changes when you build products on large pretrained models instead of training your own. The AI engineering stack, living with a probabilistic component, hallucination, and the cost and latency arithmetic every builder needs.
minutes: 20
xp: 80
tags: ai engineering, foundation models, hallucination, latency, cost
added: 0.5.0
---

For most of machine learning's history, building an ML product meant collecting data and training a model for one task. Today many products start from a **foundation model**: a large model pretrained on broad data, then adapted by prompting, retrieval or fine-tuning. Building on these models is often called **AI engineering**. It shares a lot with ML engineering, but the centre of gravity moves.

## What changes

| | Classic ML engineering | AI engineering |
|---|---|---|
| Starting point | Your own data, a model trained from scratch | A pretrained model, often behind an API |
| Main work | Features, training, tuning | Adapting: prompts, context, retrieval, fine-tuning |
| Outputs | A class, a number, a ranking | Open-ended text, code, images, actions |
| Evaluation | Accuracy against labels | Much harder: many valid answers |
| Costs | Training compute | Inference: every request costs tokens and time |

Two shifts matter most. **Evaluation becomes the bottleneck**, because there is rarely one correct output. And **the product layer matters more**: when everyone can call the same model, the advantage comes from context, data, workflow and user experience.

## The AI engineering stack

Chip Huyen's book *AI Engineering* divides the work into three layers:

1. **Application**: prompts and context construction, retrieval, tools, evaluation, guardrails, the user interface and feedback.
2. **Model development**: fine-tuning, dataset curation and synthetic data, inference optimisation.
3. **Infrastructure**: serving, compute, monitoring and data storage.

Most teams start, and many stay, in the application layer. Move down only when evaluation shows the layer above has run out of road.

## Living with a probabilistic component

A language model samples its output, so the same input can give different answers. That has consequences:

- **Inconsistency.** Users notice when the same question gets different answers. Lower the temperature, cache answers to repeated questions, and ask for structured output where you can.
- **Temperature 0 isn't a guarantee.** GPU arithmetic isn't exactly reproducible across batch sizes and hardware, so tiny numerical differences can flip a token, and the rest of the answer follows.
- **Self-consistency** turns randomness into a strength for questions with one correct answer: sample several answers, normalise them and take the most common. Agreement between samples is also a useful confidence signal.

## Hallucination

Models sometimes state false things fluently. They're trained to produce plausible continuations, not to check facts, and they can't reliably tell what they know from what merely sounds right. You can't eliminate hallucination, but you can make it rarer and easier to catch:

- **Ground the model**: retrieve the relevant documents and instruct it to answer only from them.
- **Allow abstention**: explicitly permit "I don't know" and reward it in evaluation.
- **Ask for citations** that point to retrieved passages, then check the citations exist and support the claim.
- **Verify** with code, a second model or a search when the stakes are high.

## Cost and latency arithmetic

Every request is priced in **tokens**: input (your prompt and context) and output (the model's answer), usually per million tokens, with output tokens costing several times more than input. Latency has two parts:

$$\text{latency} \approx \text{TTFT} + n_{\text{out}} \times \text{TPOT},$$

where TTFT is the **time to first token** (dominated by processing the input) and TPOT the **time per output token**. A 0.5-second TTFT plus 400 output tokens at 20 ms each is about 8.5 seconds. That's why streaming matters, why long answers feel slow, and why trimming a bloated prompt cuts both cost and TTFT.

:::callout tip Napkin maths before architecture
Before building, estimate. Requests per day × (input tokens × input price + output tokens × output price) gives the daily bill, and 30 times that the monthly one. Output tokens × TPOT gives most of the wait. Many designs are decided by these two numbers alone.
:::

:::exercise
id: aie-self-consistency
title: Self-consistency voting
--- prompt
You sampled several answers to the same question and want the most common one. Answers come back in slightly different forms, so first write `normalise(answer)`:

- strip surrounding whitespace, lower-case, and remove a trailing full stop;
- remove commas used as thousands separators (`"1,000"` → `"1000"`);
- if the result is a number with no fractional part, write it as an integer (`"42.0"` → `"42"`).

Then write `majority_vote(samples)`, returning `(answer, agreement)`: the most common normalised answer and the share of samples that gave it. Break ties in favour of the answer seen first.
--- starter
def normalise(answer):
    return answer


def majority_vote(samples):
    counts = {}
    for s in samples:
        counts[s] = counts.get(s, 0) + 1
    best = max(counts, key=counts.get)
    return best, counts[best] / len(samples)
--- solution
def normalise(answer):
    a = answer.strip().lower()
    if a.endswith("."):
        a = a[:-1].strip()
    plain = a.replace(",", "")
    try:
        value = float(plain)
    except ValueError:
        return a
    if value == int(value):
        return str(int(value))
    return plain


def majority_vote(samples):
    counts = {}
    for s in samples:
        key = normalise(s)
        counts[key] = counts.get(key, 0) + 1
    best = max(counts, key=counts.get)
    return best, counts[best] / len(samples)
--- tests
assert normalise(" 42. ") == "42", "Strip spaces and the trailing full stop"
assert normalise("42.0") == "42", "Whole numbers should lose their .0"
assert normalise("1,000") == "1000", "Remove thousands separators"
assert normalise("Paris") == "paris", "Compare text case-insensitively"
assert normalise("3.5") == "3.5", "Keep genuine decimals"
answer, agreement = majority_vote(["42", "41", "42.0", " 42 ", "forty-two"])
assert answer == "42" and abs(agreement - 0.6) < 1e-9, f"Expected ('42', 0.6), got {(answer, agreement)}"
assert majority_vote(["a", "b"]) == ("a", 0.5), "Break ties in favour of the answer seen first"
assert normalise(" Paris . ") == "paris", "Remove the trailing full stop from text too, and any space it leaves behind"
--- hint
In `normalise`, try `float(a.replace(",", ""))` inside `try`/`except ValueError`; if it works and `value == int(value)`, return `str(int(value))`. In `majority_vote`, count `normalise(s)` instead of `s`. Python dictionaries keep insertion order, and `max` returns the first of several equal maxima, so ties already go to the first answer seen.
:::

:::quiz
Q: A model takes 0.4 s to produce its first token and then 20 ms per output token. About how many seconds does a 300-token answer take?
= 6.4 ~ 2%
E: 0.4 + 300 × 0.02 = 6.4 seconds.

Q: Why can temperature 0 still give different outputs on repeated calls?
+ Rounding differences can tip the choice of a token
- Temperature 0 means maximum randomness, not the minimum
- The model learns a little from each request it receives
- Providers add noise on purpose
E: Floating-point addition isn't associative, and the order of operations changes with batching. A near-tie between two tokens can flip, and the rest of the answer diverges from there.

Q: A support bot sometimes invents refund policies. What is the most effective first step?
+ Have it answer only from retrieved policy documents
- Raise the temperature, so that it considers more options
- Make the system prompt longer, with a list of past mistakes
- Switch to a smaller model, which makes up less by itself
E: Let it say "I don't know" too. Grounding plus permission to abstain removes the pressure to make something up.

Q: What does self-consistency do?
+ Samples several answers and takes the most common
- Fine-tunes the model on its own outputs until it always gives the same answer
- Forces the model to repeat the question
- Sets the temperature to zero
E: For questions with one right answer, majority voting over samples is usually more accurate than a single sample. How often the samples agree also tells you how confident to be.
:::
