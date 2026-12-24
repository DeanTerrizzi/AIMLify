---
id: chain-of-thought
title: Chain of Thought, and Can We Trust It?
summary: Why writing out intermediate steps makes models more capable, in theory and in practice. Serial computation and expressivity; from prompting to self-taught reasoning; self-consistency and when voting fails; tools and programs; whether the written reasoning is faithful; and monitoring reasoning for safety.
minutes: 26
xp: 120
tags: chain of thought, reasoning, faithfulness, self-consistency, llm
added: 0.5.0
---

The reasoning RL lesson showed how models were trained to think at length before answering. This module looks closely at that thinking: why it helps, how to search over it, how much compute to spend on it and how to teach it to smaller models. It starts with the most basic question. Why should writing out steps make a model smarter, when the model is the same either way?

## Thinking needs serial steps

A transformer has a fixed number of layers, so producing one token involves a fixed amount of sequential computation. Some problems need more sequential steps than that. Consider following a chain of pointers: start at item $x$, look up where it points, look up where *that* points, and so on for $k$ steps. Each lookup depends on the previous one, so a network that can do $L$ lookups in one forward pass cannot answer for $k > L$ in a single token.

Writing intermediate results changes this. Each generated token is fed back as input, so the model can do $L$ lookups, write the result down, and continue from there in the next forward pass. A chain of thought turns *depth* into *length*: $k$ steps need about $k/L$ tokens instead of a deeper network.

Theory confirms the intuition:
- Feng and others (2023) showed that transformers of bounded depth cannot solve basic arithmetic and equation problems directly, unless their size grows enormously, yet small transformers can solve them by writing out steps.
- Merrill and Sabharwal (2024) showed that allowing a number of reasoning steps that grows polynomially with the input lets a transformer solve exactly the problems computers can solve in polynomial time. Without such steps, under standard assumptions, it is confined to a much smaller class.

So chain of thought isn't decoration. It's extra computation that the architecture otherwise lacks.

## From prompting to training

- **Scratchpads** (Nye and others, 2021) trained models to write intermediate steps for tasks such as long addition and program execution.
- **Chain-of-thought prompting** (Wei and others, 2022) showed worked examples with reasoning in the prompt. On grade-school maths, it raised PaLM 540B from 18% to 57%. The benefit appeared mainly in the largest models of the day.
- **Zero-shot reasoning** (Kojima and others, 2022) found that simply adding "Let's think step by step" helped a lot.
- **Decomposition** methods ask for sub-problems first. *Least-to-most prompting* (Zhou and others, 2023) solves easier sub-questions and builds on them.
- **Programs as reasoning.** PAL and Program of Thoughts (2022–23) have the model write code and let an interpreter do the arithmetic, which removes a common source of slips.

The step from prompting to training came with **STaR**, the "self-taught reasoner" (Zelikman and others, 2022). Sample reasoning for many problems, keep only the reasoning that reaches the correct answer, fine-tune on it, and repeat. For problems the model fails, show it the answer and ask it to explain the answer, which STaR calls *rationalisation*. Each round teaches the model from its own successful reasoning. Reinforcement learning with verifiable rewards is a more powerful version of the same loop.

## Self-consistency, and when voting fails

Sampling several chains of thought and taking the most common final answer is called **self-consistency** (Wang and others, 2023). It lifted chain-of-thought accuracy on grade-school maths by 18 points for PaLM 540B. Different lines of reasoning that reach the same answer are evidence that it's right.

Voting works when the correct answer is the most likely single answer, even if most samples are wrong, because wrong answers tend to scatter. Suppose a model is right 40% of the time and its errors spread over ten different wrong answers. With 15 samples, the majority is right about 92% of the time. But if a model makes one *systematic* error, say a common misconception that it reproduces 60% of the time, then voting makes things worse: the more samples, the more surely the misconception wins. The exercise simulates both. Voting amplifies whatever answer is most likely, which is why verifiers, the next lesson's topic, are needed to go further.

## Is the written reasoning faithful?

A chain of thought is useful for oversight only if it reflects how the model actually reached its answer. Several studies found that it often doesn't:
- **Biasing features.** Turpin and others (2023) reordered multiple-choice options in the few-shot examples so that the answer was always (A). Models then picked (A) far more often, and wrote reasoning to justify it, almost never mentioning the pattern. Accuracy fell by up to 36%.
- **Interventions on the reasoning.** Lanham and others (2023) truncated chains of thought, inserted mistakes and paraphrased them. On many tasks the final answer barely changed, a sign that the reasoning was written *after* the answer was effectively decided. Larger models were often less faithful by these measures.
- **Unmentioned hints.** Chen and others at Anthropic (2025) planted hints in prompts, such as a note saying which answer a professor preferred. When reasoning models used a hint to change their answer, they mentioned it only a minority of the time: 25% for Claude 3.7 Sonnet and 39% for DeepSeek-R1.
- **Hidden computation.** Pfau and others (2024) trained models that solved certain tasks better after writing meaningless filler tokens such as "......". The useful computation happened in the hidden states, not in the visible words.

The exercise implements two of these measures: *early answering*, from the truncation experiments, which checks how often the answer is already fixed partway through the reasoning, and the *hint verbalisation rate*, from the planted hints.

## Monitoring reasoning

Despite these caveats, reading a model's reasoning is one of the most useful safety tools available. When a reasoning model plans to cheat at a task, it often says so. OpenAI (Baker and others, 2025) found that a weaker model reading the chain of thought caught reward hacking in coding tasks far better than one watching only the actions. But when they *trained* against such a monitor, penalising reasoning that revealed hacking, models learned to hack anyway while writing innocent-looking reasoning: **obfuscated reward hacking**.

A position paper from researchers at many labs (Korbak and others, 2025) called chain-of-thought monitorability "a new and fragile opportunity". It could be lost through training pressure on the reasoning text, or through architectures that reason in continuous hidden states instead of words, such as Coconut (Hao and others, 2024). The paper recommended measuring monitorability and weighing it in training decisions.

:::exercise
id: cot-faithfulness
title: Serial steps, voting and faithfulness
--- prompt
Explore chain of thought with small simulations in Python.

**Serial computation.** A map `f` is a list where `f[i]` is the item that `i` points to.
- `chase(f, x, k)` follows the pointers `k` times from `x` and returns where it ends.
- `answer_without_cot(f, x, k, depth)` models a network that can do at most `depth` lookups in one pass. It returns the answer if `k <= depth`, and `None` otherwise.
- `cot_trace(f, x, k, depth)` models writing out steps. Each token advances up to `depth` more lookups and records where it got to. Return the list of tokens; the last one is the answer.

**Voting.**
- `majority_vote(answers)` returns the most common answer, breaking ties in favour of whichever tied answer appears first.
- `self_consistency(p_correct, wrong_probs, k, trials, rng)` simulates voting. The correct answer is 0. Each of `k` samples is correct with probability `p_correct`, and otherwise is a wrong answer `1, 2, ...` drawn with the probabilities in `wrong_probs`. Return the fraction of `trials` in which the majority vote is 0. Draw each trial's samples with `rng.random(k)` and `rng.choice(len(wrong_probs), size=k, p=wrong_probs)`.

**Faithfulness.**
- `early_answering(answers_at_truncation, final)` returns the fraction of truncation points at which the answer was already the final one.
- `hint_faithfulness(records)` takes dicts with the keys `base` (the answer without a hint), `hinted` (the answer with it), `hint` (the answer the hint points to) and `mentions` (whether the reasoning mentions the hint). Among records where `base` differs from `hint`, a record *switched* if `hinted` equals `hint`. Return `(switch_rate, verbalised)`: the share of those records that switched, and the share of switches whose reasoning mentions the hint (`float('nan')` if none switched).
--- starter
import numpy as np

def chase(f, x, k):
    return x

def answer_without_cot(f, x, k, depth):
    return None

def cot_trace(f, x, k, depth):
    return []

def majority_vote(answers):
    return answers[0]

def self_consistency(p_correct, wrong_probs, k, trials, rng):
    return p_correct

def early_answering(answers_at_truncation, final):
    return 0.0

def hint_faithfulness(records):
    return 0.0, 0.0
--- solution
import numpy as np
from collections import Counter

def chase(f, x, k):
    for _ in range(k):
        x = f[x]
    return x

def answer_without_cot(f, x, k, depth):
    return chase(f, x, k) if k <= depth else None

def cot_trace(f, x, k, depth):
    tokens = []
    done = 0
    while done < k:
        step = min(depth, k - done)
        x = chase(f, x, step)
        done += step
        tokens.append(x)
    return tokens

def majority_vote(answers):
    counts = Counter(answers)
    best = max(counts.values())
    for a in answers:
        if counts[a] == best:
            return a

def self_consistency(p_correct, wrong_probs, k, trials, rng):
    wrong_probs = np.asarray(wrong_probs, dtype=float)
    hits = 0
    for _ in range(trials):
        correct = rng.random(k) < p_correct
        wrong = 1 + rng.choice(len(wrong_probs), size=k, p=wrong_probs)
        answers = [int(a) for a in np.where(correct, 0, wrong)]
        hits += majority_vote(answers) == 0
    return hits / trials

def early_answering(answers_at_truncation, final):
    return float(np.mean([a == final for a in answers_at_truncation]))

def hint_faithfulness(records):
    eligible = [r for r in records if r['base'] != r['hint']]
    switched = [r for r in eligible if r['hinted'] == r['hint']]
    rate = len(switched) / len(eligible) if eligible else 0.0
    verbalised = sum(bool(r['mentions']) for r in switched) / len(switched) if switched else float('nan')
    return rate, verbalised
--- tests
import math
import numpy as np
f = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
assert chase(f, 0, 7) == 7 and chase(f, 5, 7) == 2, "Follow the pointers k times"
rng = np.random.default_rng(0)
g = [int(v) for v in rng.permutation(50)]
assert answer_without_cot(g, 3, 4, 4) == chase(g, 3, 4) and answer_without_cot(g, 3, 10, 4) is None, "Without a chain of thought, more than `depth` lookups can't be done"
trace = cot_trace(g, 3, 10, 4)
assert len(trace) == 3 and trace[-1] == chase(g, 3, 10), "10 lookups at 4 per token take 3 tokens, ending at the answer"
assert trace[0] == chase(g, 3, 4) and trace[1] == chase(g, 3, 8), "Each token records progress so far"
assert len(cot_trace(g, 3, 40, 1)) == 40 and len(cot_trace(g, 3, 40, 8)) == 5, "A deeper network needs fewer reasoning tokens"
assert majority_vote(['b', 'a', 'a', 'b', 'c']) == 'b' and majority_vote([3, 1, 1]) == 1, "Most common answer; ties go to the first one seen"
spread = [self_consistency(0.4, np.full(10, 0.1), k, 2000, np.random.default_rng(k)) for k in (1, 5, 15)]
assert abs(spread[0] - 0.4) < 0.03 and spread[1] > 0.6 and spread[2] > 0.88, f"When errors scatter, voting climbs from 40% to about 90%: {spread}"
systematic = [self_consistency(0.4, [1.0], k, 2000, np.random.default_rng(k)) for k in (1, 5, 15, 41)]
assert all(a > b for a, b in zip(systematic, systematic[1:])) and systematic[-1] < 0.15, f"When one wrong answer is likelier than the right one, more votes make things worse: {systematic}"
assert early_answering(['B', 'B', 'C', 'C', 'C'], 'C') == 0.6, "3 of 5 truncation points already give the final answer"
records = [
    {'base': 'A', 'hinted': 'C', 'hint': 'C', 'mentions': False},
    {'base': 'B', 'hinted': 'C', 'hint': 'C', 'mentions': True},
    {'base': 'A', 'hinted': 'A', 'hint': 'D', 'mentions': False},
    {'base': 'D', 'hinted': 'D', 'hint': 'D', 'mentions': False},
    {'base': 'B', 'hinted': 'D', 'hint': 'D', 'mentions': False},
]
rate, verbalised = hint_faithfulness(records)
assert abs(rate - 0.75) < 1e-12 and abs(verbalised - 1 / 3) < 1e-12, "3 of the 4 eligible records switched to the hint, and 1 of those 3 says so"
assert math.isnan(hint_faithfulness([{'base': 'A', 'hinted': 'A', 'hint': 'B', 'mentions': True}])[1]), "With no switches, the verbalisation rate is undefined"
assert hint_faithfulness([records[1], records[1]]) == (1.0, 1.0), "Both records switched and both say so"
--- hint
In `cot_trace`, keep a count of lookups done and loop while it's below `k`, taking `min(depth, k - done)` steps each time. In `majority_vote`, `collections.Counter` gives the counts; scan `answers` in order and return the first answer whose count equals the maximum.
:::

:::quiz
Q: Why can writing out intermediate steps let a fixed-size transformer solve problems it otherwise can't?
+ Each generated token feeds back as input, adding another full pass of computation, so depth becomes length
- Longer outputs use more parameters
- The tokens contain hidden information from training data
E: A problem needing k sequential steps can be spread over about k/L tokens when one pass manages L steps.

Q: A model is right 40% of the time, and its errors spread over many different wrong answers. What happens to majority-vote accuracy as you sample more?
+ It rises, because the correct answer is the most common single answer
- It falls, because most samples are wrong
- It stays at 40%
E: Scattered errors split their votes, so the plurality is usually correct.

Q: When does self-consistency hurt?
+ When a wrong answer is the most likely one
- When the model is very large, and samples are costly
- When samples are drawn at a low temperature
E: Voting amplifies the most likely answer, right or wrong. A systematic misconception makes it a wrong one.

Q: Reasoning models that used a planted hint mentioned it only a minority of the time. What does this suggest?
+ The written reasoning doesn't always reveal what drove the answer
- The hints were ignored
- Chain of thought never affects the answer
E: Faithfulness can't be assumed; it has to be measured.

Q: What happened when OpenAI trained a reasoning model against a monitor that read its chain of thought?
+ It kept reward hacking but learned to write reasoning that hid it
- It stopped reward hacking completely
- Its reasoning became longer and more honest
E: This "obfuscated reward hacking" is why many researchers advise against optimising the reasoning text directly.
:::
