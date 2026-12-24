---
id: ml-security
title: Security of ML Systems
summary: Attacks on models and the systems around them. Threat modelling, evasion, poisoning and backdoors, model extraction, membership inference, the model supply chain, and defence in depth.
minutes: 24
xp: 90
tags: responsible ai, security, poisoning, model extraction, membership inference
added: 0.5.0
---

An ML system has every attack surface ordinary software has, plus new ones: its training data, its weights and its predictions. Security starts with a **threat model**: what you're protecting, from whom, and what they can reach.

## A threat model for ML

- **Assets**: the training data (private, or valuable), the model weights (expensive to make), the decisions the model drives (fraud checks, moderation, ranking), and anything the model can act on, such as an agent's tools.
- **Attackers**: users of the product, fraudsters, competitors, insiders, and anyone who can put content where your training data is collected.
- **Access**: queries to a black-box API; the weights themselves (white-box); the training pipeline; or the libraries, models and datasets you download.

## The main attacks

| Attack | The attacker wants | Example |
|---|---|---|
| **Evasion** (at inference) | A wrong prediction | Rewording spam to slip past a filter |
| **Poisoning** (in training) | To degrade or steer the model | Fake reviews planted in training data |
| **Backdoor** (in training) | Hidden behaviour on a trigger | A small sticker makes a sign classifier say "speed limit" |
| **Model extraction** | A copy of the model | Querying an API and fitting a copy to the answers |
| **Membership inference** | To know who was in the training data | Unusually low loss on a record suggests it was trained on |
| **Data extraction** | The training data itself | Prompting a language model to reveal memorised text |
| **Supply chain** (at build time) | To run their own code | A model file that executes code when loaded |
| **Prompt injection** | To hijack an LLM application | Instructions hidden in a web page an assistant reads |

Evasion and adversarial examples are covered in depth in the Adversarial Robustness lesson, and prompt injection in the Prompt Security lesson. This lesson covers the rest.

## Poisoning is cheaper than it sounds

Large datasets are collected from the web, often as lists of URLs downloaded later. Researchers showed that an attacker can buy expired domains that appear in such lists and control what those URLs serve, poisoning a small fraction of a widely used dataset for little money. Feedback loops are also targets: coordinated users can teach a model through clicks, reports or ratings.

Defences: record the provenance of what you train on, with hashes of the exact content; filter and deduplicate; look for outliers and sudden shifts; and limit how much any one source or user can influence training.

## Model extraction

Every answer from an API leaks a little about the model. For a linear model with probability outputs, $d + 1$ well-chosen queries recover it exactly (you'll do this in the exercise). For complex models, attackers collect many query–answer pairs and train their own copy on them, which is distillation without permission.

Defences: return labels or rounded scores instead of full probabilities, where the product allows; rate-limit and monitor query patterns per account; and enforce terms of service. Each makes extraction more expensive rather than impossible.

## Membership inference

Models are usually more confident, with lower loss, on their training examples, and more so when they overfit. An attacker who holds someone's record can check whether the model treats it like a training example. That matters when being in a dataset is itself sensitive, such as a clinic's patient records.

The attacker's success is measured by their **advantage**: the true positive rate minus the false positive rate of their guesses. Regularisation and early stopping shrink the loss gap. Differential privacy bounds the advantage by design.

## The supply chain

Python's pickle format, still used by many model checkpoints, can run arbitrary code when a file is loaded. Loading a model downloaded from the internet can therefore mean running a stranger's program.

- Prefer formats that store only tensors, such as safetensors.
- Load untrusted pickle files only inside a sandbox.
- Verify hashes or signatures of downloaded models and datasets, and pin library versions.
- Remember that a pretrained model can carry a backdoor: evaluate it on your own tests before you rely on it.

## Defence in depth

No single defence is enough, so layer them:

- **Least privilege**: limit what a model's outputs can trigger, especially for agents with tools.
- **Validation and limits**: check inputs, cap rates and sizes.
- **Monitoring**: watch for unusual query patterns, shifts in inputs and outputs, and spikes in errors.
- **Human review** for high-stakes decisions.
- **Red-teaming** before launch: people paid to break the system.
- **Incident response**: who's called, how to roll back a model, and how to revoke keys.

:::exercise
id: rai-extract-membership
title: Stealing a model, and spotting its training data
--- prompt
Two attacks on a model behind an API:

- `extract_linear(query, d)`: `query(x)` returns the probability that a logistic-regression model with d inputs assigns to class 1, for a list `x` of d numbers. Recover its weights and bias with d + 1 queries: the logit ln(p / (1 − p)) of the answer at the origin is the bias b, and the logit at the i-th unit vector minus b is the weight wᵢ. Return `(w, b)` with `w` a list.
- `membership_advantage(member_losses, nonmember_losses)`: the attacker guesses "in the training data" when an example's loss is at most a threshold τ. Return the best advantage, TPR − FPR, over all thresholds, where TPR is the share of members guessed as members and FPR the share of non-members guessed as members. Trying τ at every observed loss is enough, and a threshold below every loss gives 0.
--- starter
import math

def extract_linear(query, d):
    return [0.0] * d, 0.0


def membership_advantage(member_losses, nonmember_losses):
    return 0.0
--- solution
import math

def _logit(p):
    return math.log(p / (1 - p))


def extract_linear(query, d):
    b = _logit(query([0.0] * d))
    w = []
    for i in range(d):
        x = [0.0] * d
        x[i] = 1.0
        w.append(_logit(query(x)) - b)
    return w, b


def membership_advantage(member_losses, nonmember_losses):
    best = 0.0
    for tau in sorted(set(member_losses) | set(nonmember_losses)):
        tpr = sum(loss <= tau for loss in member_losses) / len(member_losses)
        fpr = sum(loss <= tau for loss in nonmember_losses) / len(nonmember_losses)
        best = max(best, tpr - fpr)
    return best
--- tests
import math
import random
W = [0.5, -1.25, 2.0, 0.0]
B = -0.3
calls = []

def api(x):
    calls.append(list(x))
    z = sum(w * xi for w, xi in zip(W, x)) + B
    return 1 / (1 + math.exp(-z))

w, b = extract_linear(api, 4)
assert len(calls) <= 5, f"Used {len(calls)} queries; d + 1 = 5 is enough"
assert abs(b - B) < 1e-9, f"Bias: got {b}, expected {B}"
assert len(w) == 4 and all(abs(a - c) < 1e-9 for a, c in zip(w, W)), f"Weights: got {w}"
members = [0.05, 0.1, 0.2, 0.3]
nonmembers = [0.25, 0.6, 0.9, 1.2]
assert abs(membership_advantage(members, nonmembers) - 0.75) < 1e-12, "The best threshold catches 3 of 4 members and no non-members"
assert membership_advantage([1.0, 2.0], [1.0, 2.0]) == 0, "With matching loss distributions the attacker has no advantage"
rng = random.Random(0)
overfit = membership_advantage([rng.expovariate(20) for _ in range(500)], [rng.expovariate(2) for _ in range(500)])
assert overfit > 0.5, f"An overfitted model, with tiny training losses, should leak membership; got {overfit:.2f}"
--- hint
`math.log(p / (1 - p))` turns a probability back into the linear score. For the attack, loop over the sorted distinct losses as thresholds and keep the largest TPR − FPR.
:::

:::quiz
Q: An attacker adds a small sticker to stop signs in the training images and labels them "speed limit". Afterwards the model misreads any stop sign with that sticker. What kind of attack is this?
+ A backdoor, planted by poisoning the training data
- An evasion attack, made by changing an input at the moment when it's classified
- Model extraction
- Membership inference
E: The trigger was planted during training; the model behaves normally otherwise.

Q: Why does returning only the predicted label, rather than full probabilities, make model extraction harder?
+ A label carries far less information per query, so many more queries are needed
- Labels are encrypted
- It makes the model more accurate
- Probabilities can't be computed for complex models
E: It raises the cost of extraction; it doesn't make it impossible.

Q: Why is loading a downloaded pickle-based model file risky?
+ It can run code hidden in the file
- Pickles are always corrupted when they're downloaded
- Pickle files are too large to scan for viruses
- Pickles leak the training data
E: Prefer tensor-only formats, verify sources, and sandbox untrusted files.

Q: A logistic regression has 30 input features and its API returns exact probabilities. How many queries are enough to recover its weights and bias exactly?
= 31
E: One query at the origin gives the bias, and one per unit vector gives each weight: d + 1 = 31.

Q: Which change most directly reduces the risk of membership inference?
+ Training with differential privacy
- Adding more GPUs, to finish the training sooner
- Serving the model in a container of its own
- Increasing the learning rate in later epochs
E: The attack exploits the gap between training and unseen examples. Differential privacy bounds it by design, and reducing overfitting narrows it.
:::
