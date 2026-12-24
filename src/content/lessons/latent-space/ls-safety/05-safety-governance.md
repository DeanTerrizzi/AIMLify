---
id: safety-governance
title: Governing Frontier AI
summary: How companies and governments try to manage the risks of the most capable models. If-then commitments and frontier safety frameworks, safety cases and defence in depth, securing model weights, compute governance and its limits, the open-weights debate, safety institutes and international reports, and the laws now in force.
minutes: 28
xp: 130
tags: ai safety, governance, policy, compute, regulation
added: 0.5.0
---

The organisational governance lesson in the Forge track covered how any organisation documents, oversees and answers for its models. This lesson is about the most capable "frontier" models, whose risks are larger, less certain and harder to contain. Laws here change quickly, so treat the details as the picture in 2026, and as orientation rather than legal advice.

## Why frontier AI is hard to govern

Frontier models are dual-use: the knowledge that helps a biology student can help someone planning harm. New capabilities can appear within months and are hard to predict in advance. The evidence also lags behind: the first International AI Safety Report (2025), written by around 100 experts and chaired by Yoshua Bengio, called this the **evidence dilemma**. Acting before the evidence is clear risks acting unnecessarily; waiting for clear evidence risks acting too late.

The main response has been **if-then commitments**. Decide in advance which capabilities would require which protections, test for those capabilities with evaluations like those in lesson 2, and act when a threshold is crossed.

## Frontier safety frameworks

Several developers publish **frontier safety frameworks** that set out their if-then commitments:
- **Anthropic's Responsible Scaling Policy** (2023) defines AI Safety Levels, loosely modelled on the biosafety levels used for dangerous pathogens. In May 2025 Anthropic switched on its ASL-3 protections for Claude Opus 4. These are stronger security for the model's weights and deployment safeguards aimed at chemical and biological misuse.
- **OpenAI's Preparedness Framework** (2023, revised in 2025) tracks biological and chemical capabilities, cybersecurity and AI self-improvement. A model at the "High" level needs safeguards before deployment, and one at "Critical" needs them during development.
- **Google DeepMind's Frontier Safety Framework** (2024, revised in 2025) defines Critical Capability Levels. Its 2025 revisions added harmful manipulation and misalignment risks, such as a model interfering with attempts to modify or shut it down.

At the Seoul summit in 2024, sixteen companies committed to publishing such frameworks, and the 2026 International AI Safety Report counted twelve that published or updated one in 2025. They share common elements: capability thresholds, security for model weights, deployment safeguards, conditions for pausing, and some accountability, such as board oversight. Critics point out that they're voluntary, written and revised by the companies themselves, often vague about thresholds, and only as good as the evaluations behind them. That criticism drove the move to laws requiring developers to publish their frameworks and follow them.

## Safety cases and defence in depth

A **safety case**, borrowed from aviation, nuclear power and railways, is a structured argument, backed by evidence, that a system is safe enough for a particular use. Clymer and others (2024) described four kinds of argument for AI:
- **Inability**: the model can't cause the harm, as shown by evaluations.
- **Control**: it couldn't cause the harm even if it tried, given the safeguards around it.
- **Trustworthiness**: it wouldn't cause the harm even if it could.
- **Deference**: trusted AI advisers vouch for its safety.

Most cases rely on **defence in depth**: several imperfect safeguards, such as refusal training, input and output classifiers, monitoring and account bans. If three layers each fail 10% of the time *independently*, a harmful request gets through all three only 0.1% of the time. But that multiplication assumes independence. One clever jailbreak may beat several layers at once. The exercise shows that with moderate correlation between failures, the three layers let through 1.5% of harmful requests, fifteen times the naive figure. A safety case built on layers has to argue that their failures are not strongly correlated.

## Securing model weights

If a model's weights are stolen, every safeguard on its use goes with them. RAND (Nevo and others, 2024) catalogued dozens of ways weights could be stolen, and defined five **security levels**, from stopping amateur attempts to stopping the most capable state hacking operations. They argued that protecting against the top level would need measures far beyond current industry practice. Frameworks now tie stronger security levels to higher capability thresholds.

## Compute governance

Training a frontier model needs enormous amounts of specialised hardware. Compute is detectable, since large data centres are hard to hide, and excludable, since chips can be controlled. It is also quantifiable in FLOPs, and supplied by very few companies (Sastry and others, 2024). Governments use it in two main ways:
- **Thresholds.** Training compute decides which models face extra obligations: $10^{25}$ FLOPs under the EU AI Act, and $10^{26}$ under California's and New York's frontier AI laws. Llama 3.1 405B used about $3.8 \times 10^{25}$, above the first and below the second.
- **Export controls.** Since 2022 the United States has restricted exports of advanced AI chips and chip-making equipment.

Compute thresholds have weaknesses. Algorithmic progress has been halving the compute needed for a given level of language-model performance roughly every eight months (Ho and others, 2024). At that rate, the capability of a $10^{26}$ FLOP model needs only $10^{25}$ after about 27 months, so a fixed threshold catches less and less. Reasoning models spend much of their compute at inference time, which training thresholds ignore. And capabilities can be distilled into smaller models.

## Open weights

Releasing a model's weights openly has real benefits: research access, transparency, competition and the ability to run models privately. It also has costs. An open model can't be recalled or monitored, and its safety training can be removed cheaply. Qi and others (2023) undid GPT-3.5's safety training through OpenAI's fine-tuning service with 10 harmful examples, for under 20 cents. For a model pretrained on 15 trillion tokens, one pass over a thousand fine-tuning examples of 500 tokens each uses about three hundred-millionths of the pretraining compute.

Kapoor and others (2024) argued for judging open release by its *marginal* risk: how much it adds beyond what's already available, for instance through search engines. Research also aims to make open models harder to misuse. One approach is tamper-resistant training (Tamirisa and others, 2024). Another is filtering dangerous knowledge out of the pretraining data: O'Brien and others (2025) found that models pretrained without biothreat-related material stayed ignorant of it even after extensive adversarial fine-tuning.

## Institutions and international efforts

**AI safety institutes** test models and build the science of evaluation:
- The UK founded the first in 2023, renaming it the AI Security Institute in 2025. Its open-source Inspect framework is widely used for evaluations.
- The US institute at NIST became the Center for AI Standards and Innovation in 2025.
- Others followed in countries including Japan, Singapore and Canada, alongside the EU's AI Office, and an international network of institutes formed in 2024.

Countries have met at a series of summits. The 2023 Bletchley Declaration was signed by 28 countries and the EU. In Seoul in 2024, companies made their framework commitments. The 2025 Paris summit shifted the focus towards opportunity, and the US and UK declined to sign its declaration. The International AI Safety Report, now in its second edition (2026), summarises the evidence for policymakers without making recommendations.

## The law in 2026

- **European Union.** Providers of general-purpose AI models have had obligations under the AI Act since August 2025. Those whose models are presumed to pose systemic risk, at $10^{25}$ FLOPs or more, must assess and reduce those risks, report serious incidents and protect their models' security. A voluntary Code of Practice (2025) describes how to comply, and the AI Office enforces the rules. A 2026 amendment postponed some of the Act's rules for high-risk uses, but left these obligations in place.
- **United States, federal.** A 2023 executive order required developers to report models above $10^{26}$ FLOPs, but it was revoked in January 2025. The 2025 AI Action Plan emphasised innovation and infrastructure, and gave the Center for AI Standards and Innovation the job of evaluating frontier models for national-security risks. A December 2025 executive order set out to challenge state AI laws and called for a national framework that would override them.
- **United States, states.** California's Transparency in Frontier AI Act (SB 53) took effect in January 2026. It covers models trained with more than $10^{26}$ FLOPs, and requires large developers to publish their safety frameworks and transparency reports, report critical safety incidents to the state, and protect whistleblowers. New York's RAISE Act, finalised in 2026, takes effect in January 2027 with similar duties, including reporting serious incidents within 72 hours.
- **China** has regulated generative AI services since 2023, and has required AI-generated content to be labelled since September 2025.

Governance is technical work as much as policy. Evaluations, compute accounting, security, safety cases and incident analysis all need people who understand how models work, which makes it a real career path for readers of this course.

:::exercise
id: governance-numbers
title: Compute thresholds, algorithmic progress and defence in depth
--- prompt
Work through the numbers behind three governance ideas. `math` and `statistics.NormalDist` are available.

**Compute thresholds.**
- `training_flops(params, tokens)` estimates training compute as $6ND$.
- `thresholds_crossed(flops, thresholds)` takes a dict from rule names to FLOP thresholds, and returns a list of the names whose threshold `flops` reaches, in the dict's order.

**Algorithmic progress.** `months_until_below(flops, threshold, halving_months=8.0)` assumes the compute needed for any given capability halves every `halving_months` months. Return how many months until a model as capable as one trained with `flops` today could be trained with no more than `threshold`, or 0 if it already can.

**Defence in depth.** A harmful request succeeds only if every safeguard fails. `p[i]` is the chance that safeguard `i` fails.
- `independent_failure(p)` returns the chance that all of them fail, if they fail independently.
- `correlated_failure(p, rho, trials, rng)` estimates it by simulation when failures are correlated. In each trial, draw one shared standard normal $z_0$ and, for each safeguard, its own standard normal $z_i$, for example with `rng.standard_normal((trials, 1))` and `rng.standard_normal((trials, len(p)))`. Safeguard `i` fails if $\sqrt{\rho}\,z_0 + \sqrt{1-\rho}\,z_i$ is below `NormalDist().inv_cdf(p[i])`. Return the fraction of trials in which every safeguard fails.
--- starter
import math
import numpy as np
from statistics import NormalDist

def training_flops(params, tokens):
    return params * tokens

def thresholds_crossed(flops, thresholds):
    return []

def months_until_below(flops, threshold, halving_months=8.0):
    return 0.0

def independent_failure(p):
    return min(p)

def correlated_failure(p, rho, trials, rng):
    return independent_failure(p)
--- solution
import math
import numpy as np
from statistics import NormalDist

def training_flops(params, tokens):
    return 6 * params * tokens

def thresholds_crossed(flops, thresholds):
    return [name for name, limit in thresholds.items() if flops >= limit]

def months_until_below(flops, threshold, halving_months=8.0):
    if flops <= threshold:
        return 0.0
    return halving_months * math.log2(flops / threshold)

def independent_failure(p):
    return float(np.prod(p))

def correlated_failure(p, rho, trials, rng):
    cut = np.array([NormalDist().inv_cdf(q) for q in p])
    common = rng.standard_normal((trials, 1))
    own = rng.standard_normal((trials, len(p)))
    z = math.sqrt(rho) * common + math.sqrt(1 - rho) * own
    return float((z < cut).all(axis=1).mean())
--- tests
import numpy as np
llama = training_flops(405e9, 15.6e12)
assert abs(llama / 3.79e25 - 1) < 0.01, "6 x 405 billion parameters x 15.6 trillion tokens is about 3.8e25 FLOPs"
rules = {'EU AI Act': 1e25, 'California SB 53': 1e26}
assert thresholds_crossed(llama, rules) == ['EU AI Act'], "Llama 3.1 405B is above the EU threshold but below California's"
assert thresholds_crossed(1e24, rules) == [] and thresholds_crossed(1e26, rules) == ['EU AI Act', 'California SB 53'], "Reaching a threshold exactly counts as crossing it"
assert abs(months_until_below(1e26, 1e25) - 8 * np.log2(10)) < 1e-9, "A tenfold reduction takes log2(10) halvings: about 27 months"
assert months_until_below(1e24, 1e25) == 0, "Already below the threshold"
assert abs(months_until_below(1e26, 1e25, halving_months=14) - 14 * np.log2(10)) < 1e-9, "Slower algorithmic progress stretches the time"
assert abs(independent_failure([0.1, 0.1, 0.1]) - 0.001) < 1e-15, "Three independent layers that each fail 10% of the time all fail 0.1% of the time"
rng = np.random.default_rng(0)
none = correlated_failure([0.1, 0.1, 0.1], 0.0, 400000, rng)
assert abs(none - 0.001) < 0.0003, f"With no correlation, the simulation should match the product: {none:.4f}"
single = correlated_failure([0.1], 0.5, 400000, rng)
assert abs(single - 0.1) < 0.003, f"Each safeguard on its own still fails 10% of the time: {single:.4f}"
some = correlated_failure([0.1, 0.1, 0.1], 0.5, 400000, rng)
strong = correlated_failure([0.1, 0.1, 0.1], 0.9, 400000, rng)
assert some > 10 * none and strong > 2 * some, f"Correlated failures undermine the layers: {none:.4f} independent, {some:.4f} at 0.5, {strong:.4f} at 0.9"
--- hint
The number of halvings needed is `log2(flops / threshold)`. For the simulation, comparing the `(trials, len(p))` array of combined normals with the array of cut-offs broadcasts across the columns, and `.all(axis=1)` asks whether every safeguard failed in each trial.
:::

:::quiz
Q: What is an if-then commitment in a frontier safety framework?
+ A promise to add protections if a capability is reached
- A contract between a developer and its customers, which says what the model may be used for
- A rule that models must refuse dangerous requests
E: Evaluations decide when the "if" is met.

Q: Three safeguards each fail on 10% of harmful requests. Why might the combined failure rate be much higher than 0.1%?
+ One jailbreak may defeat several at once
- Safeguards interfere with each other's decisions
- The 10% figures are always underestimates
E: Multiplying failure rates assumes the layers fail independently.

Q: The compute needed for a given capability halves every 8 months. Roughly how many months until a 10²⁶ FLOP model's capability needs only 10²⁵ FLOPs?
= 26.6 ~ 1
E: 8 × log₂(10) ≈ 26.6 months, which is why fixed compute thresholds erode.

Q: What is a main argument against releasing a highly capable model's weights openly?
+ Safety training can be removed, and the release can't be undone
- Open models are always less capable, so that people would end up relying on worse answers
- Open weights can't be fine-tuned
E: Fine-tuning does it cheaply, and nobody can monitor the copies. The marginal-risk framing asks how much a release adds beyond what's already available.

Q: Which kind of safety-case argument says a model couldn't cause harm even if it tried, because of the safeguards around it?
+ Control
- Inability
- Trustworthiness
E: Inability says it lacks the capability; trustworthiness says it wouldn't try.
:::
