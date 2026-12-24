---
id: research-questions
title: Choosing Research Questions
summary: How researchers decide what to work on. What makes a question important, tractable and yours to answer, the Heilmeier questions, kinds of contribution, building research taste, treating projects as a portfolio of bets, pilots and kill criteria, being scooped, and what automated "AI scientists" can and can't do yet.
minutes: 28
xp: 130
tags: research, research questions, research taste, decision making, ai scientist
added: 0.5.0
---

The most important decision in research is what to work on. A brilliant answer to an unimportant question changes nothing, while a rough first answer to the right question can redirect a field. Yet most researchers spend far more time on execution than on choosing. This lesson is about choosing deliberately, and about treating research as what it is: a series of bets made under uncertainty.

## What makes a good question

Three tests help:

- **Important**: if it works, who cares and what changes? A good answer names people who would act differently: practitioners who would switch methods, theorists whose open problem closes, a field that gains a new capability.
- **Tractable**: can you get a first, informative result within weeks? A question whose first experiment needs a year of infrastructure is a programme, not a project. Break it down until the first step is small.
- **Yours**: why you, and why now? Good reasons include unusual data, a skill most people in the area lack (theory in an empirical area, engineering in a theoretical one), access to compute, or a recent development others haven't absorbed yet. "Nobody has tried it" is a weak reason unless you know why nobody has.

Richard Hamming put the first test bluntly in his 1986 talk "You and Your Research": what are the important problems in your field, and why aren't you working on them? He added a crucial qualification. A problem is only important in his sense if you have an **attack**, a plausible way in. Time travel matters enormously, but without an attack it isn't a research problem yet.

## The Heilmeier questions

George Heilmeier, who directed DARPA in the 1970s, asked every proposal a short list of questions. In paraphrase:

1. What are you trying to do? Say it with no jargon.
2. How is it done today, and what are the limits of current practice?
3. What's new in your approach, and why do you think it will succeed?
4. Who cares? If you succeed, what difference will it make?
5. What are the risks?
6. How much will it cost, and how long will it take?
7. What are the midterm and final "exams" that will show whether you've succeeded?

Writing a paragraph for each before you start is one of the cheapest, most valuable habits in research. The last question is the one most often skipped and the one that most often saves a project, because it forces you to define in advance what result would count as success or failure.

## Kinds of contribution

Machine learning rewards several kinds of contribution, each with its own standard of evidence:

- **A new method** must beat strong, fairly tuned baselines, with ablations showing which parts matter.
- **Understanding** explains why something works or when it fails, with carefully controlled experiments or theory that predicts something checkable. Many of the most cited papers explain rather than invent.
- **Theory** proves results whose assumptions are reasonable and whose conclusions say something about practice, or that rule things out.
- **A dataset, benchmark or tool** must measure what matters, resist shortcuts and contamination, and be adopted. Its value shows over years.
- **Scaling and systems** work makes something feasible that wasn't: a method ten times cheaper, or a training run at a scale nobody has managed.
- **Replications and negative results** check whether claimed results hold. They're undervalued and important, and venues such as TMLR and dedicated workshops welcome them.

Knowing which kind you're making tells you what reviewers will expect and where to spend your effort.

## Research taste

**Taste** is the ability to predict which questions will lead somewhere interesting. It looks like intuition, but it's built from feedback:

- **Predict before you read.** Before reading a paper's results, write down what you expect. Over months, your hit rate shows where your intuitions are good.
- **Reproduce papers.** You learn what's fragile, what really matters and where the claims outrun the evidence.
- **Read old papers, not just new ones.** Many "new" ideas are rediscoveries, and the history tells you which directions have already been explored.
- **Talk to people in neighbouring areas.** The edges between fields are where many good questions live.
- **Notice surprises.** A result that contradicts your expectations is the most valuable thing an experiment can give you. Chase it before you explain it away.

Taste also includes priors about what tends to win. Rich Sutton's essay "The Bitter Lesson" (2019) argued that, over the history of AI, general methods that make better use of growing computation have repeatedly beaten approaches built on human knowledge of the domain. It's a useful prior, not a law: plenty of progress also comes from inductive biases, better data and clever objectives.

## A portfolio of bets

A research project is a bet. It succeeds with some probability $p$, pays some value $V$ if it does, and costs time and compute $C$ either way. A PhD, or a lab's agenda, is a **portfolio** of such bets, and thinking of it that way changes decisions.

If you run several independent projects with success probabilities $p_1, \dots, p_k$, the chance that at least one succeeds is

$$P(\text{at least one}) = 1 - \prod_{i=1}^{k}(1 - p_i)$$

Ten long shots at 10% each give a 65% chance of at least one success. That's why experienced researchers keep a mix: a **safe** project likely to produce a solid paper, a **medium** bet, and a **long shot** that could matter a lot. A portfolio of only long shots risks years with nothing to show; one of only safe bets rarely produces anything important.

Question the independence assumption. Three projects that all rely on the same unproven idea aren't three bets; they're one.

## Pilots and kill criteria

The cheapest way to reduce risk is to **buy information before committing**. A pilot, such as a small experiment, a quick theoretical check or a conversation with an expert, gives a signal about whether the full project will work. Suppose your prior belief that the idea works is $p$, and the pilot comes out positive with probability $s$ if the idea works and $f$ if it doesn't. After a positive pilot, Bayes' rule gives

$$P(\text{works} \mid \text{positive}) = \frac{p\,s}{p\,s + (1-p)\,f}$$

A pilot is worth running only if its result could **change your decision**. If you'd start the full project whatever the pilot said, the pilot is wasted effort; if a negative result would stop you, it can save months. This is the **value of information**, and you'll compute it in the exercise.

Set **kill criteria** in advance, such as "if the method doesn't beat the tuned baseline on the small benchmark by the end of the month, we stop or change direction". Written down beforehand, they protect you from the **sunk cost fallacy**, the urge to continue because you've already invested so much. Signs that it's time to pivot include an effect that vanishes against a stronger baseline, a core assumption that turns out false, and a result that's real but too small to matter.

## Being scooped

In a fast field, someone will sometimes publish your idea first. It happens to everyone and is rarely fatal. Reviewers generally accept **concurrent work** when the timing is clear, and you can differentiate: different evidence, a different angle, a deeper analysis or a better method. Posting preprints early and keeping a dated lab notebook both help. Talking openly about your work helps more than it hurts; ideas are rarely taken from talks, and feedback improves them. If an idea is so obvious that many groups will try it at once, your advantage has to be speed or depth.

## Automated research

Can machines choose and answer research questions? Systems that chain language models into a research pipeline, generating an idea, writing code, running experiments and writing the paper, now exist. The AI Scientist (Lu and others, 2024) produced complete short papers, and its successor (Yamada and others, 2025) submitted three fully generated papers to a workshop at ICLR 2025, with the organisers' agreement. One received an average reviewer score of 6.33, high enough that it would probably have been accepted. As agreed in advance, it was withdrawn before the final decision.

The caveats matter as much as the headline. Workshops accept a much larger share of papers than main conferences, the developers' own check found errors including a wrongly attributed citation, and only one of the three papers got through. What these systems show is that carrying out a narrow, cheap-to-test idea is becoming automatable. Choosing which questions matter, judging whether evidence is convincing and noticing which surprises are real remain the hard parts, and they're what this lesson is about.

AI tools are also now routine in human research: for literature search, coding and writing. Most venues require you to disclose substantial use, and they hold you responsible for every claim and citation.

:::exercise
id: research-portfolio
title: Research as a portfolio of bets
--- prompt
A project is a tuple `(p, value, cost)`: its probability of success, its payoff if it succeeds, and the cost you pay either way. Projects are independent. Implement:

- `p_any_success(ps)`: the probability that at least one of the projects with success probabilities `ps` succeeds.
- `expected_value(projects)`: the total expected payoff minus the total cost.
- `best_portfolio(projects, budget, min_any=0.0)`: consider every subset of the projects, including the empty one. Among those whose total cost is at most `budget` and whose chance of at least one success is at least `min_any`, return the indices of the subset with the highest expected value as a sorted tuple. Break ties in favour of fewer projects. Return `None` if no subset qualifies.
- `pilot_posterior(prior, sensitivity, false_positive, positive=True)`: the probability that the idea works after a pilot that comes out positive with probability `sensitivity` if it works and `false_positive` if it doesn't. `positive` says whether the pilot came out positive.
- `value_of_pilot(prior, sensitivity, false_positive, value, cost, pilot_cost)`: the expected value of deciding after a pilot minus the expected value of deciding without one. Without a pilot, you start the project only if `prior * value - cost` is positive. With a pilot, you pay `pilot_cost`, see the result, and then start the project only if its expected value given that result is positive.
--- starter
import itertools
import math

def p_any_success(ps):
    return max(ps, default=0.0)

def expected_value(projects):
    return sum(p * value for p, value, cost in projects)

def best_portfolio(projects, budget, min_any=0.0):
    return tuple(range(len(projects)))

def pilot_posterior(prior, sensitivity, false_positive, positive=True):
    return prior

def value_of_pilot(prior, sensitivity, false_positive, value, cost, pilot_cost):
    return 0.0
--- solution
import itertools
import math

def p_any_success(ps):
    none = 1.0
    for p in ps:
        none *= 1 - p
    return 1 - none

def expected_value(projects):
    return sum(p * value - cost for p, value, cost in projects)

def best_portfolio(projects, budget, min_any=0.0):
    best, best_ev = None, -math.inf
    for k in range(len(projects) + 1):
        for subset in itertools.combinations(range(len(projects)), k):
            chosen = [projects[i] for i in subset]
            if sum(cost for _, _, cost in chosen) > budget:
                continue
            if p_any_success([p for p, _, _ in chosen]) < min_any:
                continue
            ev = expected_value(chosen)
            if ev > best_ev + 1e-12:
                best, best_ev = subset, ev
    return best

def _outcome_prob(prior, sensitivity, false_positive, positive):
    if positive:
        return prior * sensitivity + (1 - prior) * false_positive
    return prior * (1 - sensitivity) + (1 - prior) * (1 - false_positive)

def pilot_posterior(prior, sensitivity, false_positive, positive=True):
    works = prior * (sensitivity if positive else 1 - sensitivity)
    return works / _outcome_prob(prior, sensitivity, false_positive, positive)

def value_of_pilot(prior, sensitivity, false_positive, value, cost, pilot_cost):
    without = max(0.0, prior * value - cost)
    with_pilot = -pilot_cost
    for positive in (True, False):
        prob = _outcome_prob(prior, sensitivity, false_positive, positive)
        if prob > 0:
            post = pilot_posterior(prior, sensitivity, false_positive, positive)
            with_pilot += prob * max(0.0, post * value - cost)
    return with_pilot - without
--- tests
assert abs(p_any_success([0.1] * 10) - 0.6513) < 1e-4, "Ten 10% long shots give a 65% chance of at least one success"
assert abs(p_any_success([0.5, 0.5]) - 0.75) < 1e-12 and p_any_success([]) == 0, "Two coin flips: 75%; no projects: 0"
assert abs(expected_value([(0.5, 10, 2), (0.1, 50, 3)]) - 5) < 1e-12, "(5 − 2) + (5 − 3) = 5"
projects = [(0.8, 4, 1), (0.3, 12, 2), (0.05, 100, 3), (0.5, 3, 2)]
assert best_portfolio(projects, 4) == (0, 2), "With a budget of 4, the safe project plus the long shot has the highest expected value"
assert best_portfolio(projects, 4, min_any=0.85) == (0, 1), "Requiring an 85% chance of some success swaps the long shot for the medium bet"
assert best_portfolio(projects, 10) == (0, 1, 2), "With money to spare, still drop the project with negative expected value"
assert best_portfolio(projects, 1) == (0,), "A budget of 1 only affords the safe project"
assert best_portfolio(projects, 0.5) == () and best_portfolio(projects, 0.5, min_any=0.5) is None, "Nothing affordable: the empty portfolio, or None if it can't meet the target"
assert abs(pilot_posterior(0.2, 0.9, 0.2) - 0.5294) < 1e-4, "A positive pilot lifts 20% to 53%"
assert abs(pilot_posterior(0.2, 0.9, 0.2, positive=False) - 0.0303) < 1e-4, "A negative pilot drops it to 3%"
assert abs(pilot_posterior(0.5, 0.8, 0.2) - 0.8) < 1e-12, "Even odds and an 80/20 pilot: 80% after a positive result"
assert abs(value_of_pilot(0.2, 0.9, 0.2, 10, 3, 0.2) - 0.58) < 1e-9, "The pilot turns a project you'd skip into a bet worth 0.58"
assert abs(value_of_pilot(0.9, 0.9, 0.2, 10, 3, 0.2) + 0.2) < 1e-9, "If you'd go ahead whatever the pilot says, it's worth minus its cost"
assert abs(value_of_pilot(0.4, 0.5, 0.5, 10, 3, 0.1) + 0.1) < 1e-9, "An uninformative pilot is pure cost"
assert abs(value_of_pilot(0.2, 1.0, 0.0, 10, 3, 0.0) - 1.4) < 1e-9, "A perfect free pilot is worth 0.2 × (10 − 3) = 1.4 here"
--- hint
The chance that nothing succeeds is the product of (1 − p). For the pilot, each outcome has probability prior × P(outcome | works) + (1 − prior) × P(outcome | doesn't work); weight max(0, posterior × value − cost) by it, sum over both outcomes, then subtract the pilot cost and the no-pilot value.
:::

:::quiz
Q: Three independent projects each have a 20% chance of success. What is the probability that at least one succeeds?
= 0.488 ~ 0.001
E: 1 − 0.8³ = 1 − 0.512 = 0.488.

Q: What does Heilmeier's question about "midterm and final exams" force you to do?
+ Define in advance what result would count as success or failure
- Plan your coursework alongside the project
- Estimate the project's cost
E: Success criteria fixed before the results arrive protect you from moving the goalposts.

Q: When is a pilot experiment worth running?
+ When its result could change what you do next
- Always, because more information is free
- Only when the prior probability of success is very high
E: If every possible result leads to the same decision, the pilot only costs time.

Q: Your prior that an idea works is 50%. A pilot is positive 80% of the time if the idea works and 20% of the time if it doesn't. It comes out positive. What's your updated probability?
= 0.8 ~ 0.01
E: 0.5 × 0.8 / (0.5 × 0.8 + 0.5 × 0.2) = 0.4 / 0.5 = 0.8.

Q: What's the fairest reading of an AI-generated paper scoring well at a workshop?
+ It's real progress on narrow ideas, and no more than that
- AI systems can now replace human researchers at every stage of the work
- The review process failed, so the result and the paper should be ignored
E: Carrying out narrow, cheap-to-test ideas is becoming automatable. But one accepted workshop paper out of three isn't evidence of main-conference research ability: workshops accept far more papers than main conferences, and choosing important questions remains the hard part.
:::
