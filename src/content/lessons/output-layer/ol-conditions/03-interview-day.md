---
id: interview-day
title: The Interview Day
summary: Getting through a full interview loop in good shape. How loops are structured and decided, preparing your setup and yourself, handling each round and being stuck, recovering from a bad round, AI interviewers, questions to ask, adjustments, what to do afterwards, and the arithmetic of loops.
minutes: 22
xp: 85
tags: interviews, onsite, careers, probability
added: 0.5.0
---

Most interview preparation goes into content: algorithms, machine learning, system design and stories about your work. The day itself takes skills of its own. Four to six interviews back to back are tiring, the setting is unfamiliar, and how you handle being stuck, a bad round or a dropped connection affects the result more than most people expect.

## How a loop is structured

A typical process has five stages:

1. **A recruiter call** about the role, your background, logistics and pay expectations.
2. **One or two screens**: a coding or ML interview, sometimes a take-home. At some companies the first screen is now run by an **AI interviewer**, software that asks set questions and follow-ups, then gives recruiters a transcript and scores.
3. **The onsite**, often on video, though some companies have brought in-person rounds back: four to six interviews of 45 to 60 minutes covering coding, ML depth, system design and behavioural questions, and for research roles a talk.
4. **A decision**: each interviewer writes feedback on their own, then a debrief or hiring committee reads the whole packet.
5. **Team matching and the offer.**

## How the decision is made

Each interviewer scores specific signals against a rubric and gives a recommendation, from "strong no hire" to "strong hire". The committee then reads the packet as a whole. One mixed round can usually be outweighed, but a strong "no" usually can't, and a set of consistently solid rounds often beats one brilliant round next to two weak ones.

Companies standardise interviews for a reason. A large re-analysis of decades of hiring research (Sackett and others 2022) found that **structured interviews**, which ask every candidate the same questions and score the answers against a guide, had the highest average validity of the common selection methods, a correlation of about 0.42 with later job performance. That's useful but far from perfect: even good interviews are noisy, so strong candidates fail loops, and one result says little about you.

For you, structure means the rubric can be anticipated. Answer the question you were asked, show your reasoning, and make your strengths easy to write down.

## The day before

For a video loop:

- **Test the exact tools**: the video link, the shared editor or whiteboard, screen sharing, your microphone and camera. Close anything that might pop up or make noise.
- **Have a backup**: a phone hotspot in case your connection drops, a charger, and the recruiter's number to call if a link fails.
- **Check the time zone** on every invitation.
- **Prepare your desk**: water, paper and a pen, and any notes you're allowed.

For an in-person loop, plan the route and arrival time, bring ID, and pack something to eat between rounds. And sleep: late-night cramming costs more than it gains.

## In each round

- **The first minutes**: listen to the whole question, restate it, ask about constraints and write a small example.
- **Think aloud.** The interviewer can only score what they can see or hear.
- **Watch the clock.** At about the halfway point, ask whether to go deeper or move on, and leave time to test and to ask your own questions.
- **When you're stuck**, say what you know, try a smaller case or a brute-force approach, and if you're still not moving, ask for a hint. Taking a hint costs far less than ten minutes of silence.
- **When you make a mistake**, say so and fix it. Catching your own bug is a good signal, not a bad one.

## Between rounds

Don't replay the last round in your head. You can't tell how it went: candidates judge their own rounds poorly, and one that felt rough may have been scored well. Drink some water, reset, and treat the next interviewer as a fresh start. They usually haven't seen any earlier feedback.

## AI interviewers

If a screen is run by software, treat it like a structured interview. Answer the exact question, be concise, use concrete examples with numbers, and assume the transcript will be scored against a rubric. It's fine to ask the recruiter how the screen is assessed and whether a person reviews it.

## Questions to ask them

Ask what you need to know to make your own decision, for example:

- What would success look like in the first six months?
- How does a model get from a notebook to production here, and who is on call?
- How do you evaluate models before launch, and after?
- What's the hardest problem the team is working on now?
- How are priorities set, and how much say do engineers and scientists have?

## Adjustments

If you need adjustments, such as extra time, captions, breaks or a different format, ask the recruiter early. In many countries employers must make reasonable adjustments for disabled candidates, for example under the Americans with Disabilities Act in the US and the Equality Act 2010 in the UK.

## Afterwards

- **Write down every question** you were asked while it's fresh. It's your best practice material.
- A short thank-you note is optional. It won't change a decision, but it doesn't hurt.
- If the answer is no, ask for feedback (companies often can't say much) and note when you can apply again, which is often after six months to a year.
- One rejection is a noisy measurement, not a verdict. Keep several processes going at once.

## The arithmetic of loops

A loop is a series of noisy rounds. Suppose round $i$ goes well with probability $p_i$, independently of the others. If an offer needs every round to go well, the chance is the product of the $p_i$. With five rounds at 0.8 each that's $0.8^5 \approx 0.33$. If the committee forgives one weak round, you need at least four successes, which happens with probability about 0.74.

The number of rounds that go well follows a **Poisson binomial** distribution: like a binomial, but with a different probability for each trial. A short dynamic programme computes it. Start with probability 1 of zero successes; then, for each round, every count $k$ either stays at $k$ with probability $1 - p_i$ or moves up to $k + 1$ with probability $p_i$.

Two lessons follow. First, **consistency matters**. If every round must go well, practise your weakest round, because its probability multiplies everything else. If one weak round is forgiven, the weakest is often the one you can afford to miss, and lifting a middling round can help more, since a second weak round is what sinks you.

Second, **apply to several places**. If each loop gives an offer with probability $p$, then the chance of at least one offer from $n$ independent loops is

$$
P(\text{at least one offer}) = 1 - (1 - p)^n.
$$

With $p = 0.33$, six loops give about a 90% chance. Rejections along the way are expected, not a sign that something is wrong.

Real loops aren't independent (a bad night's sleep affects every round) and committees aren't mechanical, so treat these numbers as intuition rather than prediction. AIMLify's **Interview Loop** runs four timed rounds back to back for the role you choose, so you can practise the stamina part too.

:::exercise
id: loop-odds
title: The arithmetic of a loop
--- prompt
Model a loop as independent rounds, where round `i` goes well with probability `ps[i]`. Write:

1. `pass_count_dist(ps)`: a list of length `len(ps) + 1` whose entry `k` is the probability that exactly `k` rounds go well. Use the dynamic programme from the lesson; don't enumerate every outcome.
2. `p_offer(ps, max_weak=1)`: the probability that at most `max_weak` rounds go badly.
3. `best_round_to_practise(ps, max_weak=1, delta=0.1)`: the index of the round whose probability, raised by `delta` (but never above 1), increases `p_offer` the most.
4. `loops_needed(p, target=0.9)`: the smallest number of independent loops `n` for which the chance of at least one offer, $1 - (1 - p)^n$, reaches `target`. If `p` is 1, one loop is enough; if `p` is 0 or less, return `None`.
--- starter
def pass_count_dist(ps):
    # Placeholder: assumes every round goes well
    dist = [0.0] * (len(ps) + 1)
    dist[-1] = 1.0
    return dist

def p_offer(ps, max_weak=1):
    return 0.0

def best_round_to_practise(ps, max_weak=1, delta=0.1):
    # Placeholder: picks the weakest round, which isn't always best
    return min(range(len(ps)), key=lambda i: ps[i])

def loops_needed(p, target=0.9):
    return 1
--- solution
def pass_count_dist(ps):
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for k, q in enumerate(dist):
            new[k] += q * (1 - p)
            new[k + 1] += q * p
        dist = new
    return dist

def p_offer(ps, max_weak=1):
    dist = pass_count_dist(ps)
    need = max(0, len(ps) - max_weak)
    return sum(dist[need:])

def best_round_to_practise(ps, max_weak=1, delta=0.1):
    base = p_offer(ps, max_weak)
    best, best_gain = 0, -1.0
    for i in range(len(ps)):
        raised = list(ps)
        raised[i] = min(1.0, raised[i] + delta)
        gain = p_offer(raised, max_weak) - base
        if gain > best_gain:
            best, best_gain = i, gain
    return best

def loops_needed(p, target=0.9):
    if p <= 0:
        return None
    n = 1
    while 1 - (1 - p) ** n < target:
        n += 1
    return n
--- tests
from itertools import product
from math import comb, prod
d = pass_count_dist([0.8] * 5)
assert len(d) == 6 and abs(sum(d) - 1) < 1e-12, "Return one probability for each count from 0 to n, summing to 1"
assert all(abs(d[k] - comb(5, k) * 0.8 ** k * 0.2 ** (5 - k)) < 1e-12 for k in range(6)), "With equal probabilities the counts follow a binomial distribution"
ps = [0.9, 0.6, 0.75, 0.95, 0.5, 0.8]
brute = [0.0] * 7
for outcome in product([0, 1], repeat=6):
    brute[sum(outcome)] += prod(p if o else 1 - p for p, o in zip(ps, outcome))
assert all(abs(a - b) < 1e-12 for a, b in zip(pass_count_dist(ps), brute)), "Must match a brute-force sum over all 64 outcomes"
assert abs(p_offer([0.8] * 5, 0) - 0.32768) < 1e-12, "With no weak rounds allowed, five rounds at 0.8 give 0.8^5"
assert abs(p_offer([0.8] * 5, 1) - 0.73728) < 1e-12, "Allowing one weak round raises it to about 0.74"
assert abs(p_offer([0.8] * 5, 2) - 0.94208) < 1e-12, "Allowing two weak rounds gives about 0.94"
assert abs(p_offer([0.3, 0.4], 5) - 1.0) < 1e-12, "If more weak rounds are allowed than there are rounds, an offer is certain"
assert best_round_to_practise([0.95, 0.9, 0.4, 0.85], max_weak=0) == 2, "When every round must go well, the weakest round is the one to practise"
assert best_round_to_practise([0.95, 0.9, 0.4, 0.85], max_weak=1) == 3, "When one weak round is forgiven, lifting the 0.85 round helps more than lifting the 0.4 round"
assert loops_needed(0.32768) == 6 and loops_needed(0.73728) == 2, "About six loops at a 33% chance per loop, two at 74%"
assert loops_needed(0.2) == 11 and loops_needed(0.1) == 22, "Low chances per loop need many loops"
assert loops_needed(1.0) == 1 and loops_needed(0.0) is None, "A certain offer needs one loop; an impossible one, no number of loops"
assert best_round_to_practise([0.4, 0.5, 0.6, 0.95], max_weak=2, delta=0.3) == 2, "The 0.95 round can't rise above 1, so it has only 0.05 to gain; without the cap it would look best"
assert loops_needed(0.5, 0.75) == 2, "Two loops at 50% reach exactly 75%, and reaching the target is enough"
--- hint
In `pass_count_dist`, start from `[1.0]` (certainly zero successes before any round), and for each round build a list one longer: entry `k` receives `dist[k] × (1 - p)` and entry `k + 1` receives `dist[k] × p`. Then `p_offer` sums the entries from `len(ps) - max_weak` upwards.
:::

:::quiz
Q: Why do companies use structured interviews with scoring guides?
+ They predict job performance better
- They are shorter than an unstructured chat
- They let interviewers skip writing feedback
E: Every candidate gets the same questions, scored against the same guide. In Sackett and others (2022), structured interviews had the highest average validity of the common selection methods.

Q: Ten minutes into a coding round, you're stuck. What's the best move?
+ Say what you've tried, and start with a smaller case
- Stay silent until you have the full answer, so that you don't show any doubt on the way
- Start again in a different programming language
E: If you're still stuck after that, ask for a hint. It costs little, and silence gives the interviewer nothing to score.

Q: You think the last round went badly. What should you do before the next one?
+ Treat the next one as a fresh start
- Tell the next interviewer about it, and explain why
- Ask to redo the last round before you go on
E: Each round is scored on its own, and candidates often misjudge how their rounds went.

Q: Five rounds each go well with probability 0.8, independently. What is the chance that all five go well?
= 0.33 ~ 0.01
E: $0.8^5 \approx 0.328$.

Q: Your chance of an offer from each loop is 20%. What is the smallest number of loops that gives at least a 90% chance of one or more offers?
= 11
E: $1 - 0.8^n \ge 0.9$ first holds at $n = 11$, since $0.8^{10} \approx 0.107$ and $0.8^{11} \approx 0.086$.
:::
