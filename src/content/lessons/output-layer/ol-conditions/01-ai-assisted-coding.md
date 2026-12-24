---
id: ai-assisted-coding
title: AI-Assisted Coding Rounds
summary: Coding interviews where you work with an AI assistant, and the rounds that still ban one. What these rounds test, a method for using the assistant against the clock, where AI drafts tend to go wrong, and how to check code you didn't write with differential testing and shrinking.
minutes: 24
xp: 90
tags: interviews, ai-assisted, coding, testing, careers
added: 0.5.0
---

For years the rule was simple: no outside help in a coding interview. Then AI assistants became part of everyday programming, and some candidates began using them in secret during remote interviews. Companies have responded in two opposite ways, and you're likely to meet both.

## Two responses

**Bring the assistant into the room.** In June 2025 Canva told candidates for backend, machine learning and frontend roles that it expected them to use AI tools such as Copilot, Cursor or Claude in technical interviews. For backend and frontend roles, it replaced a computer-science fundamentals screen with an AI-assisted coding round. Later that year Meta began piloting coding rounds with an AI assistant built into the interview environment. It said the format is closer to how its engineers actually work, and makes AI-based cheating less effective.

**Take the assistant out of the room.** Other companies moved at least one round back to an office. In mid-2025 Google said it would add in-person rounds, so that interviewers could check fundamentals face to face.

So prepare for both kinds of round: one where you're expected to use an assistant well, and one where you write code with no help at all. AIMLify's **Coding Round** has an AI-assisted format, and the AI Engineer **Interview Loop** includes an AI-assisted round.

## What changes, and what doesn't

What changes:

- **The problems get bigger.** With an assistant, a round can use a realistic task instead of a single puzzle: extend a small project with several files, make a failing test suite pass, or add a feature to an existing data pipeline.
- **The signal moves from typing to judgement.** The interviewer can see every prompt you write and every suggestion you accept or reject.

What doesn't:

- You still have to understand the problem before anyone, human or model, writes code.
- You must be able to explain every line you submit. "The assistant wrote it" is not an answer.
- Clear communication still counts for more than speed.

Rubrics for these rounds usually look for four things:

1. **Problem solving**: did you clarify the task and plan before prompting?
2. **Use of the tool**: were your prompts specific, with context and constraints, and did you use the assistant for the right pieces?
3. **Verification**: did you read and test what it produced, and catch its mistakes?
4. **Quality and communication**: is the final code clean, and did you explain your decisions as you went?

## A method for the round

1. **Understand the task yourself first.** Read the brief and any existing code. Ask clarifying questions. Write two or three small examples with their expected outputs. The assistant can't do this part for you, because it doesn't know what the interviewer meant.
2. **Break the task down out loud.** Split it into pieces small enough to check one at a time: a parser, the core function, a test helper.
3. **Prompt like a specification.** Give the function signature, the input format, the edge cases and an example, and ask for one piece at a time. Vague prompts get plausible, generic code.
4. **Read every line.** Compare the draft with the specification line by line. Don't accept code you couldn't have written yourself.
5. **Test it.** Run your examples, then the edge cases, then compare it with a slow but obviously correct version on many random inputs (more on this below).
6. **Narrate your choices.** For example: "I'll let it write the file parsing, which is boilerplate, and write the merge logic myself, because that's where the edge cases are." Interviewers can only score decisions they can hear.

Know when not to use the assistant. For a ten-line function you fully understand, typing it yourself is often quicker than prompting, reading the result and fixing it.

## Where AI drafts go wrong

Code from an assistant usually looks idiomatic and survives a quick glance. Its mistakes cluster in predictable places, so check these first:

- **Edge cases**: empty input, a single element, ties, duplicates, leftovers when sizes don't divide evenly, the last group after a loop.
- **Boundaries**: `<` instead of `<=`, slices that are off by one, inclusive versus exclusive ranges.
- **Silent assumptions**: that the input is sorted, has no missing values, has unique keys or contains only positive numbers.
- **Ignored parameters**: a `seed` that is never used, an `axis` that is dropped, a value that should come from an argument but is hard-coded.
- **Invented APIs**: functions or arguments that don't exist in your version of a library, or that exist but behave differently.
- **Hidden state**: the global random generator, mutable default arguments, functions that modify their inputs.
- **Complexity**: a quadratic loop where the input size needs something faster.
- **Leakage in ML code**: a scaler or encoder fitted on all the data before the split, or features chosen using the test set.
- **Tests that agree with the bug**: if the same assistant writes both the code and its tests, both can share the same misunderstanding. Write the key test cases yourself.

## Checking code you didn't write

The quickest way to gain confidence in a draft is to compare it with a version that would be too slow for real use but is obviously correct: try every pair, sort and scan, or recompute everything from scratch. Run both on many random inputs and compare their outputs. This is **differential testing** (McKeeman 1998).

When the two disagree you have a **counterexample**, but a random one is often long and confusing. **Shrinking** makes it small: remove one element at a time, and keep the shorter input whenever it still fails. When no single removal still fails, every remaining element matters. The input is then **1-minimal**, and the bug is usually obvious at a glance. This is a simple form of **delta debugging** (Zeller and Hildebrandt 2002). Property-based testing tools do it for you: the idea comes from QuickCheck (Claessen and Hughes 2000), and Hypothesis brings it to Python.

Two details matter:

- **Give each function its own copy of the input.** A draft that sorts or empties its argument in place would otherwise change what the other function sees.
- **Count a crash as a failure.** "Raises an exception on an empty list" is exactly the kind of bug you want to find.

:::callout tip When AI isn't allowed
If a round bans assistants, don't use one. It's dishonest, many companies now check for it, and it defeats the purpose of a round designed to see your fundamentals. Practise both formats: plain timed rounds, and AI-assisted rounds whose problems come with a buggy draft for you to find and fix.
:::

:::exercise
id: assistant-review
title: Test and fix the assistant's draft
--- prompt
An assistant wrote `sessionize(ts, gap)` during a data-coding round. The specification:

- `ts` is a list of event times for one user, **in any order and possibly with repeats**;
- sort the times and split them into sessions, where a new session starts when the time since the previous event is **more than** `gap`;
- return a list of `(start, end, count)` tuples, one per session, in time order. An empty list gives `[]`.

Build two testing tools, then use them to fix the draft:

1. `find_counterexample(candidate, reference, make_input, trials=500, seed=0)`: create `rng = random.Random(seed)`. In each trial, `args = make_input(rng)` is a tuple of arguments. Call `reference` and `candidate` on **separate deep copies** of `args` (with `copy.deepcopy`). Return `args` from the first trial where the outputs differ or the candidate raises an exception. Return `None` if every trial agrees.
2. `shrink(xs, fails)`: `fails(lst)` is true when a list still triggers the bug. Try removing one element at a time, from the front. As soon as a shorter list still fails, keep it and start again. Stop when no single removal still fails, and return the list. Don't modify `xs` itself.
3. **Fix `sessionize`.** The draft in the starter has four bugs.
--- starter
import copy
import random

# The assistant's draft. It looks reasonable, and it is wrong in four ways.
def sessionize(ts, gap):
    sessions = []
    start = prev = ts[0]
    count = 1
    for t in ts[1:]:
        if t - prev >= gap:
            sessions.append((start, prev, count))
            start, count = t, 0
        count += 1
        prev = t
    return sessions

def find_counterexample(candidate, reference, make_input, trials=500, seed=0):
    # Return the first generated input where the two functions disagree, or None
    return None

def shrink(xs, fails):
    # Remove elements one at a time while the input still fails
    return list(xs)
--- solution
import copy
import random

def sessionize(ts, gap):
    sessions = []
    for t in sorted(ts):
        if sessions and t - sessions[-1][1] <= gap:
            start, _, count = sessions[-1]
            sessions[-1] = (start, t, count + 1)
        else:
            sessions.append((t, t, 1))
    return sessions

def find_counterexample(candidate, reference, make_input, trials=500, seed=0):
    rng = random.Random(seed)
    for _ in range(trials):
        args = make_input(rng)
        want = reference(*copy.deepcopy(args))
        try:
            got = candidate(*copy.deepcopy(args))
        except Exception:
            return args
        if got != want:
            return args
    return None

def shrink(xs, fails):
    xs = list(xs)
    changed = True
    while changed:
        changed = False
        for i in range(len(xs)):
            shorter = xs[:i] + xs[i + 1:]
            if fails(shorter):
                xs = shorter
                changed = True
                break
    return xs
--- tests
def brute(ts, gap):
    ts = sorted(ts)
    out, i = [], 0
    while i < len(ts):
        j = i
        while j + 1 < len(ts) and ts[j + 1] - ts[j] <= gap:
            j += 1
        out.append((ts[i], ts[j], j - i + 1))
        i = j + 1
    return out
def draft(ts, gap):
    sessions = []
    start = prev = ts[0]
    count = 1
    for t in ts[1:]:
        if t - prev >= gap:
            sessions.append((start, prev, count))
            start, count = t, 0
        count += 1
        prev = t
    return sessions
gen = lambda rng: ([rng.randint(0, 30) for _ in range(rng.randint(0, 8))], rng.choice([1, 3, 5]))
cx = find_counterexample(draft, brute, gen)
assert cx is not None, "The draft is buggy, so random testing should find an input where it disagrees with the reference"
try:
    really_bad = draft(list(cx[0]), cx[1]) != brute(list(cx[0]), cx[1])
except Exception:
    really_bad = True
assert really_bad, "The input you return must really make the draft fail"
assert find_counterexample(draft, brute, gen) == cx, "The same seed must give the same counterexample"
assert find_counterexample(brute, brute, gen) is None, "Two correct functions should never disagree"
def rude(ts, gap):
    out = brute(list(ts), gap)
    ts.clear()
    return out
assert find_counterexample(rude, brute, gen) is None and find_counterexample(brute, rude, gen) is None, "Give each function its own deep copy of the arguments, so one that empties its input can't affect the other"
xs = [5, 1, 9, 3, 1, 7]
assert shrink(xs, lambda v: len(v) != len(set(v))) == [1, 1], "Shrinking a list with a repeat should leave just the repeated pair"
assert xs == [5, 1, 9, 3, 1, 7], "Don't modify the list you were given"
big = lambda v: sum(v) >= 15
s = shrink(list(range(10)), big)
assert big(s) and all(not big(s[:i] + s[i + 1:]) for i in range(len(s))), "The result must still fail, and removing any single element must make it pass"
assert sessionize([], 5) == [], "No events, no sessions"
assert sessionize([3], 5) == [(3, 3, 1)], "Don't forget the last session"
assert sessionize([0, 5, 10, 16], 5) == [(0, 10, 3), (16, 16, 1)], "A gap of exactly `gap` stays in the same session; only a longer gap starts a new one"
assert sessionize([10, 0, 5, 5], 5) == [(0, 10, 4)], "Sort the times first; repeats count as separate events"
assert find_counterexample(sessionize, brute, gen, trials=3000, seed=1) is None, "Your sessionize should agree with the reference on thousands of random inputs"
silent = find_counterexample(lambda ts, gap: [], brute, gen)
assert silent is not None and len(silent[0]) > 0, "A candidate can be wrong without raising an exception, so compare the outputs"
def rude_and_wrong(ts, gap):
    ts.clear()
    return []
assert find_counterexample(rude_and_wrong, brute, gen) == silent, "Return the original arguments, not a copy the candidate has changed"
--- hint
Work the way you would in the round. Once `find_counterexample` and `shrink` work, run them on the draft (wrap the draft in `try`/`except` inside `fails`, so a crash counts as failing). Each shrunk counterexample points at one bug. Fix it and repeat until no counterexample is left. In `find_counterexample`, compute the reference's answer first, then call the candidate inside `try`/`except Exception`.
:::

:::quiz
Q: In an AI-assisted coding round, what is the interviewer mainly assessing?
+ How you clarify, break down, check and explain the work, using the assistant as a tool
- How quickly the assistant can produce a complete solution
- Whether you can avoid writing any code yourself
E: The assistant's output is cheap. Your judgement about it is the signal.

Q: The assistant's function passes the two examples given in the task. What should you do next?
+ Test edge cases and many random inputs
- Submit it, because two passing examples show it works
- Ask the assistant whether its code is correct
E: Compare its results with those of a simple, obviously correct version. The examples in a task rarely cover the edge cases, and asking the same model to grade its own work adds little.

Q: Why should a differential test give each function its own copy of the input?
+ A function that changes its input would affect the other
- Copies make the test run faster, because each function can keep its data close by
- Python needs copies to compare lists
E: Modifying inputs is a common hidden side effect in drafts. That can hide real bugs or report false ones.

Q: What does shrinking a counterexample give you?
+ A small input that still fails, which usually makes the bug obvious
- Proof that the code has no other bugs
- A faster version of the function
E: A failing input with one or two elements often points straight at the faulty line.

Q: A round's rules say no AI tools. What should you do?
+ Work without them, having practised that format beforehand
- Use one quietly in another window
- Refuse to do the round
E: It's dishonest and increasingly detected, and in-person rounds test the same fundamentals anyway.
:::
