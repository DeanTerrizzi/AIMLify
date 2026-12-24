---
id: advisors-quals-thesis
title: Advisors, Milestones and the Thesis
summary: The structure of a PhD and the relationship at its centre. Choosing an advisor, matching markets and stable matching, working with your advisor, qualifying exams and proposals in the US, upgrades and the viva in the UK, defences in Europe, internships, writing the thesis, and what to do when things go wrong.
minutes: 26
xp: 120
tags: phd, advisors, stable matching, qualifying exams, thesis
added: 0.5.0
---

Your advisor (called a supervisor in the UK) shapes your PhD more than any other choice: the problems you work on, how you learn to do research, your network, and much of how the years feel. This lesson covers choosing one, the milestones every PhD passes through, and writing the thesis at the end.

## Choosing an advisor

The advisor usually matters more than the university's ranking. Things to weigh:

- **Research fit**: do their recent papers excite you, and would you be happy working in that area for years? Look at what they publish now, not what made them famous.
- **Advising style**: some meet weekly and steer closely; others expect you to work independently and appear when you need them. Neither is better in general, but one will suit you better.
- **Group**: a large group offers peers and senior students to learn from, but less of the advisor's time. A small group offers attention but fewer people to ask.
- **Track record**: where did former students go, and how long did they take? Were they first authors on their papers?
- **Stability**: secure funding, and whether the advisor is likely to move or leave. Moving with an advisor is possible but disruptive.
- **Culture**: how do current students talk about the group when the advisor isn't around? Ask them privately. It's the single most informative conversation you can have.

Questions worth asking the advisor directly: how do you choose students' projects? How often do you meet? What do you expect about hours, holidays and internships? How is authorship decided? What happened with students who struggled?

## Matching markets

Students and advisors choose each other, and both sides have preferences. Economists call this a **two-sided matching market**, and its central concept is **stability**. A matching is **unstable** if there's a **blocking pair**: a student and an advisor who'd both rather be together than with their current matches, where the advisor either has a free place or prefers this student to one of the students they have.

Gale and Shapley (1962) showed that a stable matching always exists and gave an algorithm to find one, **deferred acceptance**:

1. Every unmatched student proposes to their favourite advisor among those who haven't yet rejected them.
2. Each advisor tentatively holds the best proposals, up to their capacity, and rejects the rest.
3. Repeat until no student has anyone left to propose to.

Acceptances are deferred because an advisor can drop a held student when a better one proposes later. The result is stable, and it's the **student-optimal** stable matching: every student gets the best advisor they could have in any stable matching. Proposing truthfully is also a dominant strategy for students. The same algorithm, adapted, matches newly qualified doctors to US hospital residencies (Roth and Peranson, 1999) and students to schools in several cities, and the work earned Roth and Shapley the 2012 Nobel memorial prize in economics. Another result, sometimes called the **rural hospitals theorem**, says that the same students end up unmatched in every stable matching.

PhD admissions aren't run by a central algorithm, but the ideas still help. Offers with short deadlines, for example, push students to accept before they know their options, which is exactly the kind of pressure that produces unstable, regretted matches.

## Working with your advisor

- **Meet regularly**, usually weekly, with an agenda: what you did, what you found, where you're stuck, and what you plan next. Send a short written summary afterwards.
- **Share early and rough.** An advisor can redirect a week of work in five minutes, but only if they see it.
- **Agree on expectations early**: working hours, holidays, conferences, internships and authorship. Writing them down avoids misunderstandings later.
- **Own your PhD.** Your advisor is busy and has many students. You're responsible for your progress, your deadlines and asking for what you need.
- **Build a wider network**: co-advisors, collaborators, committee members and other students. No single person can give you all the advice you need.

## Milestones

The structure varies by country, but every PhD has checkpoints.

**In the US**, students usually take courses for a year or two and pass a **qualifying exam**. It might be a written exam on core material, an oral exam, or a presentation of early research, depending on the department. Next comes a **thesis proposal**, describing the planned research to a committee. Passing it makes you a **candidate**. The PhD ends with a **defence**: a public talk followed by questioning by the committee.

**In the UK**, the first year or so is probationary. An **upgrade** or **confirmation** review, typically after 12 to 18 months, involves a written report and an interview, and moves you from probationary to full PhD registration. Annual progress reviews follow. The PhD ends with a **viva voce**, a private oral examination by an internal and an external examiner, often lasting two to three hours. The most common outcome is a pass with minor corrections; other outcomes include major corrections, resubmission, or the award of a lower degree.

**In continental Europe** the structures vary widely. Many countries end with a public defence before a committee, and in some, such as the Nordic countries, an external **opponent** leads the questioning.

## Internships

Industry research internships, usually three to four months in summer, are common in machine learning PhDs. They bring compute, collaborators, a different perspective and often a paper, and many lead to job offers. Discuss timing with your advisor: an internship in the middle of a project can stall it, and one at the right moment can transform it.

## The thesis

A thesis is either a **monograph**, a book-length single work, or a **thesis by publication**, a collection of papers with an introduction and conclusion that turn them into one argument. In machine learning the second is common, at least in spirit: most theses are built from the student's papers. The introduction and the connecting chapters are where you show the work is a coherent contribution rather than a pile of projects.

Writing usually takes three to six months. Start with a chapter outline early in your final year, check your university's rules on reusing published papers and on co-authored work, and keep a clear statement of your own contribution to each paper.

## When things go wrong

Problems are common: projects stall, relationships sour, funding ends, life intervenes. Talk early, first to your advisor if you can, and otherwise to a co-advisor, your department's director of graduate studies or an ombudsperson. Changing advisors is more common than students think and is usually survivable, especially early. Leaving with a master's degree, if the PhD isn't right for you, isn't failure: it's a decision.

:::exercise
id: stable-matching
title: Match students to advisors
--- prompt
`student_prefs` maps each student to a list of advisors, favourite first; advisors not on the list are unacceptable to that student. `advisor_prefs` maps each advisor to a list of students, favourite first; students not on it are unacceptable. `capacities` maps each advisor to the number of students they can take. Implement:

- `deferred_acceptance(student_prefs, advisor_prefs, capacities)`: student-proposing deferred acceptance. Return a dict mapping every student to an advisor or `None`.
- `blocking_pairs(matching, student_prefs, advisor_prefs, capacities)`: the sorted list of `(student, advisor)` pairs where the student finds the advisor acceptable and prefers them to their current match (or is unmatched), and the advisor finds the student acceptable and either has a free place or prefers the student to one of their current students.
- `is_stable(matching, student_prefs, advisor_prefs, capacities)`: whether there are no blocking pairs.
--- starter
def deferred_acceptance(student_prefs, advisor_prefs, capacities):
    load = {a: 0 for a in advisor_prefs}
    match = {}
    for s, prefs in student_prefs.items():
        match[s] = None
        for a in prefs:
            if load[a] < capacities[a]:
                match[s] = a
                load[a] += 1
                break
    return match

def blocking_pairs(matching, student_prefs, advisor_prefs, capacities):
    return []

def is_stable(matching, student_prefs, advisor_prefs, capacities):
    return True
--- solution
def deferred_acceptance(student_prefs, advisor_prefs, capacities):
    rank = {a: {s: i for i, s in enumerate(prefs)} for a, prefs in advisor_prefs.items()}
    next_choice = {s: 0 for s in student_prefs}
    held = {a: [] for a in advisor_prefs}
    free = list(student_prefs)
    while free:
        s = free.pop(0)
        prefs = student_prefs[s]
        if next_choice[s] >= len(prefs):
            continue
        a = prefs[next_choice[s]]
        next_choice[s] += 1
        if s not in rank[a]:
            free.append(s)
            continue
        held[a].append(s)
        held[a].sort(key=lambda t: rank[a][t])
        if len(held[a]) > capacities[a]:
            free.append(held[a].pop())
    match = {s: None for s in student_prefs}
    for a, students in held.items():
        for s in students:
            match[s] = a
    return match

def blocking_pairs(matching, student_prefs, advisor_prefs, capacities):
    pairs = []
    for s, prefs in student_prefs.items():
        current = matching.get(s)
        better = prefs if current is None else prefs[:prefs.index(current)]
        for a in better:
            if s not in advisor_prefs[a]:
                continue
            students = [t for t, b in matching.items() if b == a]
            rank = advisor_prefs[a].index
            if len(students) < capacities[a] or any(rank(s) < rank(t) for t in students):
                pairs.append((s, a))
    return sorted(pairs)

def is_stable(matching, student_prefs, advisor_prefs, capacities):
    return not blocking_pairs(matching, student_prefs, advisor_prefs, capacities)
--- tests
import itertools
import numpy as np
sp = {"ana": ["kim", "lee", "ng"], "ben": ["kim", "ng"], "cai": ["lee", "kim", "ng"], "dev": ["kim", "lee"], "eli": ["ng", "kim", "lee"]}
ap = {"kim": ["cai", "eli", "ana", "dev", "ben"], "lee": ["ana", "dev", "cai", "eli"], "ng": ["ben", "ana", "eli", "cai"]}
cap = {"kim": 2, "lee": 1, "ng": 1}
m = deferred_acceptance(sp, ap, cap)
assert m == {"ana": "lee", "ben": "ng", "cai": "kim", "dev": None, "eli": "kim"}, f"Got {m}"
assert is_stable(m, sp, ap, cap), "Deferred acceptance always finds a stable matching"
bad = {"ana": "kim", "ben": "ng", "cai": "lee", "dev": "kim", "eli": None}
assert blocking_pairs(bad, sp, ap, cap) == [("eli", "kim")], "Kim prefers eli to both her students, and eli prefers Kim to nothing"
assert not is_stable(bad, sp, ap, cap), "One blocking pair makes a matching unstable"
two_s = {"s1": ["a1", "a2"], "s2": ["a2", "a1"]}
two_a = {"a1": ["s2", "s1"], "a2": ["s1", "s2"]}
one = {"a1": 1, "a2": 1}
assert deferred_acceptance(two_s, two_a, one) == {"s1": "a1", "s2": "a2"}, "When students propose, they get their first choices"
assert is_stable({"s1": "a2", "s2": "a1"}, two_s, two_a, one), "The advisors' favourite matching is stable too: stable matchings needn't be unique"
def all_matchings(sp, ap, cap):
    students = list(sp)
    options = [[None] + [a for a in sp[s] if s in ap[a]] for s in students]
    for combo in itertools.product(*options):
        if all(combo.count(a) <= cap[a] for a in cap):
            yield dict(zip(students, combo))
def rank(prefs, s, a):
    return len(prefs[s]) if a is None else prefs[s].index(a)
rng = np.random.default_rng(0)
for trial in range(150):
    S, A = [f"s{i}" for i in range(5)], ["a", "b", "c"]
    sp2 = {s: [A[j] for j in rng.permutation(3)[: rng.integers(1, 4)]] for s in S}
    ap2 = {a: [S[j] for j in rng.permutation(5)] for a in A}
    cap2 = {a: int(rng.integers(1, 3)) for a in A}
    m2 = deferred_acceptance(sp2, ap2, cap2)
    assert is_stable(m2, sp2, ap2, cap2), "Stable on random markets"
    stable = [x for x in all_matchings(sp2, ap2, cap2) if is_stable(x, sp2, ap2, cap2)]
    assert all(rank(sp2, s, m2[s]) <= rank(sp2, s, x[s]) for x in stable for s in S), "Student-optimal: no stable matching is better for any student"
    unmatched = {s for s in S if m2[s] is None}
    assert all({s for s in S if x[s] is None} == unmatched for x in stable), "Rural hospitals theorem: the same students are unmatched in every stable matching"
picky_s, picky_a = {"s1": ["a1", "a2"], "s2": ["a1"], "s3": ["a1"]}, {"a1": ["s2"], "a2": ["s1"]}
assert deferred_acceptance(picky_s, picky_a, {"a1": 2, "a2": 1}) == {"s1": "a2", "s2": "a1", "s3": None}, "a1 finds only s2 acceptable: s1 moves on to a2, and s3 has nowhere else to go"
assert is_stable({"s1": "a2", "s2": "a1", "s3": None}, picky_s, picky_a, {"a1": 2, "a2": 1}), "a1 has a free place, but nobody else is acceptable to a1"
--- hint
Keep, for each advisor, a list of tentatively held students sorted by the advisor's ranking. When a student proposes, add them, re-sort, and if the advisor is over capacity, release the worst-ranked student back into the queue. For blocking pairs, only check advisors the student ranks above their current match.
:::

:::quiz
Q: What usually matters more for a good PhD experience?
+ The advisor and group
- The university's overall ranking
- The size of the city
E: Your advisor shapes your problems, training and day-to-day experience far more than the institution's name.

Q: What makes a pair (student, advisor) a blocking pair?
+ Both prefer each other to their current matches
- The student is unmatched
- The advisor is over capacity, with more students than places
E: A blocking pair has a mutual incentive to break away, which is what makes a matching unstable.

Q: In student-proposing deferred acceptance, what do students get?
+ Their best partner in any stable matching
- Their first choice, always
- A random stable matching
E: The proposing side gets its optimal stable matching, and truthful proposing is a dominant strategy for it.

Q: In the UK, what is a viva?
+ A private oral examination of the thesis by internal and external examiners
- A public lecture to the department
- A written qualifying exam in the first year
E: The most common outcome is a pass with minor corrections.

Q: A student and advisor relationship has gone badly wrong. What's usually the best first step?
+ Talk to someone early
- Wait until the thesis is submitted
- Stop attending meetings
E: That's the advisor if possible, or a co-advisor or the director of graduate studies. Problems caught early are much easier to fix, and changing advisors is usually survivable.
:::
