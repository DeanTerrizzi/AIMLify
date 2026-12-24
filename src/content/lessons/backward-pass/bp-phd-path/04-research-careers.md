---
id: research-careers
title: Research Careers
summary: Where research training leads and how research careers work. What the data says about where AI PhDs go, academia from postdoc to tenure, research scientists and engineers in industry, startups, government institutes and non-profits, moving between paths, a Markov chain model of careers, and building a long career that matters.
minutes: 26
xp: 120
tags: phd, careers, academia, industry research, markov chains
added: 0.5.0
---

A PhD opens several doors, and the field changes fast enough that the doors move. This lesson surveys the main paths, what each is like from the inside, and how people move between them, ending with a model that turns career paths into something you can compute with.

## Where AI PhDs go

Stanford's annual **AI Index** tracks new AI PhDs in North America. Over the 2010s, industry overtook academia: the share taking industry jobs rose from 44% in 2010 to 66% in 2019, while the share entering academia fell from 42% to 24%. The 2026 report found that the number of new AI PhDs in the US and Canada rose by 22% between 2022 and 2024, and that the growth went to academia rather than industry. In 2024, about 63% took industry jobs and 32% academic ones, with government under 5%.

These numbers describe first jobs. Many people move later, in both directions.

## Academia

The academic path usually runs through some of these stages:

1. **Postdoc**: one to three years of research under a senior researcher, to broaden your work and publication record. In machine learning, strong candidates sometimes go straight to faculty jobs.
2. **Assistant professor** in the US, on the **tenure track**: about six years building a research group, winning grants, teaching and publishing, ending in a **tenure review** that grants a permanent post or ends the job. In the UK the first post is often called **lecturer** or assistant professor, with a probation period rather than a single tenure decision.
3. **Associate professor**, then **full professor**, with growing responsibility for leadership, funding and service.

The academic **job market** involves a research statement, a teaching statement, letters and a **job talk** that presents your research vision to the whole department. Successful candidates receive a startup package: funds for students, equipment and, increasingly, compute.

The appeal is freedom: you choose your problems, work with students and can pursue questions with no commercial value. The costs are lower pay than industry, much time spent on grants, teaching and administration, and, in modern machine learning, far less compute than industry labs have. Many academics respond by working on questions that need ideas more than scale, or by partnering with industry.

## Industry research

Industry labs employ **research scientists**, who set research directions and publish, and **research engineers**, who build the systems, infrastructure and experiments that research at scale depends on. At frontier labs the line between the two has blurred, and engineering strength is often the scarcer skill.

The appeal is compute, scale, strong colleagues, higher pay and seeing research reach products used by millions. The costs: research agendas follow company priorities, publication policies vary and some labs publish little, and teams can be reorganised when strategy changes. Career ladders resemble engineering ladders, with levels that reward growing scope and impact.

## Other paths

- **Startups**: founding a company or joining early, often to turn research into a product.
- **Government institutes**: several governments have created AI institutes that evaluate frontier models and inform policy, such as the UK's AI Security Institute and the US Center for AI Standards and Innovation.
- **Non-profit research organisations**, from large institutes to open research collectives.
- **Policy and governance**, where technical depth is scarce and valuable.
- **Quantitative finance**, which has long hired PhDs for research on noisy, competitive data.

## Moving between paths

Careers are less one-way than they look. Academics take sabbaticals or part-time roles in industry, and some hold joint appointments. Industry researchers move to startups, and some return to academia, often bringing industry experience to their teaching. The skills that transfer everywhere are the research skills this track is about: choosing problems, running careful experiments and communicating clearly.

## A Markov chain model

A career can be modelled, very roughly, as a **Markov chain**: each year you're in a state such as PhD, postdoc, faculty or industry, and you move to another state with some probability that depends only on where you are now. Some states are **transient**, meaning you'll eventually leave them, and some are **absorbing**, meaning that once there, the model keeps you there.

Order the states with the transient ones first and write the yearly transition matrix in blocks:

$$P = \begin{pmatrix} Q & R \\ 0 & I \end{pmatrix}$$

$Q$ holds the probabilities of moving between transient states and $R$ the probabilities of moving from a transient state into an absorbing one. The **fundamental matrix**

$$N = (I - Q)^{-1}$$

answers two questions. Its entry $N_{ij}$ is the expected number of years spent in transient state $j$ when starting from state $i$, so the row sums $N\mathbf{1}$ give the expected years before absorption. And $B = NR$ gives the probability of ending in each absorbing state.

With **illustrative** numbers, not data, suppose a PhD student stays a PhD student each year with probability 0.78, becomes a postdoc with 0.08, goes straight to a faculty post with 0.01, to industry with 0.11 and elsewhere with 0.02. Suppose a postdoc stays with probability 0.55, gets a faculty post with 0.15, goes to industry with 0.25 and elsewhere with 0.05. Then a new PhD student spends about 5.4 years in training on average and ends in industry with probability 0.70, in faculty with 0.17 and elsewhere with 0.13, which happens to resemble the AI Index figures. You'll compute these in the exercise.

The model is crude. Real careers depend on history, not just the current state, the probabilities change over time, and nobody is truly absorbed: people leave academia and return to it. Its value is in making assumptions explicit. If you think postdocs are a reliable path to faculty jobs, the model asks you to say how reliable, and shows how much the answer changes the outcome.

## A long career

- **Choose problems, not titles.** Careers built around questions you care about outlast careers built around job titles.
- **Keep learning.** The field's methods turn over every few years; the fundamentals in this track don't.
- **Build a reputation for reliability and integrity.** Careful, honest work compounds, and so does a reputation for overclaiming.
- **Mentor others.** Teaching sharpens your own understanding, and the people you help become your network.
- **Pace yourself.** Research is a long game, and burnout ends more careers than lack of talent.

:::exercise
id: career-markov
title: Careers as a Markov chain
--- prompt
Use NumPy. States are ordered with the transient ones first. Implement:

- `fundamental_matrix(Q)`: $N = (I - Q)^{-1}$.
- `expected_years(Q)`: the expected number of steps before absorption from each transient state, $N\mathbf{1}$, as an array.
- `absorption_probabilities(Q, R)`: $B = NR$, whose row $i$ gives the probability of ending in each absorbing state when starting from transient state $i$.
- `full_matrix(Q, R)`: the full square transition matrix with $Q$ and $R$ on top and $0$ and $I$ underneath.
- `simulate_careers(P, start, n_absorbing, n=5000, seed=0)`: run `n` careers from state `start` through the full transition matrix `P`, whose last `n_absorbing` states are absorbing, choosing each next state with `rng.choice(len(P), p=P[state])` and `rng = np.random.default_rng(seed)`. Return `(fractions, mean_steps)`: the fraction of careers ending in each absorbing state, as an array, and the average number of steps taken before absorption.
--- starter
import numpy as np

def fundamental_matrix(Q):
    return np.eye(len(Q)) + np.asarray(Q)

def expected_years(Q):
    return np.ones(len(Q))

def absorption_probabilities(Q, R):
    return np.asarray(R)

def full_matrix(Q, R):
    return np.asarray(Q)

def simulate_careers(P, start, n_absorbing, n=5000, seed=0):
    return np.full(n_absorbing, 1 / n_absorbing), 1.0
--- solution
import numpy as np

def fundamental_matrix(Q):
    Q = np.asarray(Q, float)
    return np.linalg.inv(np.eye(len(Q)) - Q)

def expected_years(Q):
    return fundamental_matrix(Q) @ np.ones(len(Q))

def absorption_probabilities(Q, R):
    return fundamental_matrix(Q) @ np.asarray(R, float)

def full_matrix(Q, R):
    Q, R = np.asarray(Q, float), np.asarray(R, float)
    t, a = R.shape
    P = np.zeros((t + a, t + a))
    P[:t, :t] = Q
    P[:t, t:] = R
    P[t:, t:] = np.eye(a)
    return P

def simulate_careers(P, start, n_absorbing, n=5000, seed=0):
    P = np.asarray(P, float)
    rng = np.random.default_rng(seed)
    k = len(P)
    first_absorbing = k - n_absorbing
    counts, steps = np.zeros(n_absorbing), 0
    for _ in range(n):
        state = start
        while state < first_absorbing:
            state = rng.choice(k, p=P[state])
            steps += 1
        counts[state - first_absorbing] += 1
    return counts / n, steps / n
--- tests
import numpy as np
# Illustrative numbers, not data. Transient: PhD, postdoc. Absorbing: faculty, industry, other.
Q = np.array([[0.78, 0.08], [0.0, 0.55]])
R = np.array([[0.01, 0.11, 0.02], [0.15, 0.25, 0.05]])
N = fundamental_matrix(Q)
assert np.allclose(N, [[1 / 0.22, 0.08 / (0.22 * 0.45)], [0, 1 / 0.45]]), "N = (I − Q)⁻¹"
years = expected_years(Q)
assert abs(years[0] - 5.3535) < 1e-3 and abs(years[1] - 2.2222) < 1e-3, "About 4.5 years as a PhD student plus 0.8 expected as a postdoc"
B = absorption_probabilities(Q, R)
assert np.allclose(B.sum(axis=1), 1), "Every career ends somewhere"
assert np.allclose(B[0], [1 / 6, 0.70202, 0.13131], atol=1e-4), f"From a PhD: faculty 0.17, industry 0.70, other 0.13; got {np.round(B[0], 3)}"
assert np.allclose(B[1], [1 / 3, 5 / 9, 1 / 9]), "From a postdoc: each year's exit splits 0.15 : 0.25 : 0.05"
P = full_matrix(Q, R)
assert P.shape == (5, 5) and np.allclose(P.sum(axis=1), 1) and np.allclose(P[2:, 2:], np.eye(3)), "Rows sum to 1; absorbing states stay put"
fractions, steps = simulate_careers(P, 0, 3)
assert np.allclose(fractions, B[0], atol=0.03), f"Simulation should match the fundamental matrix: {np.round(fractions, 3)}"
assert abs(steps - years[0]) < 0.25, f"Simulated mean time {steps:.2f} vs {years[0]:.2f}"
Q2 = np.array([[0.78, 0.08], [0.0, 0.73]])
R2 = np.array([[0.01, 0.11, 0.02], [0.09, 0.15, 0.03]])
assert np.allclose(absorption_probabilities(Q2, R2)[0], B[0]) and expected_years(Q2)[0] > years[0], "Slower postdoc exits in the same proportions: same destinations, more years"
--- hint
np.linalg.inv(np.eye(n) − Q) gives N. Multiply by a vector of ones for the expected years and by R for the absorption probabilities. In the simulation, loop until the state index reaches the first absorbing state, counting steps.
:::

:::quiz
Q: According to the AI Index, roughly what share of new AI PhDs in the US and Canada took industry jobs in 2024?
+ About two-thirds
- About a quarter
- Almost all
E: About 63% went to industry and 32% to academia, after a decade in which industry's share grew.

Q: In the fundamental matrix N = (I − Q)⁻¹, what does entry N_ij mean?
+ The expected number of steps spent in j, starting from i
- The probability of moving from state i to state j in exactly one step
- The probability of ending in absorbing state j
E: Both i and j are transient states. Row sums give the expected time before absorption; NR gives the absorption probabilities.

Q: A state is left with probability 0.25 each year and otherwise kept. How many years do you expect to stay in it, counting the first?
= 4
E: The stay is geometric: 1 / 0.25 = 4 years, which is also 1 / (1 − 0.75) from the fundamental matrix.

Q: What's the main value of a deliberately crude career model?
+ It makes assumptions explicit and shows how much each one changes the outcome
- It predicts any individual's career accurately
- It replaces talking to people in each path
E: Real careers depend on history and change over time, but stating the probabilities exposes what you believe.

Q: Which of these is a common reason researchers choose industry over academia?
+ Access to far more compute and engineering support
- Complete freedom to choose any research question
- Less pressure from organisational priorities
E: Industry offers scale and resources; academia offers more freedom over questions.
:::
