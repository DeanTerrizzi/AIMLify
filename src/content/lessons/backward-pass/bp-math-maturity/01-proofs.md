---
id: proofs
title: Reading and Writing Proofs
summary: The working language of theory papers. Statements, quantifiers and how to negate them, the standard proof techniques, how to read a theorem's assumptions and constants, the classic mistakes, and how to check claims by computer and with proof assistants.
minutes: 26
xp: 120
tags: proofs, logic, quantifiers, mathematical maturity, research
added: 0.5.0
---

Every theory paper is a list of claims with arguments attached. Many empirical papers include a proposition or two as well, with the proof in an appendix that few readers check. **Mathematical maturity** isn't knowing lots of theorems. It's being comfortable with definitions, quantifiers and arguments: reading a theorem and knowing exactly what it promises, checking a proof step by step, and writing your own so that someone else can check it. This lesson is the toolkit the rest of the Backward Pass track uses.

## Statements, quantifiers and negation

An **implication** $P \Rightarrow Q$ says that whenever $P$ holds, $Q$ holds. It says nothing when $P$ is false. Three related statements are easy to confuse:
- The **converse**, $Q \Rightarrow P$, is a different claim and is often false. "Convex implies every local minimum is global" is true, but the converse isn't.
- The **contrapositive**, $\neg Q \Rightarrow \neg P$, is *equivalent* to the original, and is often easier to prove.
- "$P$ if and only if $Q$" means both directions hold: $P$ is **necessary** ($Q \Rightarrow P$) and **sufficient** ($P \Rightarrow Q$) for $Q$.

**Quantifiers** say how many objects a claim covers: $\forall$ ("for all") and $\exists$ ("there exists"). Their *order* matters:
- "For every dataset there is a network that fits it" ($\forall D\ \exists f$) is a statement about expressiveness, and true for large enough networks.
- "There is one network that fits every dataset" ($\exists f\ \forall D$) is false: a fixed network can't fit two datasets with contradictory labels.

In the first, $f$ may depend on $D$; in the second, it can't. Many subtle errors in proofs come from letting something depend on what it isn't allowed to.

To **negate** a statement, swap every $\forall$ with $\exists$ and negate the inner claim. A sequence $a_n$ converges to $L$ if for every tolerance $\varepsilon > 0$ there is a point $N$ after which every term is within $\varepsilon$ of $L$:

$$\forall \varepsilon > 0\ \exists N\ \forall n \ge N: |a_n - L| < \varepsilon$$

So $a_n$ *fails* to converge to $L$ if some tolerance is broken infinitely often:

$$\exists \varepsilon > 0\ \forall N\ \exists n \ge N: |a_n - L| \ge \varepsilon$$

Writing out the negation mechanically is the fastest way to see what a counterexample has to look like.

## The standard techniques

- **Direct proof.** Assume the hypotheses and derive the conclusion. *Claim: the sum of two convex functions is convex.* For $\theta \in [0, 1]$, apply the definition of convexity to each function and add the two inequalities. Done.
- **Contrapositive.** *Claim: if $n^2$ is even then $n$ is even.* Prove instead that an odd $n = 2k + 1$ has an odd square: $n^2 = 2(2k^2 + 2k) + 1$.
- **Contradiction.** Assume the claim is false and derive something impossible. *Claim: a finite hypothesis class $H$ can't shatter more than $\log_2 |H|$ points.* Suppose it shatters $d$ points with $2^d > |H|$. Shattering needs all $2^d$ labellings, each produced by a different hypothesis, so $|H| \ge 2^d$: a contradiction.
- **Induction.** Prove a base case and that each case implies the next. *Claim: gradient descent on $f(x) = \tfrac{\lambda}{2} x^2$ with step size $\eta$ gives $x_t = (1 - \eta\lambda)^t x_0$.* True at $t = 0$. If it holds at $t$, then $x_{t+1} = x_t - \eta \lambda x_t = (1 - \eta\lambda) x_t = (1 - \eta\lambda)^{t+1} x_0$. So the iterates shrink exactly when $|1 - \eta\lambda| < 1$, that is $0 < \eta < 2/\lambda$.
- **Counterexample.** One case is enough to refute a "for all". The polynomial $n^2 + n + 41$ is prime for $n = 0, 1, \dots, 39$, and then $40^2 + 40 + 41 = 41^2$. In ML, Reddi and others (2018) built a simple convex problem on which Adam provably fails to converge, refuting the belief that it always would.
- **Existence by probability.** To show an object exists, show that a *random* one works with positive probability. The Johnson–Lindenstrauss lemma (lesson 5) proves that good low-dimensional projections exist this way: a random projection works most of the time.

## Reading a theorem in a paper

A typical learning-theory result reads: *"Let the loss take values in $[0, 1]$. For any distribution and any $\delta \in (0, 1)$, with probability at least $1 - \delta$ over an i.i.d. sample of size $n$, every $h \in H$ satisfies $R(h) \le \hat R(h) + \dots$"*. Before reading the proof, take it apart:
- **Assumptions.** Bounded loss, i.i.d. data, a fixed class $H$ chosen before seeing the data. Each one is used somewhere in the proof. If the theorem would still hold without one, the authors usually would have dropped it.
- **Quantifiers.** "For any distribution" means worst case. "With probability at least $1 - \delta$" is over the random sample. "Every $h$" means the bound holds simultaneously for all hypotheses, including the one your algorithm picks after looking at the data. That simultaneity is the expensive part.
- **Constants and notation.** $O(\cdot)$ hides constant factors and $\tilde O(\cdot)$ hides logarithms too. $\Omega$ is a lower bound and $\Theta$ means both. A bound of $O(\sqrt{d/n})$ might be useless at your $n$ if the hidden constant is 100.
- **Sanity checks.** Try the smallest case ($n = 1$, $d = 1$). Check the limits: the bound should loosen as $\delta \to 0$ and tighten as $n \to \infty$. Check the units: a bound on a probability must be dimensionless.
- **Probe the assumptions.** Find an example where one assumption fails and see whether the conclusion fails too. That tells you which assumptions do the work.

## The classic mistakes

- **Quantifier creep.** Choosing a constant after seeing the point it must work for, when the theorem needs one constant for all points. Uniform continuity and uniform convergence exist precisely because this distinction matters.
- **Reusing the data.** A bound proved for one fixed hypothesis doesn't apply to the hypothesis you selected using the same sample. The union bound and its refinements exist to pay for that choice.
- **Swapping limits.** Exchanging a limit with an integral, an expectation with a derivative, or two limits with each other needs a justification. Lesson 4 gives the conditions.
- **Dividing by zero, and "without loss of generality".** Both hide special cases. "WLOG assume the data are centred" is fine only if centring changes nothing in the claim.
- **Circularity.** Using the conclusion, or something equivalent to it, along the way.

## Writing proofs, and checking them by machine

Good proofs are written for a reader. State the claim precisely. Give the idea in one sentence ("bound each term, then sum a geometric series"). Split long arguments into lemmas. Name every object before using it, and make each step small enough to check.

Computers help at both ends. **Before** proving a claim, spend a minute trying to break it numerically: random inputs, edge cases and grids find many false conjectures. **Proof assistants** such as Lean check every step mechanically against a library of formalised mathematics (mathlib). Large formalisation projects now include the Liquid Tensor Experiment (completed in 2022) and Tao's 2024 project on equational theories. AI systems have joined in. DeepMind's AlphaProof, which writes its proofs in Lean, reached silver-medal standard at the 2024 International Mathematical Olympiad together with its geometry system AlphaGeometry 2, and in 2025 systems from Google DeepMind and OpenAI reached gold-medal standard writing natural-language proofs. A model's proof can still contain a subtle gap, though, so read it as critically as you would a human's.

:::exercise
id: proof-tools
title: Try to break it first
--- prompt
Before trying to prove a claim, try to break it. Implement five small tools:

- `first_counterexample(claim, candidates)` returns the first candidate `x` for which `claim(x)` is false, or `None` if the claim holds for all of them.
- `is_prime(n)` returns whether the integer `n` is prime. Numbers below 2 are not prime.
- `forall_exists(rel, xs, ys)` returns whether for every `x` in `xs` there is some `y` in `ys` with `rel(x, y)`.
- `exists_forall(rel, xs, ys)` returns whether a single `y` in `ys` satisfies `rel(x, y)` for every `x` in `xs`.
- `largest_violation(lhs, rhs, xs)` checks a claimed inequality $\text{lhs}(x) \le \text{rhs}(x)$. It returns `(x, gap)` for the `x` with the largest `lhs(x) - rhs(x)`, or `None` if that gap is never positive.

Then use them. Set `euler_fails` to the first $n \ge 0$ for which $n^2 + n + 41$ is not prime. Set `bound_holds` to whether $x - x^2/2 \le \log(1 + x)$ at every point of the grid `xs` defined in the starter.
--- starter
import math

def first_counterexample(claim, candidates):
    return None

def is_prime(n):
    return n % 2 == 1

def forall_exists(rel, xs, ys):
    return all(rel(x, y) for x in xs for y in ys)

def exists_forall(rel, xs, ys):
    return any(rel(x, y) for x in xs for y in ys)

def largest_violation(lhs, rhs, xs):
    return None

xs = [i / 100 for i in range(1, 1001)]
euler_fails = None
bound_holds = None
--- solution
import math

def first_counterexample(claim, candidates):
    for x in candidates:
        if not claim(x):
            return x
    return None

def is_prime(n):
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True

def forall_exists(rel, xs, ys):
    return all(any(rel(x, y) for y in ys) for x in xs)

def exists_forall(rel, xs, ys):
    return any(all(rel(x, y) for x in xs) for y in ys)

def largest_violation(lhs, rhs, xs):
    best = max(xs, key=lambda x: lhs(x) - rhs(x))
    gap = lhs(best) - rhs(best)
    return (best, gap) if gap > 0 else None

xs = [i / 100 for i in range(1, 1001)]
euler_fails = first_counterexample(lambda n: is_prime(n * n + n + 41), range(1000))
bound_holds = largest_violation(lambda x: x - x * x / 2, lambda x: math.log(1 + x), xs) is None
--- tests
import math
assert [n for n in range(20) if is_prime(n)] == [2, 3, 5, 7, 11, 13, 17, 19], "Primes below 20; 0 and 1 aren't prime"
assert not is_prime(1681) and is_prime(1601), "1681 = 41 × 41"
assert first_counterexample(lambda n: n < 10, range(5)) is None, "If the claim holds everywhere, return None"
assert first_counterexample(lambda n: n * n < 50, range(100)) == 8, "The first n with n² ≥ 50 is 8"
assert euler_fails == 40, f"n² + n + 41 is prime for n = 0..39 and fails at 40; got {euler_fails}"
pairs = range(-3, 4)
assert forall_exists(lambda x, y: x + y == 0, pairs, pairs), "Every x has a y = −x"
assert not exists_forall(lambda x, y: x + y == 0, pairs, pairs), "No single y cancels every x: the order of quantifiers matters"
assert exists_forall(lambda x, y: y >= x, range(5), range(6)), "y = 5 is at least every x in 0..4"
assert not forall_exists(lambda x, y: y > x, range(6), range(6)), "Nothing in 0..5 exceeds 5"
assert bound_holds is True, "log(1 + x) ≥ x − x²/2 for every x ≥ 0"
v = largest_violation(lambda x: x - x * x / 4, lambda x: math.log(1 + x), xs)
assert v is not None and abs(v[0] - 1.0) < 1e-9 and abs(v[1] - (0.75 - math.log(2))) < 1e-9, f"x − x²/4 ≤ log(1 + x) is false, worst at x = 1; got {v}"
assert largest_violation(lambda x: 1 + x, lambda x: math.exp(x), [-2, -1, 0, 1, 2]) is None, "1 + x ≤ eˣ everywhere, with equality at 0, which isn't a violation"
--- hint
`forall_exists` puts `any` inside `all`; `exists_forall` puts `all` inside `any`. The order of the generators is the order of the quantifiers. For `largest_violation`, use `max(xs, key=...)` and only report the point if its gap is strictly positive.
:::

:::quiz
Q: Which statement is logically equivalent to "if a function is differentiable, it is continuous"?
+ If a function is not continuous, it is not differentiable
- If a function is continuous, it is differentiable
- If a function is not differentiable, it is not continuous
E: That's the contrapositive. The other two are the converse and the inverse, and both are false: |x| is continuous but not differentiable at 0.

Q: What is the negation of "for every ε > 0 there is a δ > 0 such that every x within δ of a satisfies |f(x) − f(a)| < ε"?
+ There is an ε > 0 such that for every δ > 0 some x within δ of a has |f(x) − f(a)| ≥ ε
- For every ε > 0 there is no δ > 0 that works for any x
- There is a δ > 0 such that for every ε > 0 every x within δ of a has |f(x) − f(a)| ≥ ε
E: Swap each quantifier and negate the inner statement. The negation describes a discontinuity at a.

Q: For which n does n² + n + 41 first fail to be prime?
= 40
E: 40² + 40 + 41 = 1681 = 41². Checking many cases is evidence, never proof.

Q: A paper proves a generalisation bound for "any fixed hypothesis h". Why can't you apply it directly to the model your training algorithm selected?
+ The selected model depends on the same sample
- Bounds only apply to linear models
- The selected model has zero training error, which makes the bound infinite
E: So h wasn't fixed beforehand, which the bound assumes. Paying for the choice is what the union bound and its refinements, such as VC and Rademacher bounds, are for.

Q: To show that a good random projection exists, the Johnson–Lindenstrauss proof shows that a random projection works with positive probability. Which technique is this?
+ The probabilistic method
- Proof by induction on the number of points
- Proof by the contrapositive statement
E: If a random choice succeeds with positive probability, at least one good choice must exist.
:::
