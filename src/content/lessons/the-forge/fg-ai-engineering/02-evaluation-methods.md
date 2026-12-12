---
id: evaluation-methods
title: Evaluating Open-Ended Outputs
summary: How to measure quality when there are many right answers. Functional checks and pass@k, similarity to references, AI judges and their biases, and pairwise comparisons turned into Elo ratings.
minutes: 24
xp: 90
tags: ai engineering, evaluation, llm as judge, pass@k, elo
added: 0.5.0
---

Evaluation is the hardest part of building on foundation models, and the part that most decides whether a product succeeds. Answers are open-ended, many are acceptable, and a fluent wrong answer can look better than a clumsy right one. This lesson goes beyond the basics of golden datasets and simple metrics to the full toolbox.

## Check it if you can

Whenever an output can be checked mechanically, check it. Mechanical checks are cheap, fast and objective.

- **Exact match**, after normalising, for short factual answers.
- **Format and constraint checks**: is the JSON valid against the schema? Is the summary under 100 words? Does the SQL parse?
- **Functional correctness**: run generated code against unit tests, execute the SQL against a test database, check that the plan's steps actually reach the goal.

For code, the standard metric is **pass@k**: the probability that at least one of $k$ samples passes the tests. Sampling exactly $k$ times gives a noisy estimate, so generate $n \ge k$ samples per problem, count the $c$ that pass, and use the unbiased estimator

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}},$$

averaged over problems. It's the chance that a random subset of $k$ of your $n$ samples contains at least one passing sample.

## Similarity to a reference

When you have reference answers but outputs vary in wording:

- **Lexical similarity** counts overlapping words or n-grams. That's the idea behind classic translation and summarisation metrics. It's cheap, but blind to paraphrase: "the film was great" and "I loved the movie" share almost nothing.
- **Semantic similarity** compares embeddings, so paraphrases score high. But it inherits the embedding model's blind spots, and similarity to one reference isn't quality.

Both need references, which are expensive to write and can't capture every good answer.

## AI as a judge

Using a strong model to grade outputs scales to open-ended tasks with no reference. There are three common forms:

- **Pointwise**: score one output against a rubric, such as "1–5 for faithfulness to the source".
- **Pairwise**: which of two outputs is better? Usually more reliable than absolute scores, for humans and models alike.
- **Reference-guided**: grade an output against a reference answer.

Judges have systematic biases. You need to know them:

- **Position bias**: preferring whichever answer comes first (or second). Fix: run every comparison in both orders, and count a win only when the verdicts agree.
- **Verbosity bias**: preferring longer answers. Fix: rubrics that reward concision, and length-controlled comparisons.
- **Self-preference**: favouring outputs from the same model family.
- **Inconsistency**: different scores for the same input on different runs.

Treat a judge like any other model: **measure its agreement with careful human labels** on a sample of your own data before relying on it, and re-check whenever you change the judge's model or prompt. Write rubrics with concrete criteria and examples of each score, and ask for the reasoning before the score.

## Comparisons become ratings

Pairwise preferences can rank many systems at once. In the **Elo** system, each system has a rating $R$. Before a comparison between A and B, the expected score of A is

$$E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}.$$

After it, $R_A \leftarrow R_A + K(S_A - E_A)$, where $S_A$ is 1 for a win, 0 for a loss and ½ for a tie. B is updated the same way, so the points are zero-sum. Beating a stronger opponent earns more. Elo depends on the order of matches; the **Bradley–Terry** model fits all comparisons at once by maximum likelihood and is the more principled choice for a fixed set of results. Public arenas that rank chat models from crowd votes are built on these ideas.

## Building an evaluation pipeline

- **Evaluate each component**, not just the end result: retrieval quality, tool-call accuracy and the final answer can each fail separately.
- **Use several criteria** with separate rubrics (correctness, faithfulness, tone, safety) rather than one vague "quality" score.
- **Slice the results** by user segment, topic and difficulty, because averages hide failures.
- **Size your eval set** for the differences you care about. With 100 examples, the 95% confidence interval on an 80% success rate is about ±8 points. Bootstrap your metrics, and don't celebrate a 2-point gain.
- **Watch for contamination**: public test sets may be in the model's training data.

:::exercise
id: aie-pass-at-k-elo
title: pass@k and Elo ratings
--- prompt
Write two functions:

- `pass_at_k(n, c, k)` returns the unbiased pass@k estimate, 1 − C(n − c, k) / C(n, k), for n samples of which c passed. Use `math.comb`.
- `elo_ratings(matches, k=32, start=1000)` takes a list of `(winner, loser)` pairs, processes them in order with the Elo update, and returns a dict mapping each player to their final rating. Players start at `start`.
--- starter
import math

def pass_at_k(n, c, k):
    return c / n


def elo_ratings(matches, k=32, start=1000):
    ratings = {}
    for winner, loser in matches:
        ratings[winner] = ratings.get(winner, start) + k
        ratings[loser] = ratings.get(loser, start) - k
    return ratings
--- solution
import math

def pass_at_k(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def elo_ratings(matches, k=32, start=1000):
    ratings = {}
    for winner, loser in matches:
        rw = ratings.get(winner, start)
        rl = ratings.get(loser, start)
        expected_w = 1 / (1 + 10 ** ((rl - rw) / 400))
        ratings[winner] = rw + k * (1 - expected_w)
        ratings[loser] = rl - k * (1 - expected_w)
    return ratings
--- tests
assert pass_at_k(10, 0, 1) == 0 and pass_at_k(10, 10, 1) == 1, "No passing samples gives 0; all passing gives 1"
assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-12, "pass@1 is just the pass rate c/n"
assert abs(pass_at_k(10, 3, 5) - (1 - 21 / 252)) < 1e-12, "pass@5 with 3 of 10 passing is 1 − C(7,5)/C(10,5)"
assert pass_at_k(5, 1, 5) == 1, "If k equals n and one sample passes, the chance is 1"
r = elo_ratings([("a", "b")])
assert abs(r["a"] - 1016) < 1e-9 and abs(r["b"] - 984) < 1e-9, "Equal ratings: the winner gains k/2 = 16"
r = elo_ratings([("a", "b"), ("a", "b"), ("b", "a")])
assert abs(sum(r.values()) - 2000) < 1e-9, "Elo is zero-sum"
assert r["a"] > r["b"], "a won two of three"
upset = elo_ratings([("a", "b")] * 5 + [("b", "a")])
gain = upset["b"] - elo_ratings([("a", "b")] * 5)["b"]
assert gain > 16, "Beating a stronger opponent should earn more than 16 points"
--- hint
For Elo, look up both ratings (defaulting to `start`), compute the winner's expected score `1 / (1 + 10 ** ((r_loser - r_winner) / 400))`, then add `k * (1 - expected)` to the winner and subtract the same amount from the loser.
:::

:::quiz
Q: A judge model prefers whichever answer is shown first 65% of the time, whatever the quality. What's the standard fix?
+ Run each comparison twice with the order swapped, and count a win only when both verdicts agree
- Always put your preferred system first
- Use a bigger judge and ignore the bias
- Ask the judge to be fair in the prompt
E: Swapping cancels position bias; inconsistent verdicts become ties or are discarded.

Q: You generate 10 samples per problem and 3 pass the tests. What is the estimated pass@1?
= 0.3
E: pass@1 = 1 − C(7,1)/C(10,1) = 1 − 7/10 = 0.3, the plain pass rate.

Q: In Elo, system A is rated 1200 and system B 1000. What is A's expected score against B?
= 0.76 ~ 1%
E: 1 / (1 + 10^(−200/400)) = 1 / (1 + 0.316) ≈ 0.76.

Q: Before trusting an LLM judge's scores, what should you do first?
+ Measure its agreement with careful human labels on a sample of your own data
- Check that it is the largest model available
- Ask it to explain its scores
- Nothing: judges are reliable by default
E: A judge is a model with its own errors and biases. Agreement with humans on your data is the evidence you need.
:::
