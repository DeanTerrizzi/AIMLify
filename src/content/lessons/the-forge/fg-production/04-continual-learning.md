---
id: continual-learning
title: Continual Learning and Testing in Production
summary: Keep models current and prove each update works. Retraining from scratch versus continuing training, deciding how often to update, the hard parts of fresh labels and evaluation, and testing in production with interleaving and bandits.
minutes: 24
xp: 90
tags: production, continual learning, retraining, interleaving, bandits
added: 0.5.0
---

The world a model was trained on keeps changing: new users, new products, new slang, new fraud tricks. **Continual learning** here means updating models often and safely. It's mainly an engineering problem: pipelines, labels and evaluation, rather than a new kind of algorithm.

## Retraining or continuing training

- **Stateless retraining**: train a fresh model from scratch on a recent window of data, say the last 90 days, each time.
- **Stateful training**: continue training the current model on only the data that arrived since the last update.

Stateful training needs far less data and compute per update and converges quickly, so it can run daily or even hourly. It has costs: the model can slowly drift, it can forget rare but important patterns (replaying a sample of older data helps), and reproducing a model means replaying its whole chain of updates. Many teams update statefully often and retrain from scratch occasionally.

Note the difference between **data iteration**, where the same model learns from new data, and **model iteration**, where a new architecture or new features need training from scratch.

## How often should you update?

Measure the value of fresh data instead of guessing. Train several models on windows that end at different times (a month ago, a week ago, yesterday) and evaluate all of them on the same, most recent test period. If the model trained up to yesterday is clearly better, update more often; if they're all similar, you can save the compute.

Updates can be triggered:

- **on a schedule** (simple and predictable);
- **by a drop in performance** (needs fresh labels);
- **by drift** in the input distribution (available immediately, but not every shift hurts);
- **by data volume**, after enough new examples arrive.

## The hard parts

- **Fresh labels.** Clicks arrive within seconds, but loan defaults take months. The length of the feedback loop limits how fast you can learn.
- **Evaluating every update.** Frequent updates make it tempting to skip checks. Automate the release gate so every update passes the same tests.
- **Versioning.** Keep track of which data and which previous model produced each version, so you can roll back and reproduce.

## Testing in production

Offline evaluation can't fully predict how a model will perform with real users. Besides shadow deployments, canaries and A/B tests from the Deploying Models lesson, two methods matter for frequent updates.

### Interleaving

To compare two **rankers**, show each user a single list that mixes results from both, and see whose results get clicked. Because every user compares both rankers directly, differences between users cancel out, and interleaving can detect a preference with far fewer users than an A/B test. The trade-off: it measures which results people prefer, not business outcomes like revenue. Teams often use it to shortlist candidates quickly and confirm the winner with an A/B test.

**Team-draft interleaving** builds the mixed list the way children pick teams. In each round a coin decides which ranker picks first, then each ranker adds its best result that isn't already in the list, and every result remembers which "team" added it. Clicks are credited to teams, and the team with more clicks wins that session.

### Bandits

An A/B test splits traffic evenly for its whole duration, even after one model is clearly worse. A **bandit** shifts traffic towards the better model as evidence arrives, so fewer users get the worse one. Thompson sampling and UCB are the common choices. Bandits need short feedback loops and more infrastructure, and they're less suited to measuring slow effects.

:::widget bandits
:::

:::exercise
id: prod-team-draft
title: Team-draft interleaving
--- prompt
Write:

- `team_draft(a, b, length, a_first)`: merge rankings `a` and `b` (lists of item ids, best first). `a_first` is a list of booleans, one per round; `True` means A picks first in that round (in practice these are fair coin flips). In each round, each ranker in turn adds its highest-ranked item that isn't already in the merged list, if it has one, and records it as its own. Stop as soon as the list has `length` items, or when a whole round adds nothing. Return `(merged, teams)`, where `teams[i]` is `"A"` or `"B"` for `merged[i]`.
- `preference(teams, clicked)`: `clicked` is a list of clicked positions in the merged list. Return `"A"`, `"B"` or `"tie"`, whichever team's results got more clicks.
- `b_win_rate(outcomes)`: given many sessions' outcomes (`"A"`, `"B"` or `"tie"`), return the share of **decided** sessions that B won, or `None` if none were decided.
--- starter
def team_draft(a, b, length, a_first):
    merged = (a + b)[:length]
    return merged, ["A"] * len(merged)


def preference(teams, clicked):
    return "tie"


def b_win_rate(outcomes):
    return 0.5
--- solution
def team_draft(a, b, length, a_first):
    merged, teams = [], []
    for first in a_first:
        added = False
        order = [("A", a), ("B", b)] if first else [("B", b), ("A", a)]
        for team, ranking in order:
            if len(merged) >= length:
                return merged, teams
            pick = next((x for x in ranking if x not in merged), None)
            if pick is not None:
                merged.append(pick)
                teams.append(team)
                added = True
        if len(merged) >= length or not added:
            break
    return merged, teams


def preference(teams, clicked):
    a = sum(1 for i in clicked if teams[i] == "A")
    b = sum(1 for i in clicked if teams[i] == "B")
    return "A" if a > b else "B" if b > a else "tie"


def b_win_rate(outcomes):
    decided = [o for o in outcomes if o != "tie"]
    if not decided:
        return None
    return sum(1 for o in decided if o == "B") / len(decided)
--- tests
a = ["x1", "x2", "x3", "x4"]
b = ["x2", "x5", "x1", "x6"]
coins = [True, False, True, False, True]
merged, teams = team_draft(a, b, 6, coins)
assert merged == ["x1", "x2", "x5", "x3", "x4", "x6"], f"Got {merged}: each ranker adds its best item not already in the list"
assert teams == ["A", "B", "B", "A", "A", "B"], f"Got {teams}"
m5, t5 = team_draft(a, b, 5, coins)
assert m5 == merged[:5] and t5 == teams[:5], "Stop as soon as the list is long enough, even mid-round"
assert team_draft([1, 2], [2, 1], 10, [True] * 10) == ([1, 2], ["A", "B"]), "Stop when a whole round adds nothing"
assert team_draft([1], [1, 2, 3], 3, [True] * 5) == ([1, 2, 3], ["A", "B", "B"]), "A ranker with nothing new simply skips its turn"
assert team_draft(a, a, 4, [False] * 4)[0] == a, "Two identical rankings merge into the same ranking"
assert preference(teams, [1, 2]) == "B"
assert preference(teams, [0, 1]) == "tie" and preference(teams, []) == "tie"
assert preference(teams, [0, 3, 5]) == "A"
assert abs(b_win_rate(["A", "B", "tie", "B", "B"]) - 0.75) < 1e-12, "Ignore ties: B won 3 of the 4 decided sessions"
assert b_win_rate(["tie", "tie"]) is None
--- hint
Loop over `a_first`. In each round, build the order of the two rankers, and for each one find the first item of its ranking that isn't in `merged` yet, checking the length before every pick.
:::

:::quiz
Q: Why can interleaving detect a difference between two rankers with far fewer users than an A/B test?
+ Every user sees results from both rankers, so differences between users cancel out
- It uses more traffic per user
- It doesn't need randomisation
- It measures revenue directly
E: Each session is a direct comparison, which removes most of the noise from differences between users.

Q: What can interleaving NOT tell you?
+ How the new ranker affects business metrics such as revenue or retention
- Which ranker's results users prefer
- Whether the rankers differ at all
- Which results were clicked
E: Each user sees a mix of both rankers, so long-term business effects can't be attributed to either one. Confirm with an A/B test.

Q: What is stateful training?
+ Continuing to train the current model on only the newly arrived data
- Retraining from scratch on a sliding window
- Training a model that stores user sessions
- Training on a fixed historical dataset
E: It's cheap and fast, but needs care with forgetting and reproducibility.

Q: A model trained on data up to yesterday scores much better on this week's traffic than an identical model trained on data up to a month ago. What does that suggest?
+ Fresh data is valuable here, so update more often
- The older model is overfitting
- The test set is leaking
- Daily updates would make no difference
E: Comparing training windows on the same recent test period measures the value of freshness.
:::
