---
id: dags-confounding
title: Causal Graphs and Confounding
summary: Drawing causal assumptions as graphs. Chains, forks and colliders, d-separation, interventions and the do-operator, the backdoor criterion and the adjustment formula, good and bad controls (mediators, colliders, M-bias, instruments), the front-door criterion, and where graphs come from.
minutes: 30
xp: 110
tags: causal-inference, dags, confounding, backdoor-criterion, colliders
added: 0.5.0
---

The previous lesson ended with a puzzle: the same table of numbers can call for adjusting for a variable or for leaving it alone, depending on how the variables cause each other. **Causal graphs** (directed acyclic graphs, or DAGs), developed largely by Judea Pearl, make that dependence explicit. You draw what you believe causes what, and the graph tells you which variables to adjust for.

## Drawing assumptions

Each node is a variable, and an arrow $A \to B$ means that $A$ directly causes $B$: change $A$, holding everything else fixed, and $B$ changes. The graph must be **acyclic**: no variable can cause itself through a loop. Behind the graph sits a *structural causal model*, in which each variable is some function of its parents plus independent noise, such as $Y = f(T, C, \varepsilon_Y)$.

The missing arrows are the strong assumptions. Every pair of variables without an arrow between them is a claim that neither directly causes the other. A graph is only as good as those claims, and they come from knowledge of the problem, not from the data.

## Three junctions

Every path through a graph is built from three kinds of junction:

- **Chain**, $T \to M \to Y$: $M$ is a **mediator** that carries part of $T$'s effect. $T$ and $Y$ are associated, and conditioning on $M$ blocks the path.
- **Fork**, $T \leftarrow C \to Y$: $C$ is a **common cause**, or confounder. It creates an association between $T$ and $Y$ even if neither affects the other: ice-cream sales and drownings rise together because hot weather drives both. Conditioning on $C$ blocks the path.
- **Collider**, $T \to K \leftarrow Y$: $K$ is a **common effect**. The path is blocked as long as you leave $K$ alone. Conditioning on $K$, or on anything $K$ causes, *opens* it.

Colliders are the junction people find surprising. Suppose a college admits students with high test scores *or* exceptional sporting talent. In the population, the two traits are unrelated. Among admitted students they are negatively related: an admitted student with a mediocre score is probably a gifted athlete. Selecting on admission, a collider, manufactured the correlation. Joseph Berkson described this effect in 1946 in hospital patients, where selecting on admission can make two diseases appear related. It explains many spurious findings from studies of selected groups.

## d-separation

These rules combine into **d-separation**. A path between two variables is **blocked** by a set $S$ of conditioning variables if either:

- it contains a chain or fork whose middle variable is in $S$; or
- it contains a collider such that neither the collider nor any of its descendants is in $S$.

Two variables are **d-separated** by $S$ if every path between them is blocked. Then they are independent given $S$ in every distribution the graph can generate. This is how a graph turns causal assumptions into testable predictions about independence, and into rules for adjustment.

## Interventions and the do-operator

Conditioning and intervening are different. $P(Y \mid T = t)$ describes the units that *happen* to have $T = t$. $P(Y \mid \text{do}(T = t))$ describes what would happen if we *set* $T$ to $t$ for everyone. In the graph, an intervention deletes every arrow into $T$: whatever used to cause $T$ no longer does. A causal effect is a statement about $\text{do}$, and the task is to rewrite it in terms of ordinary probabilities that data can estimate.

## The backdoor criterion

A **backdoor path** from $T$ to $Y$ is a path that starts with an arrow *into* $T$, such as $T \leftarrow C \to Y$. These paths carry association that isn't causation. A set of variables $S$ satisfies the **backdoor criterion** if:

1. no variable in $S$ is a descendant of $T$; and
2. $S$ blocks every backdoor path from $T$ to $Y$.

If it does, the effect is identified by the **adjustment formula**:

$$P\big(y \mid \text{do}(t)\big) = \sum_s P(y \mid t, s)\, P(s)$$

This is exactly the standardisation of the previous lesson. The backdoor criterion says when it is valid: it is the graph's version of "unconfoundedness given $S$". In a linear model, it means that the coefficient of $T$ in a regression on $T$ and $S$ estimates the effect.

Try it below. The graph generates the data, the true effect of $T$ on $Y$ is 1, and each estimate is a regression coefficient. Tap variables to adjust for them.

:::widget causal-dag
:::

## Good and bad controls

"Control for as much as possible" is a common instinct, and the lab shows why it fails. In the terms of Cinelli, Forney and Pearl's guide to good and bad controls:

- **Confounders are good controls.** Adjusting for $C$ blocks the backdoor path. So does adjusting for any variable that sits on that path.
- **Causes of the outcome alone are good controls.** $P$ is on no path from $T$, so adjusting for it causes no bias, and it soaks up variation in $Y$, which makes estimates more precise.
- **Mediators are bad controls** if you want the total effect. Adjusting for $M$ blocks part of the effect and leaves only the direct effect, 0.6 in the lab. (Separating direct from indirect effects is a legitimate goal, called *mediation analysis*, but it needs its own, stronger assumptions.)
- **Colliders and their descendants are bad controls.** Adjusting for $K$ opens the path $T \to K \leftarrow Y$. In the lab the estimate even turns negative. More generally, anything affected by the treatment (a *post-treatment* variable) is suspect.
- **Causes of the treatment alone are bad controls.** Adjusting for $Z$ causes no bias by itself, but it removes useful variation in $T$ and makes the estimate noisier. If an unmeasured confounder exists, it also makes the bias *larger*, a phenomenon called bias amplification. Turn on $U$ in the lab and toggle $Z$.
- **Pre-treatment doesn't mean safe.** In the **M-bias** graph, $T \leftarrow U_1 \to Z \leftarrow U_2 \to Y$ with $U_1$ and $U_2$ unmeasured, $Z$ happens before treatment but is a collider. Leaving it alone is correct, and adjusting for it opens a path. "Adjust for all pre-treatment variables" is a decent rule of thumb that can still fail.

A related trap is the **table 2 fallacy**. In a regression built to estimate $T$'s effect, the coefficients of the control variables are generally *not* causal effects of those variables, because each would need its own adjustment set. Reporting them all in one table as if they were invites misreading.

## The front door

What if the confounder is unmeasured, so no backdoor adjustment is possible? Sometimes there is another way in. The **front-door criterion** applies when $T$ affects $Y$ only through a measured mediator $M$, and the unmeasured confounder doesn't affect $M$ directly. Then you can estimate $T$'s effect on $M$ (no adjustment needed, since the only backdoor path runs through $Y$, a collider, which blocks it), and $M$'s effect on $Y$ (adjusting for $T$ blocks the backdoor), and chain them together. Pearl's classic illustration is smoking, tar deposits in the lungs and cancer, with an unmeasured genotype affecting both smoking and cancer. Real front-door settings are rare, but the idea shows how far a graph can stretch: the do-calculus, a complete set of rules for rewriting do-expressions, decides whether any effect is identifiable from a given graph.

## Where graphs come from

From knowledge, mostly. Writing the graph forces you to state your assumptions where others can criticise them, which is better than leaving them implicit in a list of controls. Some practical habits:

- Include every common cause of the treatment and the outcome you can think of, *including unmeasured ones*. Mark them as unmeasured and see whether the effect is still identifiable.
- Use a tool such as **dagitty**, a free web app, to list the valid adjustment sets for a graph and the independences it predicts. Check those predictions against the data. A failed check means the graph is wrong, but passing checks can't prove it right.
- When several plausible graphs disagree, report the estimate under each.

Learning graphs from data alone, called **causal discovery**, is possible only up to a point, and is covered in the causal machine learning lesson.

:::exercise
id: backdoor-adjust
title: d-separation and the backdoor criterion
--- prompt
Graphs are given as lists of `(parent, child)` edges between variable names. Write two functions in plain Python:

- `d_separated(edges, x, y, given)`: return `True` when `x` and `y` are d-separated by the set `given`. A reliable method: keep only `x`, `y`, the variables in `given` and all of their ancestors. *Moralise* what's left: link every pair of variables that share a child, then forget the arrows' directions. Delete the variables in `given`. `x` and `y` are d-separated exactly when no path connects them in what remains.
- `satisfies_backdoor(edges, t, y, given)`: return `True` when `given` satisfies the backdoor criterion for the effect of `t` on `y`. No variable in `given` may be a descendant of `t`, and `given` must d-separate `t` and `y` in the graph without `t`'s outgoing edges, which leaves only the backdoor paths.

The starter treats the graph as undirected, which handles chains and forks but not colliders.
--- starter
def d_separated(edges, x, y, given):
    given = set(given)
    neighbours = {}
    for a, b in edges:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    seen, stack = {x}, [x]
    while stack:
        node = stack.pop()
        if node == y:
            return False
        for nxt in neighbours.get(node, ()):
            if nxt not in seen and nxt not in given:
                seen.add(nxt)
                stack.append(nxt)
    return True


def satisfies_backdoor(edges, t, y, given):
    return d_separated(edges, t, y, given)
--- solution
def ancestors(edges, nodes):
    parents = {}
    for a, b in edges:
        parents.setdefault(b, set()).add(a)
    found, stack = set(nodes), list(nodes)
    while stack:
        node = stack.pop()
        for p in parents.get(node, ()):
            if p not in found:
                found.add(p)
                stack.append(p)
    return found


def descendants(edges, node):
    children = {}
    for a, b in edges:
        children.setdefault(a, set()).add(b)
    found, stack = set(), [node]
    while stack:
        current = stack.pop()
        for c in children.get(current, ()):
            if c not in found:
                found.add(c)
                stack.append(c)
    return found


def d_separated(edges, x, y, given):
    given = set(given)
    keep = ancestors(edges, {x, y} | given)
    neighbours = {v: set() for v in keep}
    parents = {}
    for a, b in edges:
        if a in keep and b in keep:
            neighbours[a].add(b)
            neighbours[b].add(a)
            parents.setdefault(b, []).append(a)
    for ps in parents.values():
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                neighbours[ps[i]].add(ps[j])
                neighbours[ps[j]].add(ps[i])
    seen, stack = {x}, [x]
    while stack:
        node = stack.pop()
        if node == y:
            return False
        for nxt in neighbours[node]:
            if nxt not in seen and nxt not in given:
                seen.add(nxt)
                stack.append(nxt)
    return True


def satisfies_backdoor(edges, t, y, given):
    given = set(given)
    if given & descendants(edges, t):
        return False
    backdoor_only = [(a, b) for a, b in edges if a != t]
    return d_separated(backdoor_only, t, y, given)
--- tests
chain = [("A", "B"), ("B", "C")]
fork = [("B", "A"), ("B", "C")]
collider = [("A", "B"), ("C", "B")]

assert not d_separated(chain, "A", "C", []), "In a chain A → B → C, A and C are connected through B"
assert d_separated(chain, "A", "C", ["B"]), "Conditioning on the middle of a chain blocks it"
assert not d_separated(fork, "A", "C", []), "In a fork A ← B → C, the common cause B connects A and C"
assert d_separated(fork, "A", "C", ["B"]), "Conditioning on a common cause blocks the fork"
assert d_separated(collider, "A", "C", []), "A collider A → B ← C blocks the path when you don't condition on it"
assert not d_separated(collider, "A", "C", ["B"]), "Conditioning on a collider opens the path"
assert not d_separated(collider + [("B", "D")], "A", "C", ["D"]), "Conditioning on a descendant of a collider opens the path too"

lab = [("Z", "T"), ("C", "T"), ("C", "Y"), ("P", "Y"), ("T", "Y"), ("T", "M"), ("M", "Y"), ("T", "K"), ("Y", "K")]
assert satisfies_backdoor(lab, "T", "Y", ["C"]), "In the lab's graph, {C} blocks the only backdoor path"
assert not satisfies_backdoor(lab, "T", "Y", []), "With nothing adjusted, the backdoor path through C is open"
assert not satisfies_backdoor(lab, "T", "Y", ["C", "M"]), "M is a descendant of T, so it can't be in a backdoor set"
assert not satisfies_backdoor(lab, "T", "Y", ["C", "K"]), "K is a descendant of T (and a collider), so it can't be in a backdoor set"
assert satisfies_backdoor(lab, "T", "Y", ["C", "P", "Z"]), "Adding P and Z to {C} keeps the set valid: they lie on no backdoor path"

m_bias = [("U1", "T"), ("U1", "Z"), ("U2", "Z"), ("U2", "Y"), ("T", "Y")]
assert satisfies_backdoor(m_bias, "T", "Y", []), "In the M-bias graph, the only backdoor path is blocked by the collider Z"
assert not satisfies_backdoor(m_bias, "T", "Y", ["Z"]), "Adjusting for the collider Z opens the path T ← U1 → Z ← U2 → Y"
assert satisfies_backdoor(m_bias, "T", "Y", ["Z", "U1"]), "If U1 were measured, adjusting for it as well would block the path again"
assert not d_separated(collider, "C", "A", ["B"]), "d-separation works the same in both directions"
assert not d_separated(collider + [("B", "B1"), ("B1", "B2")], "A", "C", ["B2"]), "A descendant two steps below the collider opens the path as well"
assert not satisfies_backdoor([("T", "M1"), ("M1", "M2"), ("T", "Y")], "T", "Y", ["M2"]), "M2 is two steps below T, so it's a descendant too"
--- hint
Write two helpers first: `ancestors(edges, nodes)` walks the arrows backwards from a set of nodes, and `descendants(edges, node)` walks them forwards. In the moralised graph, every edge becomes undirected, and every pair of parents of the same child gets an extra edge. Then search from `x` without stepping onto any variable in `given`.
:::

:::quiz
Q: Ice-cream sales and drownings rise and fall together. Which junction explains it?
+ A fork: hot weather causes both
- A chain: ice cream causes drowning
- A collider: drownings cause ice-cream sales
- No junction: the correlation must be a coincidence
E: Conditioning on the weather would remove the association.

Q: Among a selective college's students, test scores and sporting talent are negatively related, although they're unrelated in the population. Why?
+ Admission depends on both of the traits
- Talent causes low test scores, because training takes time away from study
- Test scores cause low talent, because strong students drop their sports
- The sample is too small
E: It's a collider, and studying only admitted students conditions on it. This is Berkson's paradox. Selection on a common effect manufactures correlation.

Q: Y = 2T + 3C + noise and T = C + noise, where C and the noise in T both have variance 1 and are independent. What coefficient does a regression of Y on T alone give?
= 3.5 ~ 0.05
E: cov(T, Y) = 2 var(T) + 3 cov(T, C) = 4 + 3 = 7, and var(T) = 2, so the coefficient is 3.5. Adjusting for C would recover the true effect of 2.

Q: Why shouldn't you adjust for a mediator when you want the total effect of a treatment?
+ It blocks the part that flows through the mediator
- It opens a backdoor path between treatment and outcome
- Mediators are always measured with more error than outcomes
- It makes the regression impossible to fit, as the two overlap
E: In the lab, adjusting for M moves the estimate from the total effect of 1 to the direct effect of 0.6.

Q: Z is measured before treatment, but it's a collider of two unmeasured causes, one of T and one of Y. What happens if you adjust for Z?
+ You open a non-causal path and introduce bias (M-bias)
- Nothing: pre-treatment variables are always safe
- The estimate becomes more precise with no change in bias
- You block the causal effect
E: Leaving Z alone keeps the path blocked at the collider.

Q: What does P(Y | do(T = t)) describe, as opposed to P(Y | T = t)?
+ The outcome if everyone were set to T = t by an intervention
- The same quantity, written differently to show that the data comes from an experiment
- The outcome after conditioning on every confounder at once
- The probability that T causes Y
E: The arrows into T are removed. P(Y | T = t) describes only those who happen to have T = t. Causal effects are about interventions, and identification rewrites them in terms of observable conditional probabilities.
:::
