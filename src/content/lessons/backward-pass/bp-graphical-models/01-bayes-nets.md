---
id: bayes-nets
title: Bayesian Networks
summary: Joint distributions over many variables, made small by a graph. Factorising along parents, reading conditional independence from the graph with d-separation, explaining away, Markov blankets, inference by enumeration, learning parameters and structure from data, Markov equivalence, and where directed models live in modern ML.
minutes: 28
xp: 130
tags: graphical models, bayesian networks, d-separation, conditional independence, structure learning
added: 0.5.0
---

A joint distribution over 30 binary variables needs over a billion numbers to write down. Yet real systems with that many variables are usually structured: each variable depends directly on only a few others. **Probabilistic graphical models** turn that structure into a graph, and the graph tells you both how to store the distribution compactly and which variables are independent. This module covers directed models, undirected models, inference, latent-variable learning and the information theory underneath them all.

## Factorising along a graph

The chain rule writes any joint distribution as $p(x_1, \dots, x_n) = \prod_i p(x_i \mid x_1, \dots, x_{i-1})$, which is no saving at all. A **Bayesian network** is a directed acyclic graph that asserts each variable depends only on its **parents**:

$$p(x_1, \dots, x_n) = \prod_i p\big(x_i \mid \mathrm{pa}(x_i)\big)$$

Each factor is a **conditional probability table** (CPT). A running example from ML operations, with five binary variables:
- a **B**ug in the data pipeline and a **M**odel change both make a **D**rop in the monitored metric more likely;
- a drop usually fires an **A**lert;
- a model change also tends to raise **L**atency.

The graph is $B \to D \leftarrow M$, $D \to A$ and $M \to L$. A full table over five binary variables has $2^5 - 1 = 31$ free numbers. The network needs one each for $B$ and $M$, four for $D$ (one per combination of its parents), and two each for $A$ and $L$: 10 in all. With more variables the saving grows exponentially.

## Reading independence from the graph

Every path between two variables is built from three kinds of junction:
- **Chain** $X \to Z \to Y$: observing $Z$ blocks the path. Information flows through $Z$, so once you know $Z$, $X$ tells you nothing more about $Y$.
- **Fork** $X \leftarrow Z \to Y$: observing the common cause $Z$ blocks it.
- **Collider** $X \to Z \leftarrow Y$: the reverse. The path is blocked *unless* $Z$, or one of $Z$'s descendants, is observed.

Colliders produce **explaining away**. A pipeline bug and a model change are independent. But once an alert fires, they compete to explain it: learning that a model change happened makes a bug *less* likely, and learning that none happened makes a bug more likely.

Two variables $X$ and $Y$ are **d-separated** by a set $Z$ when every path between them is blocked, and then $X \perp Y \mid Z$ in every distribution that factorises over the graph. A clean way to test it, due to Lauritzen:
1. Keep only $X$, $Y$, $Z$ and their ancestors.
2. **Moralise**: connect every pair of parents that share a child, then drop the arrows.
3. Delete $Z$. If $X$ and $Y$ are now disconnected, they're d-separated.

A variable's **Markov blanket** is its parents, its children, and its children's other parents. Given its blanket, a variable is independent of everything else. Gibbs sampling exploits this: to resample one variable, you need only its blanket.

Try it on the alerting network. Say that the alert fired, then that the model changed, and watch the chance of a bug rise and fall.

:::widget bayes-net
:::

## Inference by enumeration

To answer a query such as $P(B = 1 \mid A = 1)$, sum the joint over the unobserved variables and normalise:

$$P(B \mid A = 1) \propto \sum_{m, d, l} p(B, m, d, A = 1, l)$$

This works for any query, but the sum has exponentially many terms in the number of hidden variables. Exact inference in general Bayesian networks is NP-hard. The inference lesson shows how to exploit the graph to do much better when it is sparse or tree-shaped.

## Learning from data

- **Parameters.** With complete data, the log-likelihood splits into one term per CPT, and each is maximised by counting: $\hat p(x_i = k \mid \text{pa} = j) = N_{ijk} / N_{ij}$. A Dirichlet prior adds pseudo-counts, which is Laplace smoothing, and keeps rare parent combinations from getting probabilities of exactly 0 or 1.
- **Structure.** *Score-based* methods search over graphs to maximise a score such as BIC, the log-likelihood minus $\tfrac{k}{2}\ln n$ for $k$ parameters. Finding the best graph is NP-hard (Chickering, 1996), so the search is greedy. *Constraint-based* methods such as the PC algorithm test conditional independences in the data, then orient the edges that form colliders.
- **Markov equivalence.** The chains $A \to B \to C$ and $A \leftarrow B \leftarrow C$ and the fork $A \leftarrow B \to C$ imply exactly the same independences, so observational data can't tell them apart. The collider $A \to B \leftarrow C$ is different, and identifiable. Data alone determines only the equivalence class. Deciding which arrows are *causal* needs interventions or assumptions, the subject of the causal inference module in the Attention Heads track.

## Directed models in modern ML

Directed models are everywhere once you look:
- **Naive Bayes** is a network with the class as the only parent of every feature.
- **Hidden Markov models**, in the fourth lesson, are chains of hidden states, each emitting an observation.
- **Variational autoencoders** are the network $z \to x$ with a neural network as the conditional distribution.
- **Autoregressive language models** are the fully connected network $p(x_t \mid x_{<t})$. They make no independence assumptions at all, and get their compactness from sharing parameters across positions instead.
- **Topic models** such as latent Dirichlet allocation (Blei and others, 2003) explain documents with latent topics.
- **Probabilistic programming** languages such as Stan, Pyro and NumPyro let you write a generative story as code and run inference on it automatically.

:::exercise
id: bayes-net
title: The alerting network
--- prompt
Variables are binary. A network is a dict `parents` mapping each variable to the list of its parents, and a dict `cpt` mapping each variable to a dict from tuples of parent values to $P(\text{variable} = 1 \mid \text{parents})$. Implement:

- `joint(assignment, parents, cpt)` returns the probability of a full assignment, a dict from every variable to 0 or 1.
- `query(var, evidence, parents, cpt)` returns $P(\text{var} = 1 \mid \text{evidence})$ by enumerating every full assignment consistent with the evidence.
- `num_params(parents)` returns the number of free parameters, $\sum_v 2^{|\mathrm{pa}(v)|}$ for binary variables.
- `d_separated(parents, x, y, given)` uses the moralised ancestral graph test from the lesson.
- `markov_blanket(parents, v)` returns the set of parents, children and children's other parents of `v`.
--- starter
import itertools

PARENTS = {"B": [], "M": [], "D": ["B", "M"], "A": ["D"], "L": ["M"]}
CPT = {
    "B": {(): 0.05},
    "M": {(): 0.2},
    "D": {(0, 0): 0.02, (0, 1): 0.3, (1, 0): 0.8, (1, 1): 0.9},
    "A": {(0,): 0.05, (1,): 0.95},
    "L": {(0,): 0.1, (1,): 0.6},
}

def joint(assignment, parents, cpt):
    return 1.0

def query(var, evidence, parents, cpt):
    return cpt[var].get((), 0.5)

def num_params(parents):
    return 2 ** len(parents) - 1

def d_separated(parents, x, y, given):
    return True

def markov_blanket(parents, v):
    return set(parents[v])
--- solution
import itertools

PARENTS = {"B": [], "M": [], "D": ["B", "M"], "A": ["D"], "L": ["M"]}
CPT = {
    "B": {(): 0.05},
    "M": {(): 0.2},
    "D": {(0, 0): 0.02, (0, 1): 0.3, (1, 0): 0.8, (1, 1): 0.9},
    "A": {(0,): 0.05, (1,): 0.95},
    "L": {(0,): 0.1, (1,): 0.6},
}

def joint(assignment, parents, cpt):
    p = 1.0
    for v, ps in parents.items():
        p1 = cpt[v][tuple(assignment[q] for q in ps)]
        p *= p1 if assignment[v] == 1 else 1 - p1
    return p

def query(var, evidence, parents, cpt):
    names = list(parents)
    num = den = 0.0
    for values in itertools.product([0, 1], repeat=len(names)):
        a = dict(zip(names, values))
        if any(a[k] != val for k, val in evidence.items()):
            continue
        p = joint(a, parents, cpt)
        den += p
        if a[var] == 1:
            num += p
    return num / den

def num_params(parents):
    return sum(2 ** len(ps) for ps in parents.values())

def _ancestors(parents, nodes):
    found, stack = set(nodes), list(nodes)
    while stack:
        for p in parents[stack.pop()]:
            if p not in found:
                found.add(p)
                stack.append(p)
    return found

def d_separated(parents, x, y, given):
    keep = _ancestors(parents, {x, y} | set(given))
    adj = {v: set() for v in keep}
    for v in keep:
        ps = parents[v]
        for p in ps:
            adj[v].add(p)
            adj[p].add(v)
        for p, q in itertools.combinations(ps, 2):
            adj[p].add(q)
            adj[q].add(p)
    seen, stack = {x}, [x]
    while stack:
        for w in adj[stack.pop()]:
            if w in given or w in seen:
                continue
            if w == y:
                return False
            seen.add(w)
            stack.append(w)
    return True

def markov_blanket(parents, v):
    children = [c for c, ps in parents.items() if v in ps]
    blanket = set(parents[v]) | set(children)
    for c in children:
        blanket |= set(parents[c])
    blanket.discard(v)
    return blanket
--- tests
import itertools
total = sum(joint(dict(zip("BMDAL", vals)), PARENTS, CPT) for vals in itertools.product([0, 1], repeat=5))
assert abs(total - 1) < 1e-12, "The joint sums to 1 over all 32 assignments"
assert abs(joint({"B": 1, "M": 0, "D": 1, "A": 1, "L": 0}, PARENTS, CPT) - 0.05 * 0.8 * 0.8 * 0.95 * 0.9) < 1e-12, "Multiply one CPT entry per variable"
assert abs(query("B", {}, PARENTS, CPT) - 0.05) < 1e-12, "With no evidence, the prior"
p_alert = query("B", {"A": 1}, PARENTS, CPT)
p_alert_model = query("B", {"A": 1, "M": 1}, PARENTS, CPT)
p_alert_nomodel = query("B", {"A": 1, "M": 0}, PARENTS, CPT)
assert p_alert > 0.05, f"An alert raises the chance of a pipeline bug to {p_alert:.3f}"
assert p_alert_model < p_alert < p_alert_nomodel, f"Explaining away: {p_alert_model:.3f} if the model changed, {p_alert_nomodel:.3f} if it didn't"
assert abs(query("B", {"M": 1}, PARENTS, CPT) - 0.05) < 1e-12, "Without the alert, B and M are independent"
assert abs(query("B", {"A": 1, "L": 1}, PARENTS, CPT) - p_alert) > 0.01, "High latency hints at a model change, which explains the alert away"
assert num_params(PARENTS) == 10, "1 + 1 + 4 + 2 + 2, against 31 for the full table"
assert d_separated(PARENTS, "B", "M", set()) and not d_separated(PARENTS, "B", "M", {"D"}), "A collider blocks until it is observed"
assert not d_separated(PARENTS, "B", "M", {"A"}), "Observing a descendant of the collider opens it too"
assert d_separated(PARENTS, "A", "L", {"M"}) and not d_separated(PARENTS, "A", "L", set()), "The fork at M connects A and L, until M is observed"
assert d_separated(PARENTS, "B", "L", set()) and not d_separated(PARENTS, "B", "L", {"D"}), "B and L are independent, until the collider D is observed"
assert markov_blanket(PARENTS, "D") == {"B", "M", "A"} and markov_blanket(PARENTS, "M") == {"D", "L", "B"}, "Parents, children and the children's other parents"
assert not d_separated(PARENTS, "M", "B", {"D"}), "d-separation works the same in both directions"
chain = {"in1": [], "in2": [], "mid": ["in1", "in2"], "mid2": ["mid"], "end": ["mid2"]}
assert not d_separated(chain, "in1", "in2", {"end"}) and not d_separated(chain, "in1", "end", set()), "It should also work for longer names and longer paths"
--- hint
In `query`, loop over `itertools.product([0, 1], repeat=len(names))`, skip assignments that contradict the evidence, and accumulate the joint probability both overall and where `var` is 1. For d-separation, every parent of a kept node is itself an ancestor, so it's in the kept set.
:::

:::quiz
Q: A Bayesian network has 10 binary variables, and none has more than 2 parents. What is the most free parameters it can need?
= 35
E: A variable with 2 parents needs 2² = 4 numbers. But the graph has no cycles, so some variable comes first and has no parents (1 number), and the next has at most one (2 numbers). The other eight need up to 4 each: 1 + 2 + 32 = 35, against 2¹⁰ − 1 = 1,023 for the full table.

Q: Rain and a sprinkler both make the grass wet, and are independent. You observe wet grass and then learn it rained. What happens to the probability that the sprinkler was on?
+ It goes down: the rain explains the wet grass away
- It goes up
- It stays the same, because rain and the sprinkler are independent
E: Conditioning on a common effect, a collider, makes independent causes dependent.

Q: In the graph X → Z → Y, which statement holds for every distribution that factorises over it?
+ X and Y are independent given Z
- X and Y are independent
- X and Z are independent given Y
E: Observing the middle of a chain blocks the path.

Q: Why can't observational data distinguish A → B → C from A ← B → C?
+ They imply the same conditional independences
- Because real datasets are always too small to tell them apart
- Because B is never observed, so its arrows can't be seen
E: The two graphs are Markov equivalent. Only colliders, A → B ← C, change the independence structure. Distinguishing the others needs interventions or assumptions.

Q: What is a variable's Markov blanket in a Bayesian network?
+ Its parents, its children and its children's other parents
- Its parents only
- All of its ancestors, back to the variables that have no parents
E: Given its blanket, a variable is independent of all the others, which is what Gibbs sampling needs.
:::
