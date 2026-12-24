---
id: literature-review
title: Finding and Mapping the Literature
summary: How to find out what's already known, and keep up once you have. Where to search and the blind spots of each source, snowballing through references and citations, systematic reviews, citation graphs with PageRank, co-citation and coupling, literature matrices, AI search assistants and invented references, and writing a related-work section.
minutes: 28
xp: 130
tags: research, literature review, citation graphs, pagerank, related work
added: 0.5.0
---

A week in the lab can save an afternoon in the library, as the old joke goes. A good literature search stops you reinventing something, shows you where the frontier is, and lets you say precisely how your work differs. It can't replace thinking, though, and reading everything is impossible: thousands of new machine learning papers appear every month. This lesson is about searching efficiently and reading selectively.

## Where to look

- **arXiv** is where most machine learning papers appear first, as preprints before or alongside peer review. Categories such as cs.LG, cs.CL, cs.CV and stat.ML each have a daily listing. A preprint may not have been reviewed, and papers get revised, so cite the version you read.
- **Google Scholar** and **Semantic Scholar** index papers with citation links. Google Scholar has the widest coverage; Semantic Scholar has a free API that's handy for building citation graphs.
- **OpenReview** hosts submissions, reviews and discussions for ICLR, NeurIPS and many workshops. Reading the reviews of a paper, where they're public, is one of the fastest ways to learn what experts see as its weaknesses.
- **Proceedings**: PMLR for ICML, AISTATS and COLT, the NeurIPS proceedings, the free ACL Anthology for all ACL venues, and the CVF open-access site for computer vision.
- **Hugging Face Papers** collects trending preprints with links to models, datasets and code. It took over the traffic of **Papers with Code**, which shut down in July 2025, taking its results leaderboards with it.

That shutdown is a useful reminder: tools come and go. Keep your own **reference library** in Zotero, a BibTeX file or anything you'll actually maintain, with a few lines of notes on each paper.

## Snowballing

Keyword search misses papers that use different words for the same idea, and machine learning invents new words constantly. **Snowballing** follows links instead:

- **Backward snowballing** reads a key paper's references to find what it builds on.
- **Forward snowballing** finds the papers that cite it, to see what came next. Google Scholar's "Cited by" links and Semantic Scholar's citation lists do this.

Start from a few **seed papers**, recent surveys being ideal, and repeat for two or three rounds, screening by title and abstract. The papers everyone cites are the core of the area; the recent papers citing them are the frontier. Stop when new rounds mostly return papers you've already seen.

## Systematic reviews

When completeness matters, as for a survey paper or a claim that "no prior work does X", make the search **systematic**. Fix the databases, search strings and date range in advance; write explicit inclusion and exclusion criteria; record how many papers each step kept; and where possible have two people screen independently. The approach comes from medicine, where reporting guidelines such as PRISMA set out each step. Few machine learning papers need the full apparatus, but writing down what you searched makes claims about prior work defensible.

## Citation graphs

Papers and their references form a directed **citation graph**, and simple graph measures help you find what matters. The simplest is a paper's **citation count**, its number of incoming links. It's biased towards older papers and larger subfields, so compare papers of similar age.

**PageRank**, first designed to rank web pages, counts a citation from an influential paper for more than one from an obscure paper. Imagine a reader who repeatedly follows a random reference from the paper they're reading, and now and then jumps to a random paper instead. With a damping factor $d$, usually 0.85, and $N$ papers, the share of time the reader spends on paper $p$ satisfies

$$\mathrm{PR}(p) = \frac{1-d}{N} + d\sum_{q \to p}\frac{\mathrm{PR}(q)}{\mathrm{out}(q)}$$

where the sum runs over the papers $q$ that cite $p$, and $\mathrm{out}(q)$ is the number of references in $q$. A paper with no references inside the graph spreads its share evenly over all papers. In a citation graph PageRank flows backwards in time, so foundational papers collect it.

Two measures find papers that are related even when neither cites the other:

- **Co-citation** counts the papers that cite both $a$ and $b$. Papers often cited together are usually about related things.
- **Bibliographic coupling** counts the references $a$ and $b$ share. It works from the day a paper appears, before anyone has cited it, so it's how you find new papers similar to one you're reading.

Tools that draw maps of "connected papers" are built on measures like these.

## Reading at scale

You can't read everything closely, and you shouldn't try. Triage in passes: titles, then abstracts and figures, then a full read of the few that matter, using the three-pass method from Reading and Implementing Papers. Keep a **literature matrix**: one row per paper, with columns for the problem, method, data, metrics, main result, limitations and your own notes. A matrix reveals patterns that are invisible in a pile of PDFs. Perhaps every paper evaluates on the same two datasets, nobody reports variance, or two camps use incompatible definitions. Patterns like these are often research questions.

## AI research assistants

Language-model tools that search, summarise and answer questions about the literature can save hours, and "deep research" agents can draft an overview of an area in minutes. Use them for discovery, never as the source of a citation. They can miss key work, misdescribe results and invent references that look plausible: real authors, a believable title, and a paper that doesn't exist. Venues take this seriously. ICLR 2026 treated hallucinated references as a breach of its code of ethics and desk-rejected papers containing them. Open every paper you cite and check that it says what you say it says.

## Writing related work

The related-work section shows reviewers you know the area and shows readers where your contribution fits.

- **Organise by idea, not by paper.** "Methods that reduce the memory cost of attention fall into three groups" beats a list of one-sentence summaries.
- **Say how you differ** from each group: a different assumption, setting, scale or result. That sentence is the point of the section.
- **Be generous and accurate.** Cite the original source of an idea, not just the popular follow-up, and describe others' work in terms its authors would recognise. Your reviewers are often the authors you're describing.
- **Acknowledge concurrent work** that appeared while you were working, briefly and fairly.
- **Don't pad.** Citing every loosely related paper hides the relationships that matter.

:::exercise
id: citation-graph
title: Map a citation graph
--- prompt
A citation graph is a dict mapping each paper to the list of papers it cites. Every cited paper is also a key. Implement:

- `cited_by(graph)`: the reverse graph, mapping every paper to the sorted list of papers that cite it.
- `snowball(graph, seeds, depth, direction="backward")`: the sorted list of papers reachable from `seeds` in at most `depth` steps, following references (`"backward"`) or citations (`"forward"`). Don't include the seeds themselves.
- `pagerank(graph, d=0.85, iters=100)`: a dict of PageRank scores. Start from equal scores of $1/N$ and repeat the update from the lesson `iters` times. A paper with no references spreads its score evenly over all $N$ papers.
- `co_citation(graph, a, b)`: the number of papers that cite both `a` and `b`.
- `coupling(graph, a, b)`: the number of references `a` and `b` share.
- `most_similar(graph, paper, k=3)`: the `k` other papers with the highest co-citation plus coupling with `paper`, highest first, breaking ties alphabetically.
--- starter
import numpy as np

def cited_by(graph):
    return {p: [] for p in graph}

def snowball(graph, seeds, depth, direction="backward"):
    return sorted(set(r for s in seeds for r in graph[s]))

def pagerank(graph, d=0.85, iters=100):
    return {p: 1 / len(graph) for p in graph}

def co_citation(graph, a, b):
    return 0

def coupling(graph, a, b):
    return 0

def most_similar(graph, paper, k=3):
    return sorted(p for p in graph if p != paper)[:k]
--- solution
import numpy as np

def cited_by(graph):
    rev = {p: [] for p in graph}
    for p, refs in graph.items():
        for r in refs:
            rev[r].append(p)
    return {p: sorted(v) for p, v in rev.items()}

def snowball(graph, seeds, depth, direction="backward"):
    links = graph if direction == "backward" else cited_by(graph)
    seen, frontier = set(seeds), set(seeds)
    for _ in range(depth):
        frontier = {q for p in frontier for q in links[p]} - seen
        seen |= frontier
    return sorted(seen - set(seeds))

def pagerank(graph, d=0.85, iters=100):
    papers = list(graph)
    n = len(papers)
    pr = {p: 1 / n for p in papers}
    for _ in range(iters):
        dangling = sum(pr[p] for p in papers if not graph[p])
        new = {p: (1 - d) / n + d * dangling / n for p in papers}
        for p in papers:
            for r in graph[p]:
                new[r] += d * pr[p] / len(graph[p])
        pr = new
    return pr

def co_citation(graph, a, b):
    return sum(1 for refs in graph.values() if a in refs and b in refs)

def coupling(graph, a, b):
    return len(set(graph[a]) & set(graph[b]))

def most_similar(graph, paper, k=3):
    others = [p for p in graph if p != paper]
    score = lambda p: co_citation(graph, paper, p) + coupling(graph, paper, p)
    return sorted(others, key=lambda p: (-score(p), p))[:k]
--- tests
import numpy as np
g = {"lstm": [], "resnet": [], "seq2seq": ["lstm"], "attention": ["seq2seq", "lstm"],
     "transformer": ["attention", "seq2seq", "resnet", "lstm"], "bert": ["transformer", "attention"],
     "gpt2": ["transformer", "bert"], "t5": ["transformer", "bert", "gpt2"],
     "vit": ["transformer", "resnet", "bert"], "clip": ["transformer", "vit", "gpt2", "resnet"]}
rev = cited_by(g)
assert rev["transformer"] == ["bert", "clip", "gpt2", "t5", "vit"] and rev["clip"] == [], "Five papers cite the transformer; nothing cites the newest paper"
assert snowball(g, ["clip"], 1) == ["gpt2", "resnet", "transformer", "vit"], "One backward step: the references of clip"
assert snowball(g, ["clip"], 2) == ["attention", "bert", "gpt2", "lstm", "resnet", "seq2seq", "transformer", "vit"], "Two steps reach almost everything clip builds on"
assert snowball(g, ["lstm"], 1, "forward") == ["attention", "seq2seq", "transformer"], "Forward snowballing finds the papers citing lstm"
assert snowball(g, ["attention"], 2, "forward") == ["bert", "clip", "gpt2", "t5", "transformer", "vit"], "Two forward steps from attention"
pr = pagerank(g)
assert abs(sum(pr.values()) - 1) < 1e-9, "PageRank scores sum to 1"
papers = sorted(g)
idx = {p: i for i, p in enumerate(papers)}
M = np.zeros((len(g), len(g)))
for p in papers:
    for r in g[p]:
        M[idx[r], idx[p]] += 1 / len(g[p])
    if not g[p]:
        M[:, idx[p]] = 1 / len(g)
exact = np.linalg.solve(np.eye(len(g)) - 0.85 * M, np.full(len(g), 0.15 / len(g)))
assert all(abs(pr[p] - exact[idx[p]]) < 1e-9 for p in papers), "Should match the exact solution of the PageRank equations"
assert pr["lstm"] > pr["transformer"] > pr["vit"] > pr["clip"], "PageRank flows back in time: the oldest root collects the most"
assert abs(pr["clip"] - pr["t5"]) < 1e-12, "Papers nobody cites get only the baseline share"
assert co_citation(g, "transformer", "resnet") == 2 and co_citation(g, "transformer", "bert") == 3, "vit and clip cite transformer and resnet together"
assert coupling(g, "vit", "clip") == 2 and coupling(g, "bert", "gpt2") == 1, "vit and clip share two references"
assert most_similar(g, "vit", 3) == ["gpt2", "clip", "t5"], "gpt2 is co-cited with vit once and shares two references"
assert most_similar(g, "lstm", 2) == ["seq2seq", "attention"], "Ties are broken alphabetically"
--- hint
For snowballing, keep a set of papers seen so far and a frontier: at each step, the new frontier is every link out of the current frontier that hasn't been seen. For PageRank, start each round with (1 − d)/N plus d × (total score of papers with no references)/N for every paper, then add d × score/out-degree along each reference.
:::

:::quiz
Q: What does forward snowballing from a paper find?
+ The later papers that cite it
- The earlier papers it cites
- Papers with similar titles
E: Backward snowballing follows references; forward snowballing follows citations.

Q: Why is bibliographic coupling useful for brand-new papers?
+ It works before anyone has cited the paper
- New papers have more references, which all count towards their score
- It ignores the paper's own references
E: It compares papers' reference lists. Co-citation needs later papers citing both; shared references are available immediately.

Q: In a citation graph, why do old foundational papers tend to collect the most PageRank?
+ Score flows along citations, back in time
- PageRank adds a bonus for each year of a paper's age
- Old papers have longer reference lists than new ones
E: Every newer paper passes some of its score to what it cites, and the oldest papers sit at the end of many chains.

Q: An AI research assistant gives you a perfect-sounding reference for your claim. What should you do before citing it?
+ Find and read the paper to check it exists and says what you claim
- Cite it, since the assistant searched the literature
- Cite it with a note that an AI found it
E: Language models can invent plausible references, and venues such as ICLR 2026 desk-rejected papers containing them.

Q: How should a related-work section usually be organised?
+ By idea, with a sentence on how your work differs from each group
- Chronologically, one paragraph per paper
- By citation count, most cited first
E: Grouping by idea shows the structure of the field and where your contribution fits.
:::
