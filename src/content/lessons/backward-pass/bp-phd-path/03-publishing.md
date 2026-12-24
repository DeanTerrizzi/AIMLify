---
id: publishing
title: Publishing and Building a Record
summary: How publishing works in machine learning, and how to build a record that means something. The main venues, the submission cycle, rolling review and preprint rules, authorship norms, citation metrics and their flaws, a publication strategy, and the arithmetic of resubmission.
minutes: 26
xp: 120
tags: phd, publishing, conferences, h-index, authorship
added: 0.5.0
---

In most sciences, journals are where careers are made. Machine learning is different: its most prestigious venues are conferences with fixed deadlines and a few months between submission and decision. Knowing how the system works, and how its measures can mislead, helps you spend your effort where it counts.

## The venues

- **General machine learning**: NeurIPS, ICML and ICLR are the big three. AISTATS and UAI lean towards statistics and probabilistic methods.
- **Theory**: COLT and ALT.
- **Computer vision**: CVPR, ICCV and ECCV.
- **Language**: ACL, EMNLP, NAACL and other ACL conferences, reviewed through **ACL Rolling Review**.
- **Robotics**: CoRL and RSS. **Data mining**: KDD. **AI in general**: AAAI and IJCAI.
- **Journals**: JMLR, TMLR and IEEE TPAMI, plus general science journals such as *Nature* and *Science* for work with broad impact.
- **Workshops** at the big conferences: smaller, faster and often **non-archival**, meaning the paper can still go to a main conference later. They're good for early ideas and feedback.

Each subfield has its own hierarchy, and a paper at a strong specialist venue can count for more than one at a general venue in a field where it doesn't fit.

## The cycle

Main conferences take submissions once a year, at fixed deadlines spread across the year, and decide about three to four months later, after review, rebuttal and discussion. A rejected paper is usually revised using the reviews and sent to the next suitable deadline, so a paper can take two or three cycles. **ACL Rolling Review** decouples review from conferences: you submit to one of several review cycles a year, receive reviews and a meta-review, and then "commit" the reviewed paper to a conference.

Rules to know:

- **Dual submission**: a paper can't be under review at two archival venues at once. Posting on arXiv doesn't count as publication for this purpose at most venues.
- **Preprints**: most machine learning venues allow posting on arXiv during review. The ACL conferences used to forbid it during an anonymity period; they dropped that rule from early 2024.
- **Page limits and formatting** are enforced, and breaking them gets a paper desk-rejected without review.

## Authorship

In machine learning, the **first author** usually did most of the work, and the **last author** is usually the senior researcher who supervised it. Authors in between are ordered roughly by contribution. **Equal contribution** marks are common for joint first authors. Very large projects list authors alphabetically or by team, with a contribution statement, and in theoretical computer science alphabetical order is the norm.

Discuss authorship at the start of a project and again whenever roles change. Many venues and journals now ask for **contribution statements**, and taxonomies such as CRediT name the roles: conceptualisation, methodology, software, experiments, writing and so on. Everyone listed must have contributed substantially and must agree with the paper; giving authorship as a favour, or leaving out someone who did real work, are both breaches of research ethics.

## Metrics and their flaws

Researchers are often summarised by numbers on their Google Scholar profiles:

- **Citations**: the total number of times their papers have been cited.
- The **h-index** (Hirsch, 2005): the largest $h$ such that $h$ of their papers have at least $h$ citations each.
- The **g-index** (Egghe, 2006): the largest $g$ such that their $g$ most cited papers have at least $g^2$ citations between them. It rewards a few very highly cited papers more than the h-index does.
- The **i10-index**: the number of papers with at least 10 citations.

All of them are biased. They grow with career length, so they favour senior researchers; they're far higher in large, fast-moving fields such as machine learning than in mathematics; papers with huge author lists count fully for every author; and self-citation and citation rings inflate them. **Goodhart's law** applies: once a number becomes a target, it stops measuring what it measured. The **San Francisco Declaration on Research Assessment** (DORA, 2012) asks institutions to judge research on its own merits rather than on where it was published, and many universities and funders have signed it. Hiring committees in research mostly read your best papers and your letters.

## A publication strategy

- **Quality and coherence over count.** A few strong papers that tell a coherent research story beat a long list of incremental ones. The goal by the end of a PhD is to be known for something.
- **First-author papers matter most** early in a career, because they show you can lead research. Collaborations add breadth and skills.
- **Don't slice one result into several papers.** Reviewers notice, and so do readers.
- **Use workshops** to get early feedback without spending a main-conference submission.
- **Release code and data** with the paper. Usable code is one of the strongest drivers of a paper's influence.
- **Tell people about your work**: talks, posters, a short thread, a blog post. Good work that nobody hears about has little effect.

## The arithmetic of resubmission

Because review is noisy, as Peer Review from Both Sides showed, a good paper may need several attempts. If each attempt is accepted with probability $p_i$, independently, the chance of acceptance within $k$ attempts is

$$P(\text{accepted within } k) = 1 - \prod_{i=1}^{k}(1 - p_i)$$

At a constant $p = 0.25$, that's 44% within two attempts and 58% within three, and the expected number of submissions is $1/p = 4$. In reality each revision should raise $p$, because the reviews show what was unclear or missing, and you can choose a better-suited venue. Plan for resubmission from the start: keep the experiments reproducible, track reviewers' comments, and don't let one rejection decide whether the work was worthwhile.

:::exercise
id: publishing-metrics
title: Metrics and resubmissions
--- prompt
Implement:

- `h_index(citations)`: the largest $h$ such that $h$ papers have at least $h$ citations each.
- `g_index(citations)`: the largest $g$, at most the number of papers, such that the $g$ most cited papers have at least $g^2$ citations in total.
- `i10_index(citations)`: the number of papers with at least 10 citations.
- `acceptance_curve(ps)`: `ps[i]` is the probability that attempt `i + 1` is accepted. Return a list whose entry `k` is the probability of acceptance within `k + 1` attempts.
- `expected_submissions(ps)`: the expected number of submissions made, stopping at the first acceptance or after the last attempt in `ps`. The paper is submitted for attempt $k$ only if attempts $1$ to $k-1$ were all rejected.
--- starter
def h_index(citations):
    return len(citations)

def g_index(citations):
    return h_index(citations)

def i10_index(citations):
    return sum(1 for c in citations if c > 10)

def acceptance_curve(ps):
    return [sum(ps[:k + 1]) for k in range(len(ps))]

def expected_submissions(ps):
    return float(len(ps))
--- solution
def h_index(citations):
    ranked = sorted(citations, reverse=True)
    return sum(1 for i, c in enumerate(ranked) if c >= i + 1)

def g_index(citations):
    ranked = sorted(citations, reverse=True)
    total, g = 0, 0
    for i, c in enumerate(ranked):
        total += c
        if total >= (i + 1) ** 2:
            g = i + 1
    return g

def i10_index(citations):
    return sum(1 for c in citations if c >= 10)

def acceptance_curve(ps):
    curve, none = [], 1.0
    for p in ps:
        none *= 1 - p
        curve.append(1 - none)
    return curve

def expected_submissions(ps):
    total, reach = 0.0, 1.0
    for p in ps:
        total += reach
        reach *= 1 - p
    return total
--- tests
assert h_index([10, 8, 5, 4, 3]) == 4 and h_index([25, 8, 5, 3, 3]) == 3, "Four papers with at least 4 citations; then three with at least 3"
assert h_index([]) == 0 and h_index([100]) == 1 and h_index([3, 3, 3]) == 3, "One paper caps the h-index at 1, however cited"
assert h_index([5, 3, 8, 10, 4]) == 4, "Order shouldn't matter"
assert g_index([10, 8, 5, 4, 3]) == 5 and g_index([25, 8, 5, 3, 3]) == 5, "Top 5 papers have 30 and 44 citations, at least 25"
assert g_index([1, 1, 1, 1]) == 1 and g_index([0, 0]) == 0 and g_index([100]) == 1, "g is capped at the number of papers"
assert g_index([25, 8, 5, 3, 3]) > h_index([25, 8, 5, 3, 3]), "One highly cited paper lifts the g-index but not the h-index"
assert i10_index([10, 9, 50, 11]) == 3, "At least 10 citations counts"
curve = acceptance_curve([0.25, 0.25, 0.25])
assert all(abs(a - b) < 1e-12 for a, b in zip(curve, [0.25, 0.4375, 0.578125])), "1 − 0.75^k"
improving = acceptance_curve([0.25, 0.35, 0.45])
assert improving[2] > curve[2] and abs(improving[2] - 0.731875) < 1e-9, "Revising after each review raises the odds"
assert abs(expected_submissions([0.25] * 200) - 4) < 1e-9, "A geometric distribution: 1/p submissions on average"
assert abs(expected_submissions([0.25, 0.35, 0.45]) - 2.2375) < 1e-12, "1 + 0.75 + 0.75 × 0.65"
assert expected_submissions([1.0, 0.5]) == 1.0 and expected_submissions([]) == 0.0, "A certain acceptance stops after one submission"
assert h_index([1, 2, 3, 10, 10, 10]) == 3 and g_index([0, 0, 5, 0]) == 2, "Rank the papers by citations first, whatever order they come in"
--- hint
Sort the citations in descending order: for the h-index, count positions i (from 1) with at least i citations; for the g-index, track the running total and the last g with total ≥ g². For expected submissions, sum the probability of reaching each attempt: 1, then (1 − p₁), then (1 − p₁)(1 − p₂), and so on.
:::

:::quiz
Q: A researcher's papers have 12, 9, 7, 3 and 1 citations. What is their h-index?
= 3
E: Three papers have at least 3 citations, but not four with at least 4.

Q: What does "non-archival" mean for a workshop paper?
+ The work can still be published at a main conference
- It isn't peer-reviewed, so reviewers never see the paper
- It can't be posted on arXiv
E: It doesn't count as a formal publication. Non-archival workshops are for early feedback without using up the paper.

Q: In machine learning papers, who is usually the last author?
+ The senior researcher who supervised the work
- The person who contributed least
- The author added last alphabetically
E: First authors lead the work; last authors usually supervise it. Theoretical computer science uses alphabetical order instead.

Q: Each submission of a paper is accepted with probability 0.4, independently. What's the chance it's accepted within two attempts?
= 0.64 ~ 0.005
E: 1 − 0.6² = 0.64.

Q: Why do many hiring committees read papers rather than rely on the h-index?
+ Metrics depend on the field, and can be gamed
- The h-index is secret, so committees can't look it up
- Papers are shorter than a full list of the metrics
E: They vary with career length and the number of authors as well. DORA and Goodhart's law both warn against judging research by a single number.
:::
