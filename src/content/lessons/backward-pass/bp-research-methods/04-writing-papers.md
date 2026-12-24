---
id: writing-papers
title: Writing Research Papers
summary: Turn results into a paper people read, believe and cite. The paper as one argument, what each section must do, the introduction and figure 1, writing early, clear sentences and consistent notation, figures and tables, claims that match the evidence, limitations and checklists, double-blind anonymity, and the rules on using language models.
minutes: 28
xp: 130
tags: research, writing, papers, latex, llm policies
added: 0.5.0
---

A paper isn't a lab report of everything you did. It's an argument: here's a problem that matters, here's our idea, here's the evidence that it works, and here's what it means. Reviewers spend an hour or two on a paper and most readers spend a few minutes, so clarity isn't decoration. It decides whether your work is understood at all.

## One paper, one idea

Before writing, state the paper's **main claim** in one or two sentences. If you can't, the paper isn't ready, or it's two papers. Then list the **contributions**, usually two to four bullet points at the end of the introduction, each one checkable: "we show that X improves Y on Z", not "we explore X". Everything in the paper should serve those claims. Results that don't belong to the story go in the appendix or the next paper.

## What each section must do

- **Title**: says specifically what you found or did. Plain titles age better than puns.
- **Abstract**: a reliable recipe has five moves. State the problem, why it's hard or open, what you do, the main result with a number, and why it matters. Many readers read nothing else.
- **Introduction**: the most important section. Motivate the problem, say what current approaches miss, give your idea and the evidence in brief, and list the contributions. A strong **figure 1** on the first page conveys the idea or the headline result at a glance.
- **Related work**: organised by idea, saying how you differ (see Finding and Mapping the Literature).
- **Method**: enough detail to reimplement, with intuition before formalism.
- **Experiments**: organised by the questions they answer, such as "Does X improve Y? Which parts matter? When does it fail?", rather than by dataset. Each claim in the introduction should point to a specific table or figure.
- **Limitations**: an honest account of when the method fails, what wasn't tested and which assumptions matter. Reviewers trust papers that state their limits.
- **Conclusion**: short, without repeating the abstract.
- **Appendix**: proofs, extra experiments, hyperparameters and compute details. Major conferences allow about eight to ten pages of main text and unlimited appendices, but reviewers needn't read them, so nothing essential belongs there.

## Write early

Simon Peyton Jones, in a widely shared talk on writing papers, argues that writing is a research tool rather than a reporting step. Writing forces you to make the idea precise and shows you what's missing. A practical order:

1. An outline with the main claim and contributions.
2. Figure 1 and the main results table, with placeholder numbers if necessary.
3. The introduction, which tells you which experiments you still need.
4. Method and experiments, as results arrive.
5. The abstract and title, last.

Aim for a complete draft two to three weeks before the deadline, and give it to someone outside the project. Where they get confused is where readers will.

## Clear sentences

- **One idea per paragraph**, stated in its first sentence. Reading only the first sentences should give the whole argument.
- **Define every term and acronym** at first use, then use it consistently. Don't call the same thing a "module", a "block" and a "layer" in three places.
- **Prefer short sentences and concrete words.** "Reduces memory by 40%" beats "offers significant improvements in efficiency".
- **Reserve "significant" for statistics.** In a paper, it implies a test. Avoid hype words such as "novel", "groundbreaking" and "paradigm shift"; reviewers discount them.
- **Use "we" and the active voice** for what you did. It's shorter and makes clear who did what.
- **Keep notation fixed.** Introduce each symbol once and never reuse it for something else. With many symbols, add a notation table in the appendix.

## Figures and tables

A good figure can be understood from its caption alone. Label axes with units, use fonts about as large as the body text, and choose colour-blind-safe palettes with different line styles or markers, since some readers print in greyscale or can't tell certain colours apart. In tables, report means with standard deviations or confidence intervals and say which, give the number of seeds, and bold a result only when it's distinguishably the best. Generate every table and figure from logged results with scripts, never by copying numbers by hand.

## Claims and evidence

Reviewers' most common complaint is **overclaiming**: conclusions broader than the evidence. Scope each claim to what you tested ("on three image-classification benchmarks", not "for vision"), state the assumptions behind any theory, and separate what you showed from what you speculate. NeurIPS and other venues require a **paper checklist** covering claims, limitations, theoretical assumptions, reproducibility, error bars, compute and broader impacts. Filling it in honestly before the final draft is a quick audit of your own paper.

For theory, state each theorem in full, with its assumptions, in the main text. Give a proof sketch there and the full proof in the appendix, and explain in words what the theorem means and when it applies.

## Anonymity

Most machine learning venues are **double-blind**: reviewers don't know who wrote the paper. Refer to your own earlier work in the third person, remove names and acknowledgements, and don't link to code under your name; anonymised repository services exist for this. Venues differ on preprints. Most allow posting on arXiv during review, and the ACL conferences dropped their anonymity period in 2024, which had banned posting from a month before the deadline until the decision. Check each venue's current rules.

## Language models and writing

Language models now help with grammar, wording, code and literature search, and venues have written rules for them. Typical policies say an LLM can't be an author, require you to disclose substantial use, and make the authors responsible for every claim, number and reference. ICLR 2026 is a clear example. Its policy required authors to disclose LLM use, and in November 2025 it announced that papers making extensive use of LLMs without disclosing it would be desk-rejected, as would papers with hallucinated content such as invented references. Reviewers face rules too (see Peer Review from Both Sides). Having a model polish your own sentences is widely accepted. Letting it generate claims or citations you haven't checked is how papers get rejected or retracted.

## Checking a draft automatically

Some problems are mechanical enough for a script: acronyms used before they're defined, very long sentences, figures and tables never referred to in the text, and citations missing from the bibliography. The last one also catches references that were never real. In the exercise you'll build a small linter that checks all four.

:::exercise
id: paper-linter
title: Lint a paper draft
--- prompt
Implement a small linter for paper drafts:

- `undefined_acronyms(text, known=())`: an acronym is two or more capital letters, optionally followed by digits and a plural "s", matched by `\b([A-Z]{2,}[0-9]*)s?\b`; group 1 is the acronym. An occurrence **defines** the acronym if it sits directly inside parentheses, like `(LLM)` or `(LLMs)`. Return the acronyms whose **first** occurrence isn't a definition and that aren't in `known`, in order of first occurrence.
- `long_sentences(text, max_words=30)`: split the text into sentences and return `(index, word_count)` for each sentence with more than `max_words` words, counting words as whitespace-separated tokens and sentences from 0. A sentence ends at `.`, `!` or `?` followed by whitespace and an uppercase letter, unless the text up to that point ends with one of `"e.g."`, `"i.e."`, `"et al."`, `"Fig."`, `"Eq."`, `"Sec."` or `"vs."`.
- `unreferenced_labels(tex)`: the keys of every `\label{...}` never used by `\ref`, `\eqref`, `\autoref`, `\pageref`, `\cref` or `\Cref`, in order of definition. `\cref` and `\Cref` may list several keys separated by commas.
- `bib_keys(bib)`: the entry keys in a BibTeX string, such as `he2016deep` in `@inproceedings{he2016deep, ...}`, in order.
- `missing_citations(tex, keys)`: the citation keys used in the text but absent from `keys`, in order of first use and without repeats. Citation commands start with `\cite` (also `\citep`, `\citet` and so on), may have up to two optional arguments in square brackets, and may list several keys separated by commas.
--- starter
import re

def undefined_acronyms(text, known=()):
    return []

def long_sentences(text, max_words=30):
    return [(i, len(s.split())) for i, s in enumerate(text.split(". ")) if len(s.split()) > max_words]

def unreferenced_labels(tex):
    return []

def bib_keys(bib):
    return []

def missing_citations(tex, keys):
    return []
--- solution
import re

ACRONYM = re.compile(r"\b([A-Z]{2,}[0-9]*)s?\b")
ABBREVIATIONS = ("e.g.", "i.e.", "et al.", "Fig.", "Eq.", "Sec.", "vs.")

def undefined_acronyms(text, known=()):
    seen, missing = set(), []
    for m in ACRONYM.finditer(text):
        acronym = m.group(1)
        if acronym in seen:
            continue
        seen.add(acronym)
        defined = m.start() > 0 and text[m.start() - 1] == "(" and text[m.end():m.end() + 1] == ")"
        if not defined and acronym not in known:
            missing.append(acronym)
    return missing

def split_sentences(text):
    sentences, start = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z])", text):
        if text[:m.end()].endswith(ABBREVIATIONS):
            continue
        sentences.append(text[start:m.end()].strip())
        start = m.end()
    if text[start:].strip():
        sentences.append(text[start:].strip())
    return sentences

def long_sentences(text, max_words=30):
    counts = [len(s.split()) for s in split_sentences(text)]
    return [(i, n) for i, n in enumerate(counts) if n > max_words]

def unreferenced_labels(tex):
    labels = re.findall(r"\\label\{([^}]*)\}", tex)
    used = set()
    for group in re.findall(r"\\(?:ref|eqref|autoref|pageref|cref|Cref)\{([^}]*)\}", tex):
        used.update(k.strip() for k in group.split(","))
    return [label for label in labels if label not in used]

def bib_keys(bib):
    return re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)

def missing_citations(tex, keys):
    known, missing = set(keys), []
    for group in re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\]){0,2}\{([^}]*)\}", tex):
        for key in (k.strip() for k in group.split(",")):
            if key and key not in known and key not in missing:
                missing.append(key)
    return missing
--- tests
text = ("We fine-tune a large language model (LLM) with low-rank adaptation (LoRA). "
        "The LLM is trained with RLHF data and evaluated on MMLU. "
        "Unlike earlier LLMs, our GPU budget is small.")
assert undefined_acronyms(text) == ["RLHF", "MMLU", "GPU"], "LLM is defined at first use; RLHF, MMLU and GPU never are"
assert undefined_acronyms(text, known=("GPU",)) == ["RLHF", "MMLU"], "Acronyms everyone knows can be whitelisted"
assert undefined_acronyms("We use SGD. Stochastic gradient descent (SGD) is simple.") == ["SGD"], "Defining an acronym after using it is too late"
assert undefined_acronyms("Graph neural networks (GNNs) are popular. A GNN layer aggregates.") == [], "A plural in parentheses defines the acronym"
assert undefined_acronyms("Results on GPT-4, on BERT's tokenizer, on ImageNet and on MNIST.") == ["GPT", "BERT", "MNIST"], "Mixed-case names such as ImageNet aren't acronyms"
para = ("Optimisers such as Adam are popular, e.g. Adam is the default in many libraries. "
        "Kingma et al. (2015) introduced it and later work, i.e. AdamW, fixed how weight decay interacts with adaptive learning rates "
        "so that the regularisation acts as intended across every parameter group in the network regardless of their gradient scale history. "
        "See Fig. 2 for results! Does it matter? Yes.")
assert long_sentences(para) == [(1, 40)], "Only the second sentence is too long; abbreviations don't end sentences"
assert long_sentences(para, max_words=5) == [(0, 14), (1, 40)], "Five sentences in all: the short ones pass any sensible limit"
tex = r"""
\section{Method}\label{sec:method}
As shown in Figure~\ref{fig:arch} and \cref{tab:main, eq:loss}, the model works.
\begin{figure}\label{fig:arch}\end{figure}
\begin{figure}\label{fig:ablation}\end{figure}
\begin{table}\label{tab:main}\end{table}
\begin{equation}\label{eq:loss}\end{equation}
\begin{equation}\label{eq:unused}\end{equation}
"""
assert unreferenced_labels(tex) == ["sec:method", "fig:ablation", "eq:unused"], "Every figure, table and equation should be referred to, or cut"
bib = """@article{vaswani2017attention,
  title={Attention is all you need},
  year={2017}
}
@inproceedings{he2016deep, title={Deep residual learning}}
@misc{ kaplan2020scaling ,
  title={Scaling laws}}"""
keys = bib_keys(bib)
assert keys == ["vaswani2017attention", "he2016deep", "kaplan2020scaling"], "Read the key after each @type{"
tex2 = (r"Transformers \citep{vaswani2017attention} and residual networks \citet{he2016deep} scale "
        r"\citep[see][]{kaplan2020scaling, hoffmann2022training}; see also \cite[p.~3]{smith2024hallucinated} "
        r"and \citep{hoffmann2022training}.")
assert missing_citations(tex2, keys) == ["hoffmann2022training", "smith2024hallucinated"], "Flag keys with no bibliography entry, once each"
assert long_sentences("One two. Three four five six", max_words=3) == [(1, 4)], "The last sentence counts even without a full stop"
--- hint
For acronyms, loop over `ACRONYM.finditer(text)` and only look at the first occurrence of each: it's a definition when the character before the match is "(" and the one after is ")". For sentences, use `re.finditer(r"[.!?](?=\s+[A-Z])", text)` and skip matches where `text[:m.end()].endswith(ABBREVIATIONS)`.
:::

:::quiz
Q: What should a paper's list of contributions look like?
+ Two to four specific claims, each with its evidence
- A summary of everything that the authors tried, in the order they did it
- A list of the datasets used, with the number of examples in each
E: The evidence is usually an experiment or a theorem. Checkable contributions tell reviewers exactly what to verify, and keep the paper focused.

Q: Why shouldn't essential results live only in the appendix?
+ Reviewers aren't required to read the appendix
- Appendices aren't published
- Appendices can't contain tables
E: The main text must make the case on its own; the appendix supports it.

Q: In a double-blind submission, how should you refer to your own earlier paper?
+ In the third person, as you would anyone else's
- As "our previous work", with a citation
- Leave it out entirely
E: "Smith and others (2024) showed…" keeps you anonymous; "in our previous work" gives you away.

Q: Under ICLR 2026's rules, what happened to submissions found to contain hallucinated references?
+ They were desk-rejected
- They were accepted with a warning
- The references were corrected by the area chair
E: ICLR treated hallucinated content as a breach of its code of ethics.

Q: What does the word "significant" usually imply in a results section?
+ That a statistical test supports the difference
- That the difference is large
- That the authors are confident
E: Use it only with a test behind it; otherwise say "large" or give the number.
:::
