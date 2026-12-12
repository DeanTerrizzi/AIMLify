# {{metric:results/paper.json:title}}

**{{name}}**, {{year}}

**Abstract.** {{writeup:abstract}}

## 1. Introduction

{{writeup:introduction}}

**Research question.** {{metric:results/paper.json:question}}

## 2. Method

{{result:results/method.md}}

## 3. Results

![Figure 1: the preregistered tests, and every configuration's mean](results/figure.png)

**Figure 1.** Left: each preregistered hypothesis's effect, with its interval. Effects inside the grey band are too small to matter. Right: the mean of every configuration, with a 95% interval.

{{result:results/findings.md}}

## 4. Discussion

{{writeup:discussion}}

## 5. Limitations

{{writeup:limitations}}

## 6. Conclusion

{{writeup:conclusion}}

## References

{{writeup:references}}

On the methods:

- Bouthillier, X. and others (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems*.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd edition. Lawrence Erlbaum.
- Dunn, O. J. (1961). Multiple comparisons among means. *Journal of the American Statistical Association*.
- Gelman, A. and Loken, E. (2014). The statistical crisis in science. *American Scientist*.
- Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*.
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C. and Mellor, D. T. (2018). The preregistration revolution. *Proceedings of the National Academy of Sciences*.

## Reproducing this paper

```bash
pip install -r requirements.txt
pytest                                      # the toolkit's tests
python pilot.py && python experiment.py     # reuses every run already in results/runs.jsonl
```

Every run is saved in `results/runs.jsonl` as it finishes, keyed by a hash of its settings and its seed, so the second command trains nothing that's already there. Delete that file to train everything again from scratch, in under a minute on a laptop for the default plan.

| File | What it does |
|---|---|
| [`plan.py`](plan.py) | The preregistered plan: the question, the factors, the metric, the smallest effect that matters and the hypotheses |
| [`pilot.py`](pilot.py) | The pilot study, which decides how many seeds the study needs |
| [`experiment.py`](experiment.py) | The study: the plan lock, every run, the preregistered tests and everything in `results/` |
| [`lab/train.py`](lab/train.py) | The network and its training, with every setting in `DEFAULTS` |
| [`lab/data.py`](lab/data.py) | Noisy handwritten digits, split afresh for every seed |
| [`lab/config.py`](lab/config.py) | Complete configurations, canonical JSON, hashes and grids |
| [`lab/runner.py`](lab/runner.py) | Every configuration with every seed, each run once, saved as it finishes |
| [`lab/stats.py`](lab/stats.py) | Intervals, seeds needed and smallest detectable effects for paired comparisons |
| [`lab/effects.py`](lab/effects.py) | Main effects, simple effects and interactions, seed by seed |
| [`lab/claims.py`](lab/claims.py) | Verdicts, and sentences that claim no more than the evidence shows |
| [`lab/design.py`](lab/design.py), [`lab/report.py`](lab/report.py) | Checking the plan, and writing the tables and the figure |
| [`tests/`](tests) | Tests for every part of the toolkit |

## Appendix A. The preregistered plan

{{result:results/plan.md}}

## Appendix B. The pilot study

{{result:results/pilot.md}}

## Appendix C. Exploratory analysis

{{result:results/exploratory.md}}

---

Built by {{name}} as a research project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
