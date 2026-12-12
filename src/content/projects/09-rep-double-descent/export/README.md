# Double descent, replicated

**A small-scale replication of Belkin and others (2019), "Reconciling modern machine-learning practice and the classical bias–variance trade-off".** Random features regression on {{metric:results/sweep.json:n_train}} noisy points: the test error peaks at p = {{metric:results/verdict.json:peak_p}} features, {{metric:results/verdict.json:peak_ratio:1}} times the best smaller model, then falls again as the model keeps growing.

## The claim

{{writeup:claim}}

## My prediction, written before running anything

{{writeup:prediction}}

## Results

![Test error against model size, and why the peak happens](results/double_descent.png)

{{result:results/report.md}}

{{writeup:findings}}

## Did it hold up?

{{writeup:verdict}}

## How it works

| File | What it does |
|---|---|
| [`ddescent/data.py`](ddescent/data.py) | The task: a fixed smooth function of 10 inputs, observed with noise |
| [`ddescent/features.py`](ddescent/features.py) | Random ReLU features, nested so that bigger models contain smaller ones |
| [`ddescent/fit.py`](ddescent/fit.py) | Least squares, minimum-norm exact fits, and ridge regression in primal and dual form |
| [`sweep.py`](sweep.py) | The experiment: 26 model sizes through the threshold, over several seeds |
| [`analyse.py`](analyse.py) | Each part of the claim as a check that could fail, and the report |
| [`tests/`](tests) | Unit tests for every module |

## Run it

```bash
pip install -r requirements.txt
pytest
python sweep.py && python analyse.py    # about ten seconds
```

## References

- Belkin, M., Hsu, D., Ma, S. and Mandal, S. (2019). Reconciling modern machine-learning practice and the classical bias–variance trade-off. *Proceedings of the National Academy of Sciences* 116(32).
- Nakkiran, P., Venkat, P., Kakade, S. and Ma, T. (2021). Optimal regularization can mitigate double descent. *International Conference on Learning Representations*.
- Hastie, T., Montanari, A., Rosset, S. and Tibshirani, R. J. (2022). Surprises in high-dimensional ridgeless least squares interpolation. *Annals of Statistics* 50(2).

---

Built by {{name}} as a replication project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
