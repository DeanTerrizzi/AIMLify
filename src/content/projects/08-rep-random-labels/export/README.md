# Memorising random labels, replicated

**A small-scale replication of Zhang and others (2017), "Understanding deep learning requires rethinking generalization".** A {{metric:results/results.json:hidden}}-unit network memorised all {{metric:results/results.json:n_train}} training images even with completely random labels, taking {{metric:results/verdict.json:slowdown:1}} times as many epochs as with the true labels.

## The claim

{{writeup:claim}}

## My prediction, written before running anything

{{writeup:prediction}}

## Results

![Training accuracy against epochs for every condition](results/curves.png)

{{result:results/report.md}}

{{writeup:findings}}

## Did it hold up?

{{writeup:verdict}}

## How it works

| File | What it does |
|---|---|
| [`memorise/data.py`](memorise/data.py) | scikit-learn's 8 × 8 digits, split into 500 training and 1,297 test images |
| [`memorise/corrupt.py`](memorise/corrupt.py) | Corrupted labels, shuffled and random pixels, and Gaussian noise inputs |
| [`memorise/mlp.py`](memorise/mlp.py) | A one-hidden-layer network with backpropagation, momentum and weight decay |
| [`experiment.py`](experiment.py) | Ten conditions, each trained until every training image is classified correctly |
| [`analyse.py`](analyse.py) | Each claim as a check that could fail, and the report |
| [`tests/`](tests) | Unit tests for every module, including a finite-difference gradient check |

## Run it

```bash
pip install -r requirements.txt
pytest
python experiment.py && python analyse.py    # about half a minute
```

## References

- Zhang, C., Bengio, S., Hardt, M., Recht, B. and Vinyals, O. (2017). Understanding deep learning requires rethinking generalization. *International Conference on Learning Representations*.
- Arpit, D. and others (2017). A closer look at memorization in deep networks. *International Conference on Machine Learning*.

---

Built by {{name}} as a replication project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
