# Label smoothing and calibration, replicated

**A small-scale replication of Müller, Kornblith and Hinton (2019), "When does label smoothing help?".** Trained without label smoothing on noisy digits, a small network's average confidence was {{percent:results/verdict.json:base_confidence:1}} while its accuracy was {{percent:results/verdict.json:base_accuracy:1}}. Label smoothing with ε = {{metric:results/verdict.json:best_eps}} cut the expected calibration error from {{percent:results/verdict.json:base_ece:1}} to {{percent:results/verdict.json:best_ece:1}}, and temperature scaling cut it to {{percent:results/verdict.json:scaled_ece:1}}. But students taught by a smoothed teacher reached only {{percent:results/results.json:students.smoothed_teacher:1}} accuracy, against {{percent:results/results.json:students.unsmoothed_teacher:1}} for students of the unsmoothed one.

## The claims

{{writeup:claim}}

## My prediction, written before running anything

{{writeup:prediction}}

## Results

![A reliability diagram, and the calibration error against the amount of label smoothing](results/calibration.png)

{{result:results/report.md}}

{{writeup:findings}}

## Did it hold up?

{{writeup:verdict}}

## How it works

| File | What it does |
|---|---|
| [`smoothing/data.py`](smoothing/data.py) | scikit-learn's 8 × 8 digits with pixel noise: 300 training, 300 validation and 1,197 test images |
| [`smoothing/mlp.py`](smoothing/mlp.py) | A small ReLU network, trained against soft targets, with an optional distillation temperature |
| [`smoothing/calibration.py`](smoothing/calibration.py) | Reliability bins, expected calibration error and temperature scaling |
| [`smoothing/targets.py`](smoothing/targets.py) | Smoothed labels, the soft-target loss, distillation targets and wrong-class entropy |
| [`experiment.py`](experiment.py) | Teachers at five amounts of smoothing, and students distilled from two of them |
| [`analyse.py`](analyse.py) | Each claim as a check that could fail, and the report |
| [`tests/`](tests) | Unit tests for every module, including a finite-difference gradient check |

## Run it

```bash
pip install -r requirements.txt
pytest
python experiment.py && python analyse.py    # about ten seconds
```

## References

- Müller, R., Kornblith, S. and Hinton, G. (2019). When does label smoothing help? *Advances in Neural Information Processing Systems*.
- Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J. and Wojna, Z. (2016). Rethinking the Inception architecture for computer vision. *IEEE Conference on Computer Vision and Pattern Recognition*.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. *International Conference on Machine Learning*.
- Hinton, G., Vinyals, O. and Dean, J. (2015). Distilling the knowledge in a neural network. *NIPS Deep Learning Workshop*.

---

Built by {{name}} as a replication project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). Released under the MIT License.
