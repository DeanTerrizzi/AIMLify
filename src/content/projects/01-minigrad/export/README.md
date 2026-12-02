# minigrad

**A small deep-learning library with automatic differentiation, written from scratch in Python and NumPy.** A network built on it reads handwritten digits with **{{metric:results/metrics.json:test_accuracy_pct}}% test accuracy**.

{{writeup:overview}}

## What's inside

| File | What it does |
|---|---|
| [`minigrad/tensor.py`](minigrad/tensor.py) | `Tensor`: values, gradients and reverse-mode autodiff (`backward()` walks the graph in topological order) |
| [`minigrad/ops.py`](minigrad/ops.py) | Batched matrix multiplication, powers, division, exp, log, ReLU, tanh, mean, max, reshape, transpose and indexing |
| [`minigrad/functional.py`](minigrad/functional.py) | Sigmoid, softmax, log-softmax, cross-entropy, MSE and GELU, built from tensor operations |
| [`minigrad/nn.py`](minigrad/nn.py) | `Module`, `Linear`, activations and `Sequential`, with parameter discovery, `state_dict`, save and load |
| [`minigrad/optim.py`](minigrad/optim.py) | SGD with momentum, Adam with decoupled weight decay (AdamW), gradient clipping |
| [`minigrad/data.py`](minigrad/data.py) | Reproducible train/test splits and a shuffling `DataLoader` |
| [`train.py`](train.py) | Trains a 64 → 128 → 10 network on handwritten digits |
| [`tests/`](tests) | Tests for every module, including gradient checks against finite differences |

```python
import minigrad as mg

x = mg.Tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad)  # [2. 4. 6.]
```

## How it works

{{writeup:design}}

## Results

| Metric | Value |
|---|---|
| Test accuracy | {{metric:results/metrics.json:test_accuracy_pct}}% |
| Test loss | {{metric:results/metrics.json:test_loss}} |
| Parameters | {{metric:results/metrics.json:parameters}} |
| Epochs | {{metric:results/metrics.json:epochs}} |
| Training time | {{metric:results/metrics.json:seconds}} s |

![Training curves](results/loss_curve.png)

{{writeup:results}}

## What I'd do next

{{writeup:next}}

## Run it yourself

```bash
pip install -r requirements.txt
pytest            # every test, including gradient checks
python train.py   # trains the model and rewrites results/
```

---

Built by {{name}} as a portfolio project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). The digits are scikit-learn's copy of the UCI Optical Recognition of Handwritten Digits dataset. Released under the MIT License.
