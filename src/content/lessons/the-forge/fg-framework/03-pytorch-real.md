---
id: pytorch-real
title: From Your Framework to PyTorch
summary: Map everything you've built onto the real PyTorch API (tensors, autograd, nn.Module, optimisers, DataLoader, devices) and train a model on a free GPU.
minutes: 22
xp: 90
tags: pytorch, frameworks, gpu
---

PyTorch is the dominant framework for deep-learning research and a large share of production. Having built its core ideas yourself, you'll find the API familiar: every concept has a direct counterpart.

## The mapping

| You built | PyTorch |
|---|---|
| `Value` / NumPy arrays with gradients | `torch.Tensor` with `requires_grad=True` |
| `backward()` walking the graph | `loss.backward()` |
| Layers with `forward`, holding parameters | `nn.Module` subclasses with a `forward` method |
| `Linear`, `ReLU`, softmax cross-entropy | `nn.Linear`, `nn.ReLU`, `nn.CrossEntropyLoss` (takes raw logits) |
| The update `p -= lr * dp` | `torch.optim.SGD` / `AdamW` and `optimizer.step()` |
| Resetting gradients | `optimizer.zero_grad()` |
| `batches(...)` | `torch.utils.data.DataLoader` |

## A complete training script

```python
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"

class MLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden), nn.ReLU(),
            nn.Linear(n_hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)               # raw logits

model = MLP(784, 256, 10).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(5):
    model.train()                        # dropout and batch norm in training mode
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = loss_fn(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()                         # evaluation mode
    with torch.no_grad():                # no graph needed, saves memory
        correct = sum((model(x.to(device)).argmax(1) == y.to(device)).sum().item()
                      for x, y in val_loader)
```

## Things that bite people

- **Devices**: the model and every tensor it touches must be on the same device. Moving data to the GPU every step is normal; mixing devices raises an error.
- **Logits, not probabilities**: `nn.CrossEntropyLoss` applies log-softmax internally. Feeding it softmax outputs is a silent bug that slows learning.
- **Train versus eval mode**: forgetting `model.eval()` leaves dropout on and batch norm using batch statistics.
- **Gradient accumulation**: forget `zero_grad()` and gradients pile up across steps.
- **Leaking graph memory**: accumulating `total += loss` keeps every step's graph alive. Use `loss.item()` for logging.
- **Shapes and dtypes**: class labels must be integer `torch.long` tensors; the logits must be `(batch, classes)`.

## Run real PyTorch on a free GPU

PyTorch doesn't run inside this app, so AIMLify comes with ready-made notebooks you can open in **Google Colab**, which gives you a free GPU in the browser. You'll need a free Google account, and the code runs on Google's servers, not on your device.

:::callout tip Open the notebook
[**PyTorch basics: train your first network on a GPU**](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/pytorch-basics.ipynb). It walks through tensors, autograd, an `nn.Module` and a full training loop on handwritten digits (an MLP and a small CNN), then times the same matrix multiply on the CPU and the GPU. In Colab, choose *Runtime → Change runtime type → GPU* first. Two more notebooks continue from there: [**Tiny GPT**](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/tiny-gpt.ipynb) and [**GPU Speed**](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/gpu-speed.ipynb).
:::

:::quiz
Q: What should you pass to nn.CrossEntropyLoss?
+ Raw logits and integer class labels
- Softmax probabilities and one-hot labels
- The predicted class (the argmax) and the true class
E: The loss applies log-softmax itself, which is more numerically stable.

Q: Why wrap evaluation in torch.no_grad()?
+ It stops PyTorch recording the computation graph
- It makes predictions more accurate, since no noise is added to the weights
- It is required to switch dropout off
E: That saves memory and time. Graph recording is only needed for backward. model.eval() is what switches dropout and batch norm.

Q: Your training loop logs `total_loss += loss` every step and memory keeps growing. Why?
+ Each loss tensor keeps its graph alive
- PyTorch leaks memory on every step, by design
- The batch size is too large for the GPU's memory
E: Accumulating tensors that require gradients chains their graphs together. Use loss.item() for logging.

Q: Which steps happen in every iteration of a standard PyTorch training loop? (Select all that apply.)
+ optimizer.zero_grad()
+ loss.backward()
+ optimizer.step()
- model.eval()
E: model.eval() belongs to the evaluation phase, not the training step.
:::
