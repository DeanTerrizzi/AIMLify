"""Layers. A Module owns parameters, composes with other modules, and saves or loads its weights."""
import numpy as np

from .tensor import Tensor
from . import functional as F


class Module:
    training = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f'{type(self).__name__} has no forward()')

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self):
        """(name, tensor) for every parameter, in a stable order and without duplicates.
        Parameters are tensors that require a gradient, found in attributes, lists, tuples and dicts."""
        found, seen = [], set()

        def walk(value, name):
            if isinstance(value, Tensor):
                if value.requires_grad and id(value) not in seen:
                    seen.add(id(value))
                    found.append((name, value))
            elif isinstance(value, Module):
                for key, child in vars(value).items():
                    walk(child, f'{name}.{key}' if name else key)
            elif isinstance(value, (list, tuple)):
                for i, child in enumerate(value):
                    walk(child, f'{name}.{i}' if name else str(i))
            elif isinstance(value, dict):
                for key, child in value.items():
                    walk(child, f'{name}.{key}' if name else str(key))

        walk(self, '')
        return found

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def num_parameters(self):
        return int(sum(p.size for p in self.parameters()))

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def modules(self):
        """This module and every module inside it."""
        out = []

        def walk(value):
            if isinstance(value, Module):
                out.append(value)
                for child in vars(value).values():
                    walk(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    walk(child)
            elif isinstance(value, dict):
                for child in value.values():
                    walk(child)

        walk(self)
        return out

    def train(self, mode=True):
        for m in self.modules():
            m.training = mode
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        return {name: p.data.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state):
        params = dict(self.named_parameters())
        missing = sorted(set(params) - set(state))
        unexpected = sorted(set(state) - set(params))
        if missing or unexpected:
            raise KeyError(f'state does not match the model: missing {missing}, unexpected {unexpected}')
        for name, p in params.items():
            value = np.asarray(state[name], dtype=np.float64)
            if value.shape != p.shape:
                raise ValueError(f'{name}: expected shape {p.shape}, got {value.shape}')
            p.data[...] = value

    def save(self, path):
        np.savez(path, **self.state_dict())

    def load(self, path):
        with np.load(path) as stored:
            self.load_state_dict({k: stored[k] for k in stored.files})
        return self


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True, seed=None):
        rng = np.random.default_rng(seed)
        bound = 1.0 / np.sqrt(in_features)
        self.weight = Tensor(rng.uniform(-bound, bound, (in_features, out_features)), requires_grad=True)
        self.bias = Tensor(np.zeros(out_features), requires_grad=True) if bias else None

    def forward(self, x):
        y = Tensor.ensure(x) @ self.weight
        return y + self.bias if self.bias is not None else y


class ReLU(Module):
    def forward(self, x):
        return Tensor.ensure(x).relu()


class Tanh(Module):
    def forward(self, x):
        return Tensor.ensure(x).tanh()


class GELU(Module):
    def forward(self, x):
        return F.gelu(x)


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
