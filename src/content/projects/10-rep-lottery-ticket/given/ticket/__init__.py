"""Winning lottery tickets: data, a small network, magnitude pruning and training with masks."""
from .data import load_digits_split
from .mlp import MLP
from .prune import keep_largest, prune, prune_layer, remaining
from .train import rewind, train
