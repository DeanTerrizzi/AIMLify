"""Scaling laws in a world you can solve exactly: models of every size, trained on every amount of data."""
from .law import fit_law, fit_power_law, optimal_exponent, optimal_size, predict
from .model import RIDGES, ridge_path, train
from .world import World
