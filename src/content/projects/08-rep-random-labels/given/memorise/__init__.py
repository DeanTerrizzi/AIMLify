"""Can a network memorise labels that mean nothing? Data, corruptions and a small network."""
from .corrupt import corrupt_labels, gaussian_inputs, random_pixels, shuffle_pixels
from .data import load_digits_split
from .mlp import MLP, fit
