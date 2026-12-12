"""Label smoothing, calibration and distillation on noisy digits."""
from .calibration import ece, fit_temperature, nll, reliability, softmax
from .data import load_noisy_digits
from .mlp import MLP, fit
from .targets import distillation_targets, smooth_labels, soft_cross_entropy, wrong_class_entropy
