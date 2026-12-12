"""Double descent with random features: data, features and least-squares fits."""
from .data import D, make_data, target
from .features import RandomFeatures, smallest_singular_value
from .fit import min_norm_fit, mse, ridge_fit
