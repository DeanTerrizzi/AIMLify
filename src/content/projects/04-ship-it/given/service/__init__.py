"""service: a churn-prediction service with validation, one feature pipeline, and monitoring."""
from .schema import SCHEMA, ValidationError, validate
from .features import FeaturePipeline
from .train import choose_threshold, load_artifact, save_artifact, train_model
from .predict import Predictor, handle_health, handle_predict
from .monitoring import DriftMonitor, LatencyTracker, psi, reference_profile

__all__ = [
    'SCHEMA', 'ValidationError', 'validate', 'FeaturePipeline', 'choose_threshold', 'train_model', 'save_artifact',
    'load_artifact', 'Predictor', 'handle_predict', 'handle_health', 'DriftMonitor', 'LatencyTracker', 'psi', 'reference_profile',
]
