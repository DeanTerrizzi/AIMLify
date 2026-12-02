"""The prediction service: a Predictor built from an artifact, and request handlers any web framework can call."""
import numpy as np

from .features import FeaturePipeline
from .schema import ValidationError, validate

MAX_BATCH = 1000


class Predictor:
    def __init__(self, artifact):
        self.version = artifact['version']
        self.threshold = artifact['threshold']
        self.pipeline = FeaturePipeline.from_dict(artifact['pipeline'])
        self.coef = np.asarray(artifact['model']['coef'], dtype=float)
        self.intercept = float(artifact['model']['intercept'])

    def predict(self, records):
        """[{'churn_probability', 'will_churn', 'model_version'}] per record; ValidationError if any record is invalid."""
        errors = [f'record {i}: {e}' for i, r in enumerate(records) for e in validate(r)]
        if errors:
            raise ValidationError(errors)
        z = self.pipeline.transform(records) @ self.coef + self.intercept
        probabilities = 1.0 / (1.0 + np.exp(-z))
        return [{'churn_probability': round(float(p), 4), 'will_churn': bool(p >= self.threshold), 'model_version': self.version} for p in probabilities]


def handle_predict(predictor, payload):
    """(status, body) for a POST /predict request whose JSON body is `payload`."""
    if not isinstance(payload, dict) or not isinstance(payload.get('records'), list):
        return 400, {'error': 'expected a JSON object with a "records" list'}
    records = payload['records']
    if not records:
        return 400, {'error': '"records" is empty'}
    if len(records) > MAX_BATCH:
        return 400, {'error': f'at most {MAX_BATCH} records per request'}
    try:
        return 200, {'predictions': predictor.predict(records), 'model_version': predictor.version}
    except ValidationError as e:
        return 422, {'error': 'invalid records', 'details': e.errors}


def handle_health(predictor):
    return 200, {'status': 'ok', 'model_version': predictor.version}
