---
id: predict
title: A prediction service
file: service/predict.py
xp: 60
minutes: 40
---
--- prompt
Now the part callers actually talk to. Keep the logic **separate from any web framework**: a request handler is just a function from a request body to a `(status, body)` pair. That makes it easy to test (no server needed), and it plugs into FastAPI, Flask or a queue consumer unchanged. Your exported repository wraps it in a small FastAPI app (`app.py`) and a Dockerfile.

**`Predictor(artifact)`** rebuilds everything from the artifact alone: the pipeline (`FeaturePipeline.from_dict`), the coefficients, the intercept, the threshold and the version. **`predict(records)`**:
1. validates every record, collecting every problem as `"record {i}: {problem}"`, and raises `ValidationError(errors)` if there are any. Don't score half a batch;
2. computes $p = \sigma(Xw + b)$ with NumPy (no scikit-learn needed at serving time: it's just a dot product);
3. returns one `{'churn_probability': p rounded to 4 decimals, 'will_churn': p >= threshold, 'model_version': version}` per record. Every prediction carries the model version, so when something goes wrong you know exactly which model said it.

**`handle_predict(predictor, payload)`** returns:
- **400** with `{'error': …}` for a malformed body: not a dict, no `records` list, an empty list, or more than `MAX_BATCH` records. A batch limit protects the service from one giant request starving everyone else;
- **422** with `{'error': 'invalid records', 'details': [...]}` when records fail validation. The caller learns exactly what to fix;
- **200** with `{'predictions': [...], 'model_version': ...}`.

**`handle_health(predictor)`** returns `(200, {'status': 'ok', 'model_version': ...})`. Load balancers and deploy tools poll an endpoint like this to know the service is alive, and which model it's running.

--- starter
"""The prediction service: a Predictor built from an artifact, and request handlers any web framework can call."""
import numpy as np

from .features import FeaturePipeline
from .schema import ValidationError, validate

MAX_BATCH = 1000


class Predictor:
    def __init__(self, artifact):
        # TODO: self.version, self.threshold, self.pipeline, self.coef (NumPy array), self.intercept
        raise NotImplementedError('Predictor')

    def predict(self, records):
        """[{'churn_probability', 'will_churn', 'model_version'}] per record; ValidationError if any record is invalid."""
        # TODO
        raise NotImplementedError('predict')


def handle_predict(predictor, payload):
    """(status, body) for a POST /predict request whose JSON body is `payload`."""
    # TODO
    raise NotImplementedError('handle_predict')


def handle_health(predictor):
    # TODO
    raise NotImplementedError('handle_health')

--- hint
Collect the validation problems in one comprehension: `[f'record {i}: {e}' for i, r in enumerate(records) for e in validate(r)]`. Then `z = self.pipeline.transform(records) @ self.coef + self.intercept` and `p = 1 / (1 + np.exp(-z))`.

--- hint
Use plain Python types in the response (`float(p)`, `bool(p >= self.threshold)`), because NumPy types don't serialise to JSON. In `handle_predict`, check the payload's shape first, then `try` the prediction and turn a `ValidationError` into the 422 response using `e.errors`.

--- tests
import numpy as np
import pytest

from data_gen import generate_customers
from service.predict import MAX_BATCH, Predictor, handle_health, handle_predict
from service.schema import ValidationError
from service.train import train_model

ARTIFACT = train_model(generate_customers(1500, seed=0))
PREDICTOR = Predictor(ARTIFACT)
REQUESTS = [{k: v for k, v in r.items() if k != 'churned'} for r in generate_customers(6, seed=9, week=1)]


def test_probabilities_match_the_model():
    X = PREDICTOR.pipeline.transform(REQUESTS)
    expected = 1 / (1 + np.exp(-(X @ np.array(ARTIFACT['model']['coef']) + ARTIFACT['model']['intercept'])))
    out = PREDICTOR.predict(REQUESTS)
    assert np.allclose([o['churn_probability'] for o in out], expected, atol=1e-4)
    assert [o['will_churn'] for o in out] == [bool(p >= ARTIFACT['threshold']) for p in expected]
    assert all(o['model_version'] == ARTIFACT['version'] for o in out)
    assert all(type(o['churn_probability']) is float and type(o['will_churn']) is bool for o in out)


def test_invalid_records_are_never_scored():
    with pytest.raises(ValidationError) as caught:
        PREDICTOR.predict([REQUESTS[0], dict(REQUESTS[1], plan='gold')])
    assert caught.value.errors == ['record 1: plan: must be one of basic, plus, pro']


def test_handler_success():
    status, body = handle_predict(PREDICTOR, {'records': REQUESTS})
    assert status == 200 and len(body['predictions']) == 6 and body['model_version'] == ARTIFACT['version']


@pytest.mark.parametrize('payload', [None, [], {'rows': []}, {'records': 'all of them'}, {'records': []}])
def test_handler_rejects_malformed_bodies(payload):
    status, body = handle_predict(PREDICTOR, payload)
    assert status == 400 and 'error' in body


def test_handler_limits_batch_size():
    status, body = handle_predict(PREDICTOR, {'records': [REQUESTS[0]] * (MAX_BATCH + 1)})
    assert status == 400 and str(MAX_BATCH) in body['error']


def test_handler_explains_invalid_records():
    status, body = handle_predict(PREDICTOR, {'records': [REQUESTS[0], dict(REQUESTS[1], monthly_fee=-3)]})
    assert status == 422 and body['details'] == ['record 1: monthly_fee: must be at least 0']


def test_health():
    assert handle_health(PREDICTOR) == (200, {'status': 'ok', 'model_version': ARTIFACT['version']})
