"""End-to-end tests of the HTTP API (run on GitHub with the real FastAPI test client)."""
from fastapi.testclient import TestClient

import app as service

client = TestClient(service.app)
RECORD = {'tenure_months': 12, 'monthly_fee': 19.5, 'plan': 'plus', 'country': 'US', 'sessions_per_week': 4.5, 'support_tickets': 1, 'payment_method': 'card', 'last_login_days': 3}


def test_health():
    response = client.get('/health')
    assert response.status_code == 200 and response.json()['status'] == 'ok'


def test_predict():
    response = client.post('/predict', json={'records': [RECORD, dict(RECORD, tenure_months=1, support_tickets=6)]})
    body = response.json()
    assert response.status_code == 200 and len(body['predictions']) == 2
    assert all(0.0 <= p['churn_probability'] <= 1.0 for p in body['predictions'])


def test_invalid_records_get_422_with_details():
    response = client.post('/predict', json={'records': [dict(RECORD, plan='gold')]})
    assert response.status_code == 422 and response.json()['details'] == ['record 0: plan: must be one of basic, plus, pro']


def test_bodies_that_are_not_json_get_400():
    response = client.post('/predict', content=b'not json', headers={'content-type': 'application/json'})
    assert response.status_code == 400


def test_metrics_and_drift_after_traffic():
    client.post('/predict', json={'records': [RECORD] * 20})
    assert client.get('/metrics').json()['requests_in_window'] >= 1
    drift = client.get('/drift').json()
    assert drift['records'] >= 20 and 'monthly_fee' in drift['fields']
