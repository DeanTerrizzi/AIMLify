"""The HTTP API: POST /predict, GET /health, GET /metrics and GET /drift.

    uvicorn app:app --reload      # then open http://localhost:8000/docs

All the logic lives in the service package (and its tests); this file only adapts it to HTTP.
"""
import json
import os
import time
from collections import deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from service import DriftMonitor, LatencyTracker, Predictor, handle_health, handle_predict, load_artifact

predictor = Predictor(load_artifact(os.environ.get('MODEL_PATH', 'results/model.json')))
with open(os.environ.get('PROFILE_PATH', 'results/reference_profile.json')) as f:
    monitor = DriftMonitor(json.load(f))
latency = LatencyTracker()
recent = deque(maxlen=2000)  # the latest served records, for drift checks

app = FastAPI(title='Churn prediction service', version=predictor.version)


@app.post('/predict')
async def predict(request: Request):
    started = time.perf_counter()
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        status, body = 400, {'error': 'the request body must be JSON'}
    else:
        status, body = handle_predict(predictor, payload)
        if status == 200:
            recent.extend(payload['records'])
    latency.record((time.perf_counter() - started) * 1000)
    return JSONResponse(body, status_code=status)


@app.get('/health')
def health():
    status, body = handle_health(predictor)
    return JSONResponse(body, status_code=status)


@app.get('/metrics')
def metrics():
    return {'model_version': predictor.version, 'requests_in_window': len(latency.samples), 'latency_ms': latency.percentiles()}


@app.get('/drift')
def drift():
    if not recent:
        return {'records': 0, 'fields': {}, 'alerts': []}
    report = monitor.check(list(recent))
    return {'records': len(recent), 'fields': report, 'alerts': DriftMonitor.alerts(report)}
