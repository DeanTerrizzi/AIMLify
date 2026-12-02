"""Synthetic customers of a subscription app, with the drift real systems see.

Deterministic for a given seed. Week 0 is the training data; later weeks are "production" traffic:
  week 3+  a price rise lifts monthly fees by about 25%
  week 4+  a new market (Mexico, 'MX') opens
  week 5   an upstream bug drops last_login_days for many records, and some malformed requests arrive
  week 6   usage dips (sessions per week fall)
"""
import math
import random

PLANS = {'basic': 9.0, 'plus': 19.0, 'pro': 39.0}
COUNTRIES = ['US', 'UK', 'DE', 'IN', 'BR']
PAYMENTS = ['card', 'paypal', 'invoice']


def _customer(rng, week):
    plan = rng.choices(list(PLANS), weights=[0.5, 0.35, 0.15])[0]
    fee = PLANS[plan] * rng.uniform(0.9, 1.1) * (1.25 if week >= 3 else 1.0)
    countries = COUNTRIES + (['MX'] if week >= 4 else [])
    weights = [0.35, 0.2, 0.15, 0.15, 0.15] + ([0.25] if week >= 4 else [])
    sessions = max(0.0, rng.gauss(6.0 if week < 6 else 4.0, 3.0))
    record = {
        'tenure_months': int(min(72, rng.expovariate(1 / 14))),
        'monthly_fee': round(fee, 2),
        'plan': plan,
        'country': rng.choices(countries, weights=weights)[0],
        'sessions_per_week': round(sessions, 1),
        'support_tickets': min(10, int(rng.expovariate(1 / 0.8))),
        'payment_method': rng.choices(PAYMENTS, weights=[0.6, 0.3, 0.1])[0],
        'last_login_days': min(90, int(rng.expovariate(1 / (4 + 30 / (1 + sessions))))),
    }
    if week == 5 and rng.random() < 0.45:
        record['last_login_days'] = None  # the upstream bug
    # The true (unknown to the model) churn process.
    z = (
        -1.0
        - 0.045 * record['tenure_months']
        + 0.05 * (record['monthly_fee'] - 15)
        - 0.28 * record['sessions_per_week']
        + 0.45 * record['support_tickets']
        + 0.03 * (record['last_login_days'] or 0)
        + {'card': 0.0, 'paypal': 0.2, 'invoice': 0.6}[record['payment_method']]
        + (0.4 if record['plan'] == 'basic' else 0.0)
    )
    record['churned'] = int(rng.random() < 1 / (1 + math.exp(-z)))
    return record


def generate_customers(n, seed=0, week=0):
    """n customers (dicts with a 'churned' label) for the given week of traffic."""
    rng = random.Random(seed * 1000 + week)
    return [_customer(rng, week) for _ in range(n)]


def malformed_requests(n, seed=0):
    """Broken records like a buggy client sends: wrong types, impossible values, missing fields."""
    rng = random.Random(seed)
    broken = []
    for i in range(n):
        r = _customer(rng, 5)
        r.pop('churned')
        kind = i % 4
        if kind == 0:
            r['monthly_fee'] = -abs(r['monthly_fee'])
        elif kind == 1:
            r['tenure_months'] = 'twelve'
        elif kind == 2:
            r.pop('plan')
        else:
            r['country'] = 'Atlantis'
        broken.append(r)
    return broken
