import { describe, expect, it } from 'vitest';
import { coverage, fitSmoothing, forecast, mae, makeSeries, maseScale } from '@/lib/ml/timeseries';
import { Random } from '@/lib/random';

const P = { alpha: 0.3, beta: 0.2, gamma: 0.2 };

describe('forecasting', () => {
  it('gives the textbook baselines', () => {
    const y = Array.from({ length: 30 }, (_, t) => t * 2 + (t % 12));
    const naive = forecast(y, 'naive', P, 3);
    expect(naive.forecast).toEqual([y[29], y[29], y[29]]);
    expect(naive.fitted[5]).toBe(y[4]);
    const snaive = forecast(y, 'snaive', P, 14);
    expect(snaive.forecast.slice(0, 12)).toEqual(y.slice(18, 30));
    expect(snaive.forecast[12]).toBe(y[18]);
  });

  it('reduces to the naive forecast when alpha is 1', () => {
    const y = makeSeries('walk', 40, 3, new Random(4));
    const ses = forecast(y, 'ses', { alpha: 1, beta: 0, gamma: 0 }, 5);
    expect(ses.forecast.every((v) => Math.abs(v - y[39]) < 1e-12)).toBe(true);
    for (let t = 1; t < 40; t++) expect(ses.fitted[t]).toBeCloseTo(y[t - 1], 12);
  });

  it('continues a perfect line with Holt and a perfect seasonal pattern with Holt-Winters', () => {
    const line = Array.from({ length: 20 }, (_, t) => 2 + 3 * t);
    const holt = forecast(line, 'holt', P, 4);
    holt.forecast.forEach((v, i) => expect(v).toBeCloseTo(2 + 3 * (20 + i), 9));
    expect(holt.sigma).toBeCloseTo(0, 12);
    const seasonal = Array.from({ length: 60 }, (_, t) => 50 + 0.5 * t + 10 * Math.sin((2 * Math.PI * t) / 12));
    const hw = forecast(seasonal, 'hw', P, 12);
    hw.forecast.forEach((v, i) => expect(v).toBeCloseTo(50 + 0.5 * (60 + i) + 10 * Math.sin((2 * Math.PI * (60 + i)) / 12), 9));
  });

  it('widens prediction intervals with the horizon, as the variance formula says', () => {
    const y = makeSeries('level', 60, 3, new Random(1));
    const f = forecast(y, 'ses', { alpha: 0.4, beta: 0, gamma: 0 }, 6);
    const widths = f.upper.map((u, i) => u - f.lower[i]);
    for (let k = 1; k < 6; k++) expect(widths[k]).toBeGreaterThan(widths[k - 1]);
    // Var at horizon k is sigma^2 (1 + (k - 1) alpha^2) for simple exponential smoothing.
    expect(widths[3] / widths[0]).toBeCloseTo(Math.sqrt(1 + 3 * 0.16), 9);
    const walk = forecast(y, 'naive', P, 4);
    const w = walk.upper.map((u, i) => u - walk.lower[i]);
    expect(w[3] / w[0]).toBeCloseTo(2, 9);
  });

  it('fits weights that beat a poor guess and finds the right model for seasonal data', () => {
    const y = makeSeries('seasonal', 72, 3, new Random(7)).slice(0, 60);
    const fitted = fitSmoothing(y, 'hw');
    expect(forecast(y, 'hw', fitted, 1).sse).toBeLessThanOrEqual(forecast(y, 'hw', { alpha: 0.9, beta: 0.9, gamma: 0.9 }, 1).sse);
    const test = makeSeries('seasonal', 72, 3, new Random(7)).slice(60);
    const hwErr = mae(test, forecast(y, 'hw', fitted, 12).forecast);
    const sesErr = mae(test, forecast(y, 'ses', fitSmoothing(y, 'ses'), 12).forecast);
    expect(hwErr).toBeLessThan(sesErr);
    expect(hwErr / maseScale(y)).toBeLessThan(1);
  });

  it('computes accuracy measures', () => {
    expect(mae([1, 2, 3], [2, 2, 5])).toBeCloseTo(1, 12);
    expect(maseScale([1, 2, 4, 7], 1)).toBeCloseTo(2, 12);
    expect(coverage([1, 5, 3], [0, 0, 4], [2, 4, 6])).toBeCloseTo(1 / 3, 12);
  });
});
