import { describe, expect, it } from 'vitest';
import { fmt, pct, signed } from '../src/lib/format';

describe('number formats', () => {
  it('never shows a minus sign on zero', () => {
    expect(fmt(-0, 3)).toBe('0.000');
    expect(fmt(-1e-9, 2)).toBe('0.00');
    expect(pct(-1e-9)).toBe('0.0%');
    expect(signed(-1e-9)).toBe('0.00');
    expect(signed(1e-9)).toBe('0.00');
  });

  it('keeps the sign of everything else', () => {
    expect(fmt(-0.004, 3)).toBe('-0.004');
    expect(fmt(-1234.5, 1)).toBe('-1,234.5');
    expect(pct(-0.125)).toBe('-12.5%');
    expect(signed(0.5)).toBe('+0.50');
    expect(signed(-0.5)).toBe('−0.50');
  });
});
