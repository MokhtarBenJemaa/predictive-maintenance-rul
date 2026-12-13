import { describe, expect, it } from 'vitest';
import { checkCycles, formatPrediction, roundHalfEven } from './browserModel.js';

// the shape of data/predict.json (app/export_static.py)
const META = {
  model: 'model.onnx', features: ['setting_1', 'sensor_2'], sequence_length: 40, max_cycles: 3,
  thresholds: { critical: 30, warning: 60 }, typical_error: 9.0,
};

describe('in-browser prediction answers like POST /api/predict', () => {
  it('rounds like Python', () => {
    expect([2.5, 3.5, -2.5, 12.4, 12.6, 0.5].map(roundHalfEven)).toEqual([2, 4, -2, 12, 13, 0]);
  });

  it('applies the same request checks', () => {
    const ok = { setting_1: 0.001, sensor_2: '642.5' };
    expect(Array.from(checkCycles({ cycles: [ok, { setting_1: 1, sensor_2: 2 }] }, META))).toEqual([0.001, 642.5, 1, 2]);
    expect(() => checkCycles({ sensor_2: 1 }, META)).toThrow('Body must be');
    expect(() => checkCycles({ cycles: [] }, META)).toThrow('non-empty list');
    expect(() => checkCycles({ cycles: [ok, ok, ok, ok] }, META)).toThrow('At most 3 cycles');
    expect(() => checkCycles({ cycles: [{ setting_1: 0 }] }, META)).toThrow("Missing feature: 'sensor_2'");
    expect(() => checkCycles({ cycles: [{ ...ok, sensor_2: 'abc' }] }, META)).toThrow('Invalid value');
    expect(() => checkCycles({ cycles: [{ ...ok, sensor_2: null }] }, META)).toThrow('Invalid value');
    expect(() => checkCycles({ cycles: [{ ...ok, sensor_2: Infinity }] }, META)).toThrow('finite');
  });

  it('shapes the answer: range, open-ended range, no range, status and short-history warning', () => {
    const full = formatPrediction([42.5, 30.2, 61.7], 50, META);
    expect(full).toEqual({ rul: 42, rul_low: 30, rul_high: 62, rul_raw: 42.5, status: 'warning', cycles_received: 50,
      cycles_used: 40, typical_error: 9.0 });
    const open = formatPrediction([118.3, 96.1, Infinity], 1, META);
    expect(open.rul_high).toBeNull();
    expect(open.status).toBe('healthy');
    expect(open.warning).toMatch(/^Only 1 cycle\(s\) given; the model reads 40\./);
    const noRange = formatPrediction([-3.2, NaN, NaN], 40, META);
    expect(noRange.rul).toBe(0);
    expect(noRange.status).toBe('critical');
    expect('rul_low' in noRange || 'warning' in noRange).toBe(false);
  });
});
