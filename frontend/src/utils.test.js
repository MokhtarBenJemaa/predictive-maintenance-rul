import { describe, expect, it } from 'vitest';
import { configLabel, fmtRange, inRange, modelName, parseCycles, toCsv } from './utils.js';

const FEATURES = ['setting_1', 'sensor_2', 'sensor_11'];

describe('parseCycles', () => {
  it('parses rows in order and ignores extra columns, spaces and blank lines', () => {
    const text = 'unit, setting_1 ,sensor_2,sensor_11,extra\n1,0.001,642.5,47.4,x\n\n1,0.002,642.9,47.6,y\n';
    expect(parseCycles(text, FEATURES)).toEqual({
      cycles: [
        { setting_1: 0.001, sensor_2: 642.5, sensor_11: 47.4 },
        { setting_1: 0.002, sensor_2: 642.9, sensor_11: 47.6 },
      ],
    });
  });

  it('accepts semicolon and tab separators', () => {
    expect(parseCycles('setting_1;sensor_2;sensor_11\n0;1;2', FEATURES).cycles).toHaveLength(1);
    expect(parseCycles('setting_1\tsensor_2\tsensor_11\n0\t1\t2', FEATURES).cycles).toHaveLength(1);
  });

  it('reports missing columns', () => {
    expect(parseCycles('setting_1,sensor_2\n0,1', FEATURES).error).toMatch(/Missing column\(s\): sensor_11/);
  });

  it('reports the row with a non-numeric or empty value', () => {
    expect(parseCycles('setting_1,sensor_2,sensor_11\n0,1,2\n0,abc,2', FEATURES).error).toMatch(/Row 3: "sensor_2"/);
    expect(parseCycles('setting_1,sensor_2,sensor_11\n0,,2', FEATURES).error).toMatch(/Row 2: "sensor_2"/);
  });

  it('needs a header and at least one cycle', () => {
    expect(parseCycles('setting_1,sensor_2,sensor_11', FEATURES).error).toBeTruthy();
    expect(parseCycles('', FEATURES).error).toBeTruthy();
  });

  it('round-trips with toCsv', () => {
    const cycles = [{ setting_1: 0.5, sensor_2: 1, sensor_11: 2 }];
    expect(parseCycles(toCsv(cycles, FEATURES), FEATURES).cycles).toEqual(cycles);
  });
});

describe('configLabel', () => {
  it('names experiment configs and baselines', () => {
    expect(configLabel('cnn_lstm_w40_h64')).toBe('CNN-BiLSTM · window 40 · hidden 64');
    expect(configLabel('lstm_w30_h128')).toBe('LSTM · window 30 · hidden 128');
    expect(configLabel('baseline_gbm')).toBe('Gradient boosting (baseline)');
    expect(configLabel('something_else')).toBe('something_else');
  });
});

describe('model names', () => {
  it('names every model type and study configuration', () => {
    expect(modelName('transformer')).toBe('Transformer');
    expect(configLabel('transformer_w40_d128')).toBe('Transformer · window 40 · width 128');
    expect(configLabel('lstm_w30_h64')).toBe('LSTM · window 30 · hidden 64');
    expect(configLabel('cnn_lstm_w40_h64')).toBe('CNN-BiLSTM · window 40 · hidden 64');
  });
});

describe('ranges', () => {
  it('writes a range, open-ended when it has no upper end', () => {
    expect(fmtRange(7, 15)).toBe('7–15');
    expect(fmtRange(112, null)).toBe('≥ 112');
    expect(fmtRange(null, null)).toBe('');
  });

  it('tells whether a value is inside a range whose upper end may be open', () => {
    expect(inRange(8, 7, 15)).toBe(true);
    expect(inRange(16, 7, 15)).toBe(false);
    expect(inRange(400, 112, null)).toBe(true);
    expect(inRange(100, 112, null)).toBe(false);
    expect(inRange(10, null, null)).toBe(false);
  });
});
