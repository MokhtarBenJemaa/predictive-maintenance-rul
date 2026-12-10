import { describe, expect, it } from 'vitest';
import { staticPath, withDataset } from './api.js';

describe('static demo paths', () => {
  it('maps every API read to the JSON file app/export_static.py writes', () => {
    expect(staticPath('/health')).toBe('/data/health.json');
    expect(staticPath(withDataset('/fleet', 'FD002'))).toBe('/data/fleet-FD002.json');
    expect(staticPath(withDataset('/metrics', 'FD004'))).toBe('/data/metrics-FD004.json');
    expect(staticPath(withDataset('/engines/31', 'FD003'))).toBe('/data/engines/FD003/31.json');
    expect(staticPath('/fleet')).toBe('/data/fleet-FD001.json'); // no dataset: the default test set
  });
});
