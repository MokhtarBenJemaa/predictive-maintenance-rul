// The four NASA C-MAPSS test sets (Saxena et al., 2008).
// Which channels the model uses comes from the API (/api/health), not from here.

export const DATASETS = ['FD001', 'FD002', 'FD003', 'FD004'];

export const DATASET_FACTS = {
  FD001: { conditionsText: 'one flight condition (sea level)', faults: 'high-pressure compressor' },
  FD002: { conditionsText: 'six flight conditions', faults: 'high-pressure compressor' },
  FD003: { conditionsText: 'one flight condition (sea level)', faults: 'high-pressure compressor and fan' },
  FD004: { conditionsText: 'six flight conditions', faults: 'high-pressure compressor and fan' },
};
