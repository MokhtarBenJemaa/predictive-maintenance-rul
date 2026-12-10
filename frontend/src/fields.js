// CMAPSS channel metadata (Saxena et al., 2008). `nominal` = FD001 training-set median.
// Which channels the model actually uses comes from the API (/api/health), not from here.

export const SETTING_FIELDS = [
  { id: 'setting_1', label: 'Operational setting 1 (altitude)', unit: '—', nominal: '0.0000' },
  { id: 'setting_2', label: 'Operational setting 2 (Mach number)', unit: '—', nominal: '0.0000' },
  { id: 'setting_3', label: 'Operational setting 3 (throttle resolver angle)', unit: '—', nominal: '100' },
];

export const TEMP_PRESSURE_SENSORS = [
  { id: 'sensor_1', label: 'Total temp, fan inlet (T2)', unit: '°R', nominal: '518.67' },
  { id: 'sensor_2', label: 'Total temp, LPC outlet (T24)', unit: '°R', nominal: '642.64' },
  { id: 'sensor_3', label: 'Total temp, HPC outlet (T30)', unit: '°R', nominal: '1590.10' },
  { id: 'sensor_4', label: 'Total temp, LPT outlet (T50)', unit: '°R', nominal: '1408.04' },
  { id: 'sensor_5', label: 'Pressure, fan inlet (P2)', unit: 'psia', nominal: '14.62' },
  { id: 'sensor_6', label: 'Total pressure, bypass duct (P15)', unit: 'psia', nominal: '21.61' },
  { id: 'sensor_7', label: 'Total pressure, HPC outlet (P30)', unit: 'psia', nominal: '553.44' },
  { id: 'sensor_8', label: 'Physical fan speed (Nf)', unit: 'rpm', nominal: '2388.09' },
  { id: 'sensor_9', label: 'Physical core speed (Nc)', unit: 'rpm', nominal: '9060.66' },
  { id: 'sensor_10', label: 'Engine pressure ratio (EPR)', unit: '—', nominal: '1.30' },
  { id: 'sensor_11', label: 'Static pressure, HPC outlet (Ps30)', unit: 'psia', nominal: '47.51' },
];

export const FLOW_BLEED_SENSORS = [
  { id: 'sensor_12', label: 'Fuel flow / Ps30 ratio (phi)', unit: 'pps/psi', nominal: '521.48' },
  { id: 'sensor_13', label: 'Corrected fan speed (NRf)', unit: 'rpm', nominal: '2388.09' },
  { id: 'sensor_14', label: 'Corrected core speed (NRc)', unit: 'rpm', nominal: '8140.54' },
  { id: 'sensor_15', label: 'Bypass ratio (BPR)', unit: '—', nominal: '8.4389' },
  { id: 'sensor_16', label: 'Burner fuel-air ratio (farB)', unit: '—', nominal: '0.03' },
  { id: 'sensor_17', label: 'Bleed enthalpy (htBleed)', unit: '—', nominal: '393' },
  { id: 'sensor_18', label: 'Demanded fan speed (Nf_dmd)', unit: 'rpm', nominal: '2388' },
  { id: 'sensor_19', label: 'Demanded corrected fan speed', unit: 'rpm', nominal: '100.00' },
  { id: 'sensor_20', label: 'HPT coolant bleed (W31)', unit: 'lbm/s', nominal: '38.83' },
  { id: 'sensor_21', label: 'LPT coolant bleed (W32)', unit: 'lbm/s', nominal: '23.2979' },
];

export const ALL_FIELDS = [...SETTING_FIELDS, ...TEMP_PRESSURE_SENSORS, ...FLOW_BLEED_SENSORS];
export const FIELD_BY_ID = Object.fromEntries(ALL_FIELDS.map((f) => [f.id, f]));

export const DATASETS = ['FD001', 'FD002', 'FD003', 'FD004'];

export const DATASET_FACTS = {
  FD001: { conditions: 'One (sea level)', conditionsText: 'one operating condition (sea level)', faults: 'HPC degradation' },
  FD002: { conditions: 'Six', conditionsText: 'six operating conditions', faults: 'HPC degradation' },
  FD003: { conditions: 'One (sea level)', conditionsText: 'one operating condition (sea level)', faults: 'HPC + fan degradation' },
  FD004: { conditions: 'Six', conditionsText: 'six operating conditions', faults: 'HPC + fan degradation' },
};

// Categorical series colors, validated (dataviz validate_palette.js, dark surface #131A2A).
// Kept apart from the status colors (green / amber / red), which only ever mean engine state.
export const SERIES_COLORS = ['#3B82F6', '#E24D8B', '#8B5CF6'];
export const PREDICTED_COLOR = '#3B82F6';
export const TRUE_COLOR = '#E76624';
