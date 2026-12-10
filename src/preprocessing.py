import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Absolute path so scripts work no matter which folder they are launched from
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
SETTINGS = ["setting_1", "setting_2", "setting_3"]  # altitude, Mach number, throttle (TRA): the operating condition

def load_cmapss_data(data_path):
    """Loads the raw txt file and assigns the standard CMAPSS column names."""
    columns = ['unit', 'cycles', 'setting_1', 'setting_2', 'setting_3']
    columns += [f'sensor_{i}' for i in range(1, 22)]
    
    # The CMAPSS .txt files values are separated by spaces
    df = pd.read_csv(data_path, sep=r'\s+', header=None, names=columns)
    return df

def load_and_combine_datasets(primary_dataset, extra_datasets, data_dir=None, verbose=True):
    """
    Loads a primary CMAPSS dataset and concatenates any extra datasets into one dataframe.
    Unit IDs from each extra dataset are offset to avoid collisions with prior units.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    primary_path = os.path.join(data_dir, f"train_{primary_dataset}.txt")
    combined_df = load_cmapss_data(primary_path)
    combined_df['dataset'] = primary_dataset

    for extra_name in extra_datasets:
        extra_path = os.path.join(data_dir, f"train_{extra_name}.txt")
        if not os.path.exists(extra_path):
            raise FileNotFoundError(f"Extra dataset not found at {extra_path}. Please download it first.")

        extra_df = load_cmapss_data(extra_path)
        extra_df['dataset'] = extra_name

        # Offset unit IDs so they don't collide with any already-loaded units
        unit_offset = combined_df['unit'].max()
        extra_df['unit'] = extra_df['unit'] + unit_offset

        combined_df = pd.concat([combined_df, extra_df], ignore_index=True)
        if verbose:
            print(f"  Merged {extra_name}: added {extra_df['unit'].nunique()} engines (units {unit_offset + 1}–{combined_df['unit'].max()})")

    return combined_df


def add_rul(df, max_rul_cap=125):
    """Calculates Remaining Useful Life (RUL) for training data."""
    # Get the maximum number of cycles for each engine
    max_cycles = df.groupby('unit')['cycles'].max().reset_index()
    max_cycles.columns = ['unit', 'max_cycles']
    
    # Merge max cycles back into our dataframe
    df = df.merge(max_cycles, on='unit', how='left')
    
    # Calculate RUL: (Max Cycles) - (Current Cycle)
    df['rul'] = df['max_cycles'] - df['cycles']
    df = df.drop(columns=['max_cycles'])
    
    # Piecewise linear degradation: Cap RUL at max_rul_cap (e.g., 125)
    # This prevents the model from attempting to predict RUL when the engine is practically perfectly healthy
    if max_rul_cap:
        df['rul'] = df['rul'].clip(upper=max_rul_cap)
        
    return df

def normalize_features(train_df, test_df, feature_cols):
    """Normalizes the sensor data to be between 0 and 1."""
    scaler = MinMaxScaler()
    
    # We strictly fit only on training data to prevent data leakage!
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    
    # Then transform the test data
    if test_df is not None:
        test_df[feature_cols] = scaler.transform(test_df[feature_cols])
        
    return train_df, test_df, scaler

class ConditionScaler:
    """
    Normalizes each sensor within its operating condition, fitted on training engines only.

    FD002 and FD004 switch between six flight conditions (altitude, Mach, throttle), and a sensor's
    normal value depends far more on the condition than on wear. Subtracting each condition's mean
    and dividing by its standard deviation leaves the wear signal. FD001 and FD003 fly only the
    sea-level condition, which is also one of the six, so all four datasets share one scale.

    transform() takes the raw columns (SETTINGS + sensors) and returns the model inputs: the
    normalized sensors, then a one-hot code of the condition. Conditions are found by rounding the
    settings (they sit on exact values plus tiny noise); new rows go to the nearest condition.
    """

    def __init__(self, sensors, min_share=0.005):
        self.sensors = list(sensors)
        self.min_share = min_share

    @property
    def raw_columns(self):
        return SETTINGS + self.sensors

    @property
    def output_names(self):
        return self.sensors + [f"condition_{k}" for k in range(len(self.centroids_))]

    def fit(self, df):
        settings = df[SETTINGS].to_numpy(np.float64)
        keys = np.round(settings / [1.0, 0.01, 1.0]) + 0.0  # + 0.0 turns -0.0 into 0.0
        groups, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        keep = counts >= self.min_share * len(df)  # ignore rare rounding artefacts
        centroids = np.array([settings[inverse.ravel() == g].mean(axis=0) for g in np.flatnonzero(keep)])
        self.centroids_ = centroids[np.lexsort(centroids.T[::-1])]  # stable order: by altitude, Mach, throttle
        self.setting_scale_ = np.maximum(settings.max(axis=0) - settings.min(axis=0), 1e-3)
        cond = self.condition(df)
        values = df[self.sensors].to_numpy(np.float64)
        self.mean_ = np.array([values[cond == k].mean(axis=0) for k in range(len(self.centroids_))])
        std = np.array([values[cond == k].std(axis=0) for k in range(len(self.centroids_))])
        self.std_ = np.where(std > 1e-8, std, 1.0)  # a sensor flat in a condition carries no signal there
        self.n_features_in_ = len(self.raw_columns)
        return self

    def condition(self, df):
        """Index of the nearest operating condition for each row."""
        s = (np.asarray(df[SETTINGS], dtype=np.float64) / self.setting_scale_)[:, None, :]
        return np.argmin((((self.centroids_ / self.setting_scale_)[None] - s) ** 2).sum(axis=2), axis=1)

    def transform(self, df):
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(np.asarray(df, dtype=np.float64).reshape(-1, self.n_features_in_), columns=self.raw_columns)
        cond = self.condition(df)
        z = (df[self.sensors].to_numpy(np.float64) - self.mean_[cond]) / self.std_[cond]
        return np.hstack([z, np.eye(len(self.centroids_))[cond]]).astype(np.float32)


def raw_columns(data_cfg):
    """Columns of the raw sensor file the model needs."""
    if data_cfg.get('normalization', 'minmax') == 'condition':
        return SETTINGS + list(data_cfg['sensors'])
    return list(data_cfg['features'])


def fit_scaler(train_df, data_cfg):
    """The scaler named by the config, fitted on training engines only."""
    if data_cfg.get('normalization', 'minmax') == 'condition':
        return ConditionScaler(data_cfg['sensors']).fit(train_df)
    return MinMaxScaler().fit(train_df[data_cfg['features']])


def input_names(scaler, raw_cols):
    """Names of the model's input channels (what the scaler outputs)."""
    return list(scaler.output_names) if hasattr(scaler, 'output_names') else list(raw_cols)


def scaled_frame(df, scaler, raw_cols):
    """unit, cycles, (dataset, rul) and the scaled model inputs of one set of engines."""
    names = input_names(scaler, raw_cols)
    keep = [c for c in ('unit', 'cycles', 'dataset', 'rul') if c in df.columns]
    out = df[keep].copy()
    out[names] = scaler.transform(df[raw_cols])
    return out, names


def split_engines(df, seed, val_frac=0.1, cal_frac=0.1):
    """
    Train / validation / calibration split by engine, separately inside each dataset, so every
    dataset keeps the same proportions. Validation drives early stopping and model choice;
    calibration engines are kept for the ensemble's blend weight and RUL range.
    """
    rng = np.random.RandomState(seed)
    parts = {'train': [], 'val': [], 'cal': []}
    for name in sorted(df['dataset'].unique()) if 'dataset' in df.columns else [None]:
        units = np.array(sorted((df if name is None else df[df['dataset'] == name])['unit'].unique()))
        rng.shuffle(units)
        n_val, n_cal = int(round(len(units) * val_frac)), int(round(len(units) * cal_frac))
        parts['val'] += list(units[:n_val])
        parts['cal'] += list(units[n_val:n_val + n_cal])
        parts['train'] += list(units[n_val + n_cal:])
    return {k: df[df['unit'].isin(v)].copy() for k, v in parts.items()}


def create_sequences(df, sequence_length, feature_cols, target_col='rul'):
    """Extracts sliding-window sequences from the dataframe."""
    X, y = [], []
    
    # We must isolate each engine unit so we don't accidentally create a sequence 
    # where the final cycle of engine 1 runs into the first cycle of engine 2
    for unit_id in df['unit'].unique():
        unit_df = df[df['unit'] == unit_id]
        
        # Extract the raw numpy values
        features = unit_df[feature_cols].values
        targets = unit_df[target_col].values
        
        # Slide a window of length 'sequence_length' over the data
        for i in range(len(unit_df) - sequence_length + 1):
            X.append(features[i: i + sequence_length])
            y.append(targets[i + sequence_length - 1])
            
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
