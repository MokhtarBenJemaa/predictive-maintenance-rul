import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Absolute path so scripts work no matter which folder they are launched from
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")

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

    for extra_name in extra_datasets:
        extra_path = os.path.join(data_dir, f"train_{extra_name}.txt")
        if not os.path.exists(extra_path):
            raise FileNotFoundError(f"Extra dataset not found at {extra_path}. Please download it first.")

        extra_df = load_cmapss_data(extra_path)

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
