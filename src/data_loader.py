import pandas as pd
import os

def load_data(file_path):
    """
    Loads and cleans the Placement dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
        
    df = pd.read_csv(file_path)
    
    # Clean up the single corrupted row with '0' as a string in categorical columns
    categorical_cols = ['Gender', 'CollegeTier', 'Stream', 'HistoryOfBacklogs', 'Hostel']
    for col in categorical_cols:
        if col in df.columns:
            df = df[df[col] != '0']
            
    # Standardize column naming if necessary (handling byte-order mark in StudentID if present)
    df.columns = [c.replace('\ufeff', '') for c in df.columns]
    
    return df
