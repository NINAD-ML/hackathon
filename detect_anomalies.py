import pandas as pd
import numpy as np
import json
import joblib
import warnings

warnings.filterwarnings('ignore')

# --- Configuration ---
DATASET_PATH = 'DataSet.csv'
FEATURES_FILE = 'best_features_v4.json'
MODEL_FILE = 'best_model_v4.pkl'
OUTPUT_FILE = 'identified_mules.csv'
TARGET_COLUMN_INDEX = -1

def main():
    print(f"Loading strict features from '{FEATURES_FILE}'...")
    with open(FEATURES_FILE, 'r') as f:
        best_features = json.load(f)
        
    print(f"Loading trained AI model from '{MODEL_FILE}'...")
    model = joblib.load(MODEL_FILE)
    
    print(f"Scanning '{DATASET_PATH}' for anomalies...")
    # Load dataset
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    
    # Store original data structure
    original_df = df.copy()
    
    # Preprocessing to match training (fill NAs, select numeric, etc)
    target_col = df.columns[TARGET_COLUMN_INDEX]
    X = df.drop(columns=[target_col])
    
    X = X.dropna(axis=1, how='all')
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(0)
    
    # Ensure all required features exist in the dataset
    missing_features = [f for f in best_features if f not in X.columns]
    if missing_features:
        print(f"Error: Missing features in dataset: {missing_features}")
        return
        
    # Isolate the exact 30 core features
    X_scan = X[best_features]
    
    print("Running anomaly detection across all accounts...")
    # Predict anomalies (1 = Mule, 0 = Normal)
    predictions = model.predict(X_scan)
    
    # Add prediction results to the original dataframe
    original_df['Is_Mule_Account'] = predictions
    
    # Filter for ONLY the anomalies
    anomalies_df = original_df[original_df['Is_Mule_Account'] == 1]
    
    num_total = len(df)
    num_anomalies = len(anomalies_df)
    
    print("\n" + "="*50)
    print("SCAN COMPLETE")
    print(f"Total Accounts Scanned: {num_total}")
    print(f"Mule Accounts Detected: {num_anomalies}")
    print("="*50)
    
    if num_anomalies > 0:
        # Simplify the output file to just the Account ID (Unnamed: 0), the prediction, and the 30 core features
        # so it's easy for the user to read and investigate.
        columns_to_export = ['Unnamed: 0', 'Is_Mule_Account'] + best_features
        export_df = anomalies_df[columns_to_export]
        
        export_df.to_csv(OUTPUT_FILE, index=False)
        print(f"\n-> Extracted {num_anomalies} anomalous accounts.")
        print(f"-> Saved full investigation report to '{OUTPUT_FILE}'")
    else:
        print("\n-> No anomalies detected in this dataset!")

if __name__ == "__main__":
    main()
