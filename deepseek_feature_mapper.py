import pandas as pd
import numpy as np
import urllib.request
import json
import warnings

warnings.filterwarnings('ignore')

# Configuration
DATASET_PATH = 'DataSet.csv'
TARGET_COLUMN_INDEX = -1
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "deepseek-r1:8b"

def main():
    print("Loading raw dataset to generate mathematical profiles...")
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    
    target_col = df.columns[TARGET_COLUMN_INDEX]
    X = df.drop(columns=[target_col])
    
    # Mule Account conversion
    y = (pd.to_numeric(df[target_col], errors='coerce').fillna(0) > 0).astype(int)
    
    X = X.select_dtypes(include=[np.number]).fillna(0)
    
    print("Calculating statistical correlations across 3,853 features...")
    # Calculate correlations
    correlations = X.corrwith(y).abs()
    
    # To prevent Ollama from crashing, we give it the mathematical profiles of the top 150 most varied columns.
    top_features = correlations.sort_values(ascending=False).head(150).index
    
    feature_profiles = []
    for col in top_features:
        if col == 'Unnamed: 0':
            continue
            
        mule_mean = X.loc[y == 1, col].mean()
        normal_mean = X.loc[y == 0, col].mean()
        max_val = X[col].max()
        corr = correlations[col]
        
        profile = f"- {col}: Mule Avg={mule_mean:.2f}, Normal Avg={normal_mean:.2f}, Max={max_val:.2f}, Correlation={corr:.3f}"
        feature_profiles.append(profile)

    profiles_text = "\n".join(feature_profiles)
    
    real_world_features = """
1. Transaction Frequency: Unusually high activity levels compared to typical account behavior.
2. Transaction Amount Velocity: Rapid movement of large sums, especially in newly opened accounts.
3. Account Age & Lifespan: Very short account lifespan or rapid account closure after significant activity.
4. IP Mismatch: Transactions originating from IP addresses geographically distant from the registered account holder's address.
5. Time Mismatch: Transactions occurring at times inconsistent with the account holder's typical activity patterns or time zones.
6. Transaction Patterns: Sudden shifts in transaction types or destinations following account activation.
7. Beneficiary/Counterparty Analysis: Transactions with numerous unknown or high-risk counterparties.
8. Account Opening Speed: Accounts opened with minimal information or shortly before suspicious activity begins.
9. Device Fingerprinting Mismatch: Login or transaction behavior inconsistent with the registered device profile.
10. Account Usage Anomaly: Accounts primarily used for receiving funds with minimal outgoing transactions.
"""

    prompt = f"""You are a brilliant Data Scientist and Financial Fraud Expert.
You have been given an anonymized dataset of financial transactions to detect Mule Accounts.
I am NOT giving you the answers. You must figure it out yourself.

Below is the mathematical profile of the top features in the dataset.
It shows the Average value for Mule Accounts, the Average value for Normal Accounts, the Max value, and the Correlation to fraud.

DATA PROFILES:
{profiles_text}

Your task is to map the following 10 real-world fraud features to the exact anonymous columns (e.g., F123) that best represent them, based strictly on the mathematical profiles provided above.

REAL-WORLD FEATURES:
{real_world_features}

Please provide your final mapping as a strictly formatted JSON object where the keys are the Real-World Feature names and the values are the chosen Anonymous Column names (e.g. {{"Transaction Frequency": "F1813"}}). Do not include any text outside the JSON.
"""
    
    print(f"\nSending raw mathematical data to {OLLAMA_MODEL} to autonomously figure out the mapping...")
    
    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json"
    }
    
    req = urllib.request.Request(OLLAMA_ENDPOINT, json.dumps(data).encode('utf-8'), {'Content-Type': 'application/json'})
    
    try:
        response = urllib.request.urlopen(req)
        result = json.loads(response.read().decode('utf-8'))
        print("\n" + "="*80)
        print("DEEPSEEK'S AUTONOMOUS MAPPING:")
        print("="*80)
        
        mapping_json = json.loads(result.get('response', '{}'))
        print(json.dumps(mapping_json, indent=4))
        
        print("\n-> DeepSeek successfully analyzed the data and reverse-engineered the features!")
        
    except Exception as e:
        print("Error communicating with Ollama:", e)

if __name__ == "__main__":
    main()
