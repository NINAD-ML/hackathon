import pandas as pd
import numpy as np
import urllib.request
import json
import warnings

warnings.filterwarnings('ignore')

OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "deepseek-r1:8b"
DATASET_PATH = 'DataSet.csv'

def main():
    print("Loading the dataset to feed to DeepSeek...")
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    
    target_col = df.columns[-1]
    X = df.drop(columns=[target_col])
    # Convert target to binary (Mule vs Normal)
    y = (pd.to_numeric(df[target_col], errors='coerce').fillna(0) > 0).astype(int)
    
    X = X.select_dtypes(include=[np.number]).fillna(0)
    
    print("Calculating dataset statistics so DeepSeek can analyze it...")
    correlations = X.corrwith(y).abs()
    
    # We pass the top 300 most varied features to DeepSeek so it has a massive pool of data
    # to autonomously select the absolute top 30 from.
    top_features = correlations.sort_values(ascending=False).head(300).index
    
    feature_profiles = []
    for col in top_features:
        if col == 'Unnamed: 0':
            continue
        mule_mean = X.loc[y == 1, col].mean()
        normal_mean = X.loc[y == 0, col].mean()
        corr = correlations[col]
        profile = f"- {col}: Mule Avg = {mule_mean:.2f}, Normal Avg = {normal_mean:.2f}, Correlation To Fraud = {corr:.3f}"
        feature_profiles.append(profile)

    profiles_text = "\n".join(feature_profiles)

    prompt = f"""You are an expert Data Scientist and Banking Fraud Investigator.
I am providing you with the mathematical profiles of the features from our anonymized dataset of financial transactions.
It shows the Average value for Mule Accounts, the Average value for Normal Accounts, and the mathematical Correlation to fraud for each feature.

RAW DATASET PROFILES:
{profiles_text}

Based ENTIRELY on analyzing the dataset profiles provided above, please autonomously select the TOP 30 most predictive features (e.g. F123) for detecting mule accounts.
List the 30 features clearly and briefly explain your reasoning for why the data proves they are the best.
"""

    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True # Streaming so you can watch DeepSeek type it out
    }
    
    req = urllib.request.Request(OLLAMA_ENDPOINT, json.dumps(data).encode('utf-8'), {'Content-Type': 'application/json'})
    
    print(f"\nFeeding the dataset directly to {OLLAMA_MODEL} and asking it to extract the Top 30 features...\n")
    print("-" * 80)
    
    try:
        response = urllib.request.urlopen(req)
        # Read the streaming response
        for line in response:
            if line:
                chunk = json.loads(line.decode('utf-8'))
                print(chunk.get("response", ""), end="", flush=True)
                
        print("\n" + "-" * 80)
    except Exception as e:
        print("\nError communicating with Ollama:", e)

if __name__ == "__main__":
    main()
