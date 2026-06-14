import pandas as pd
import json
import urllib.request
import urllib.error

# --- Configuration ---
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "deepseek-r1:8b"  # Change this if your local model is named differently (e.g. deepseek-r1:7b)
FEATURES_FILE = "top_10_features.json"
MULES_FILE = "identified_mules.csv"
NUM_ACCOUNTS_TO_TEST = 5

def query_deepseek(prompt):
    """Sends a prompt to the local Ollama instance and returns the JSON response."""
    
    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json"  # Forces DeepSeek to return structured JSON
    }
    
    req = urllib.request.Request(OLLAMA_ENDPOINT, json.dumps(data).encode('utf-8'), {'Content-Type': 'application/json'})
    
    try:
        response = urllib.request.urlopen(req)
        result = json.loads(response.read().decode('utf-8'))
        return result.get("response", "{}")
    except urllib.error.HTTPError as e:
        error_msg = e.read().decode('utf-8')
        print(f"\n[ERROR] Ollama returned an HTTP Error {e.code}.")
        print(f"Details: {error_msg}")
        print("Tip: If the error says 'model not found', make sure you have pulled the model (e.g., 'ollama pull deepseek-r1').")
        return None
    except urllib.error.URLError as e:
        print(f"\n[ERROR] Could not connect to Ollama. Is it running on {OLLAMA_ENDPOINT}?")
        print(f"Details: {e}")
        return None

def main():
    print("Initializing DeepSeek R1 Evaluator...")
    
    # 1. Load the Top 10 Features
    with open(FEATURES_FILE, 'r') as f:
        top_10_features = json.load(f)
        
    # 2. Load the identified mules
    try:
        df = pd.read_csv(MULES_FILE)
    except FileNotFoundError:
        print(f"Error: {MULES_FILE} not found. Please run the anomaly detector first.")
        return

    # Take a small batch
    test_batch = df.head(NUM_ACCOUNTS_TO_TEST)
    
    print(f"\nEvaluating {len(test_batch)} accounts using {OLLAMA_MODEL}...")
    print("=" * 80)
    
    for index, row in test_batch.iterrows():
        account_id = row['Unnamed: 0']
        
        # Build the feature summary for the prompt
        feature_summary = []
        for feature in top_10_features:
            val = row.get(feature, "N/A")
            feature_summary.append(f"- {feature}: {val}")
            
        feature_text = "\n".join(feature_summary)
        
        prompt = f"""You are a Senior Financial Fraud Analyst. 
Analyze the following core behavioral features for Account ID {account_id}:

{feature_text}

Based on these specific metrics, evaluate if this is a Suspicious Mule Account or a Legitimate Account.
Generate your response strictly as a JSON object with the following keys:
- "classification": "Suspicious" or "Legitimate"
- "risk_score": A number between 0 and 100
- "intelligent_alert": A 1-2 sentence explanation of why this account looks anomalous based on the features provided.

Only output valid JSON.
"""
        print(f"\nSending Account {account_id} to DeepSeek R1...")
        
        response_text = query_deepseek(prompt)
        
        if response_text is None:
            break # Stop if connection failed
            
        try:
            # Parse the LLM's JSON response
            llm_response = json.loads(response_text)
            print(f"  Classification : {llm_response.get('classification')}")
            print(f"  Risk Score     : {llm_response.get('risk_score')}/100")
            print(f"  Alert          : {llm_response.get('intelligent_alert')}")
        except json.JSONDecodeError:
            print("  [Warning] DeepSeek did not return strictly formatted JSON. Raw output:")
            print("  ", response_text)
            
    print("\n" + "=" * 80)
    print("Evaluation Complete!")

if __name__ == "__main__":
    main()
