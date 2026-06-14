import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def run_phase_7():
    print("Loading dataset...")
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    target_col = 'F3924'
    
    if target_col not in df.columns:
        print(f"Target column {target_col} not found!")
        return

    y = df[target_col]

    print("\n--- Phase 7: Deep Signal Hunting ---")

    print("\nTask 1: Business Features Crosstabs")
    business_features = ['F3886', 'F3889', 'F3890', 'F3891', 'F3892', 'F3893']
    for feat in business_features:
        if feat in df.columns:
            print(f"\n--- Feature: {feat} ---")
            ct = pd.crosstab(df[feat].fillna('MISSING'), y)
            if 1 not in ct.columns:
                ct[1] = 0
            if 0 not in ct.columns:
                ct[0] = 0
                
            ct['Total'] = ct[0] + ct[1]
            ct['Fraud %'] = (ct[1] / ct['Total']) * 100
            print(ct[['Total', 'Fraud %']].sort_values(by='Total', ascending=False))
        else:
            print(f"Feature {feat} not found.")

    print("\n" + "="*40)
    print("\nTask 2: Investigate F2230")
    if 'F2230' in df.columns:
        ct_2230 = pd.crosstab(df['F2230'].fillna('MISSING'), y)
        if 1 not in ct_2230.columns: ct_2230[1] = 0
        if 0 not in ct_2230.columns: ct_2230[0] = 0
        ct_2230['Total'] = ct_2230[0] + ct_2230[1]
        ct_2230['Fraud %'] = (ct_2230[1] / ct_2230['Total']) * 100
        print(ct_2230)
    else:
        print("Feature F2230 not found.")

    print("\n" + "="*40)
    print("\nTask 3: Mutual Information (Top 20)")
    # Keep numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    # Fill NAs to compute MI
    numeric_df = numeric_df.fillna(0)
    
    features = [c for c in numeric_df.columns if c != target_col]
    X = numeric_df[features]
    
    print(f"Calculating MI for {len(features)} numeric features. This might take a minute...")
    mi_scores = mutual_info_classif(X, y, random_state=42)
    
    mi_series = pd.Series(mi_scores, index=features).sort_values(ascending=False)
    print(mi_series.head(20))

    print("\n" + "="*40)
    print("\nTask 4: Individual ROC-AUC for organizer features")
    organizer_features = ['F115', 'F321', 'F527', 'F531', 'F670', 'F1692', 'F2082', 'F2122', 
                          'F2582', 'F2678', 'F2737', 'F2956', 'F3043', 'F3836', 'F3887', 
                          'F3889', 'F3891', 'F3894']
    
    auc_results = {}
    for feat in organizer_features:
        if feat in df.columns:
            series = df[feat].copy()
            
            # If categorical, label encode it
            if series.dtype == 'object':
                series = series.astype(str)
                le = LabelEncoder()
                series = le.fit_transform(series)
            
            series = series.fillna(0)
            
            try:
                auc = roc_auc_score(y, series)
                # We care about signal strength, so if auc < 0.5, we take 1 - auc
                if auc < 0.5:
                    auc = 1 - auc
                auc_results[feat] = auc
            except Exception as e:
                auc_results[feat] = f"Error: {e}"
        else:
            auc_results[feat] = "Not Found"
            
    # Sort and print
    sorted_auc = sorted([(k, v) for k, v in auc_results.items() if isinstance(v, float)], key=lambda x: x[1], reverse=True)
    for feat, auc in sorted_auc:
        print(f"{feat}: {auc:.4f}")
        
    for feat, auc in auc_results.items():
        if not isinstance(auc, float):
            print(f"{feat}: {auc}")

if __name__ == "__main__":
    run_phase_7()
