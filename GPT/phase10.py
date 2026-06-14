import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def run_phase_10():
    print("Loading dataset...")
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    target = 'F3924'
    
    print("\n" + "="*50)
    print("PART 1: DEEP DIVE INTO F3912")
    print("="*50)
    
    f3912 = 'F3912'
    
    fraud_df = df[df[target] == 1]
    normal_df = df[df[target] == 0]
    
    if f3912 in df.columns:
        print("\n1. Describe by class (count, mean, std, min, 25%, 50%, 75%, max):")
        print(df.groupby(target)[f3912].describe())
        
        print("\n2. Value counts (Top 20):")
        print(df[f3912].value_counts(dropna=False).head(20))
        
        print(f"\n3. Unique values (nunique): {df[f3912].nunique(dropna=False)}")
        print(f"   Missing %: {(df[f3912].isnull().sum() / len(df)) * 100:.2f}%")
        
        print("\n4. Range Comparison:")
        print(f"Normal Min: {normal_df[f3912].min()} | Normal Max: {normal_df[f3912].max()}")
        print(f"Fraud Min:  {fraud_df[f3912].min()} | Fraud Max:  {fraud_df[f3912].max()}")
    else:
        print(f"{f3912} not found.")

    print("\n" + "="*50)
    print("PART 2: INVESTIGATE SUSPICIOUS CLUSTER")
    print("="*50)
    
    cluster_features = [
        'F3799', 'F3800', 'F3801', 'F3805', 'F3806', 'F3807', 
        'F3811', 'F3812', 'F3813', 'F3912'
    ]
    
    results = []
    
    y = df[target]
    
    for feat in cluster_features:
        if feat in df.columns:
            missing_pct = (df[feat].isnull().sum() / len(df)) * 100
            nunique = df[feat].nunique(dropna=False)
            
            fraud_mean = fraud_df[feat].mean()
            normal_mean = normal_df[feat].mean()
            
            fraud_min = fraud_df[feat].min()
            fraud_max = fraud_df[feat].max()
            
            normal_min = normal_df[feat].min()
            normal_max = normal_df[feat].max()
            
            series_filled = df[feat].fillna(-999999)
            try:
                auc = roc_auc_score(y, series_filled)
                if auc < 0.5: auc = 1.0 - auc
            except:
                auc = np.nan
                
            results.append({
                'Feature': feat,
                'Missing%': f"{missing_pct:.2f}%",
                'Unique': nunique,
                'Norm Mean': f"{normal_mean:.4f}",
                'Fraud Mean': f"{fraud_mean:.4f}",
                'Norm Min/Max': f"{normal_min} / {normal_max}",
                'Fraud Min/Max': f"{fraud_min} / {fraud_max}",
                'AUC': f"{auc:.4f}"
            })
            
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    run_phase_10()
