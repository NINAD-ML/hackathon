import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def run_phase_12():
    print("Loading dataset...")
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    target = 'F3924'
    
    print("\n" + "="*60)
    print("PART 1: DEEP DIVE INTO TOP FEATURES")
    print("="*60)
    
    features = ['F3805', 'F3811', 'F3799', 'F3898', 'F3914', 'F3908']
    
    fraud_df = df[df[target] == 1]
    normal_df = df[df[target] == 0]
    
    y = df[target]
    
    for feat in features:
        if feat not in df.columns:
            print(f"{feat} not found.")
            continue
            
        print(f"\n--- Feature: {feat} ---")
        
        missing_pct = (df[feat].isnull().sum() / len(df)) * 100
        print(f"Missing %:     {missing_pct:.2f}%")
        
        nunique = df[feat].nunique(dropna=False)
        print(f"Unique values: {nunique}")
        
        print("\nClass Statistics:")
        print(df.groupby(target)[feat].describe())
        
        print("\nPercentile Overlap:")
        if pd.api.types.is_numeric_dtype(df[feat]):
            f_max = fraud_df[feat].max()
            f_95 = fraud_df[feat].quantile(0.95)
            n_min = normal_df[feat].min()
            n_05 = normal_df[feat].quantile(0.05)
            
            print(f"Fraud Max:             {f_max}")
            print(f"Fraud 95th Percentile: {f_95}")
            print(f"Normal Min:            {n_min}")
            print(f"Normal 5th Percentile: {n_05}")
        else:
            print("Feature is not numeric, skipping percentile overlap.")
        
        print("\nSingle Feature AUC:")
        series = df[feat].copy()
        
        if series.dtype == 'object':
            series = series.astype(str)
            le = LabelEncoder()
            series = le.fit_transform(series)
            
        series = series.fillna(-999999)
        
        try:
            auc = roc_auc_score(y, series)
            if auc < 0.5:
                auc = 1.0 - auc
            print(f"ROC-AUC: {auc:.4f}")
        except Exception as e:
            print(f"Error calculating AUC: {e}")

if __name__ == "__main__":
    run_phase_12()
