import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score, f1_score
from sklearn.model_selection import train_test_split
import re
import warnings
warnings.filterwarnings('ignore')

def clean_names(df):
    df.columns = [re.sub(r'[^\w]', '_', str(c)) for c in df.columns]
    return df

def run_phase_11():
    print("Loading dataset...")
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    target_col = 'F3924'
    y = df[target_col]
    
    constants = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    
    cols_to_drop = ['Unnamed: 0', 'F2230', 'F3912'] + constants
    cols_to_drop = list(set(cols_to_drop)) 
    
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    
    print(f"Dropping {len(cols_to_drop)} columns (Unnamed: 0, F2230, F3912, and constants)...")
    
    X = df.drop(columns=cols_to_drop + [target_col])
    
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = X[col].astype(str).astype('category')
        
    X = clean_names(X)
    
    print(f"Training LightGBM on {X.shape[1]} features...")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    clf = lgb.LGBMClassifier(random_state=42, n_estimators=100)
    clf.fit(X_train, y_train)
    
    preds_prob = clf.predict_proba(X_test)[:, 1]
    preds_class = clf.predict(X_test)
    
    auc = roc_auc_score(y_test, preds_prob)
    pr_auc = average_precision_score(y_test, preds_prob)
    rec = recall_score(y_test, preds_class)
    prec = precision_score(y_test, preds_class, zero_division=0)
    f1 = f1_score(y_test, preds_class, zero_division=0)
    
    print("\n--- PHASE 11: MODEL PERFORMANCE ---")
    print(f"ROC-AUC:   {auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    importances = clf.feature_importances_
    features = X.columns
    
    fi_df = pd.DataFrame({
        'Feature': features,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print("\nTop 20 Features by LGBM Importance:")
    print(fi_df.head(20).to_string(index=False))

if __name__ == "__main__":
    run_phase_11()
