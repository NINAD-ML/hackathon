import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import re
import warnings
warnings.filterwarnings('ignore')

def clean_names(df):
    df.columns = [re.sub(r'[^\w]', '_', c) for c in df.columns]
    return df

def run_phase_9():
    print("Loading dataset...")
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    target_col = 'F3924'
    y = df[target_col]
    
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    if 'F2230' in df.columns:
        df = df.drop(columns=['F2230'])
        
    print("\n--- PHASE 9: HUNTING REMAINING LEAKAGE ---")
    
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=[target_col])
        
    numeric_df = clean_names(numeric_df)
    
    print(f"\nTraining LightGBM on {numeric_df.shape[1]} numeric features to get feature importance...")
    
    X_train, X_test, y_train, y_test = train_test_split(numeric_df, y, test_size=0.2, random_state=42, stratify=y)
    clf = lgb.LGBMClassifier(random_state=42, n_estimators=100)
    clf.fit(X_train, y_train)
    
    preds = clf.predict_proba(X_test)[:, 1]
    overall_auc = roc_auc_score(y_test, preds)
    print(f"Overall Model ROC-AUC: {overall_auc:.4f}")
    
    importances = clf.feature_importances_
    features = numeric_df.columns
    
    fi_df = pd.DataFrame({
        'Feature': features,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print("\nTop 20 Features by LGBM Importance:")
    print(fi_df.head(20).to_string(index=False))
    
    print("\n" + "="*50)
    print("Running Single-Feature ROC-AUC across ALL numeric features...")
    
    auc_results = []
    
    for col in numeric_df.columns:
        series = numeric_df[col].fillna(-999999)
        try:
            auc = roc_auc_score(y, series)
            if auc < 0.5:
                auc = 1.0 - auc
            auc_results.append({'Feature': col, 'ROC-AUC': auc})
        except:
            pass
            
    auc_df = pd.DataFrame(auc_results).sort_values(by='ROC-AUC', ascending=False)
    
    print("\nTop 30 Features by Single-Feature ROC-AUC:")
    print(auc_df.head(30).to_string(index=False))
    
    leakers = auc_df[auc_df['ROC-AUC'] > 0.99]['Feature'].tolist()
    if leakers:
        print(f"\nWARNING! {len(leakers)} features have AUC > 0.99. These are likely leakers:")
        print(leakers)
    else:
        print("\nNo individual feature reached AUC > 0.99.")

if __name__ == "__main__":
    run_phase_9()
