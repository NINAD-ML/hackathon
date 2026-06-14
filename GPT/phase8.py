import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')
import re

def clean_names(df):
    df.columns = [re.sub(r'[^\w]', '_', c) for c in df.columns]
    return df

def run_phase_8():
    print("Loading dataset...")
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    target = 'F3924'
    
    print("\n" + "="*50)
    print("PART 1: INVESTIGATE Unnamed: 0")
    print("="*50)
    
    col_u0 = 'Unnamed: 0'
    
    # A. Basic stats
    print("\nA. Basic statistics")
    print(df[col_u0].describe()[['min', 'max', 'mean', 'std']])
    
    # B. Compare fraud vs non-fraud
    print("\nB. Compare fraud vs non-fraud")
    print(df.groupby(target)[col_u0].describe()[['min', 'max', 'mean']])
    
    # C. First and last fraud rows
    print("\nC. Show first and last fraud rows")
    fraud_rows = df[df[target] == 1]
    print("First 20 fraud rows (Unnamed: 0):")
    print(fraud_rows[col_u0].head(20).values)
    print("Last 20 fraud rows (Unnamed: 0):")
    print(fraud_rows[col_u0].tail(20).values)
    
    # D. Fraud position analysis
    print("\nD. Fraud position analysis")
    df['row_percentile'] = df[col_u0] / df[col_u0].max()
    df['bin'] = pd.cut(df['row_percentile'], bins=np.linspace(0, 1, 11), include_lowest=True, 
                       labels=[f"{i*10}-{(i+1)*10}%" for i in range(10)])
    
    bin_stats = df.groupby('bin').agg(
        Total_Rows=(target, 'count'),
        Fraud_Count=(target, 'sum')
    )
    bin_stats['Fraud_%'] = (bin_stats['Fraud_Count'] / bin_stats['Total_Rows']) * 100
    print(bin_stats)
    
    # E. Single feature ROC-AUC
    print("\nE. Single feature ROC-AUC (Unnamed: 0)")
    X_u0 = df[[col_u0]]
    X_u0 = clean_names(X_u0)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X_u0, y, test_size=0.2, random_state=42, stratify=y)
    clf = lgb.LGBMClassifier(random_state=42)
    clf.fit(X_train, y_train)
    preds_u0 = clf.predict_proba(X_test)[:, 1]
    auc_u0 = roc_auc_score(y_test, preds_u0)
    print(f"ROC-AUC: {auc_u0:.4f}")
    
    
    print("\n" + "="*50)
    print("PART 2: INVESTIGATE F2230")
    print("="*50)
    
    col_f2230 = 'F2230'
    
    # A. Crosstab (normalize index)
    print("\nA. Crosstab (normalized by row)")
    ct_norm = pd.crosstab(df[col_f2230].fillna('MISSING'), df[target], normalize='index') * 100
    print(ct_norm)
    
    # C. Count unique values
    print("\nC. Count unique values")
    print(df[col_f2230].value_counts(dropna=False))
    
    # D. Single feature model
    print("\nD. Single feature model (F2230)")
    df['F2230_encoded'] = df[col_f2230].astype(str).fillna('MISSING')
    le = LabelEncoder()
    df['F2230_encoded'] = le.fit_transform(df['F2230_encoded'])
    
    X_f22 = df[['F2230_encoded']]
    X_train, X_test, y_train, y_test = train_test_split(X_f22, y, test_size=0.2, random_state=42, stratify=y)
    clf = lgb.LGBMClassifier(random_state=42)
    clf.fit(X_train, y_train)
    preds_f22_prob = clf.predict_proba(X_test)[:, 1]
    preds_f22_class = clf.predict(X_test)
    
    auc_f22 = roc_auc_score(y_test, preds_f22_prob)
    prec_f22 = precision_score(y_test, preds_f22_class)
    rec_f22 = recall_score(y_test, preds_f22_class)
    
    print(f"ROC-AUC: {auc_f22:.4f}")
    print(f"Precision: {prec_f22:.4f}")
    print(f"Recall: {rec_f22:.4f}")
    
    
    print("\n" + "="*50)
    print("PART 3: THE MOST IMPORTANT PROOF (All features vs Dropped)")
    print("="*50)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    drop_custom = ['row_percentile', 'F2230_encoded', target]
    features_all = [c for c in numeric_cols if c not in drop_custom]
    
    df['F2230_categorical'] = df[col_f2230].astype(str).astype('category')
    features_all.append('F2230_categorical')
    
    X_all = df[features_all]
    X_all = clean_names(X_all)
    
    print("\nModel A (WITH Unnamed: 0 and F2230)")
    X_train_A, X_test_A, y_train, y_test = train_test_split(X_all, y, test_size=0.2, random_state=42, stratify=y)
    
    clf_A = lgb.LGBMClassifier(random_state=42)
    clf_A.fit(X_train_A, y_train)
    preds_A_prob = clf_A.predict_proba(X_test_A)[:, 1]
    preds_A_class = clf_A.predict(X_test_A)
    
    auc_A = roc_auc_score(y_test, preds_A_prob)
    prauc_A = average_precision_score(y_test, preds_A_prob)
    rec_A = recall_score(y_test, preds_A_class)
    
    print(f"ROC-AUC: {auc_A:.4f}")
    print(f"PR-AUC: {prauc_A:.4f}")
    print(f"Recall: {rec_A:.4f}")
    
    print("\nModel B (WITHOUT Unnamed: 0 and F2230)")
    # Since we cleaned names, Unnamed: 0 is Unnamed__0
    features_drop = [c for c in X_all.columns if c not in ['Unnamed__0', 'F2230_categorical']]
    X_drop = X_all[features_drop]
    
    X_train_B, X_test_B, _, _ = train_test_split(X_drop, y, test_size=0.2, random_state=42, stratify=y)
    
    clf_B = lgb.LGBMClassifier(random_state=42)
    clf_B.fit(X_train_B, y_train)
    preds_B_prob = clf_B.predict_proba(X_test_B)[:, 1]
    preds_B_class = clf_B.predict(X_test_B)
    
    auc_B = roc_auc_score(y_test, preds_B_prob)
    prauc_B = average_precision_score(y_test, preds_B_prob)
    rec_B = recall_score(y_test, preds_B_class)
    
    print(f"ROC-AUC: {auc_B:.4f}")
    print(f"PR-AUC: {prauc_B:.4f}")
    print(f"Recall: {rec_B:.4f}")

if __name__ == "__main__":
    run_phase_8()
