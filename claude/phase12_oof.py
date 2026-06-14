import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score, 
    recall_score, precision_score, f1_score
)
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')

# Drop >80% missing and constants for a cleaner dataset
missing_pct = df.isnull().mean()
high_missing = missing_pct[missing_pct > 0.8].index.tolist()
constants = [col for col in df.columns if df[col].nunique() <= 1]

# Specific leakage columns
leakage_cols = ['Unnamed: 0', 'F2230', 'F3912']

all_drops = list(set(high_missing + constants + leakage_cols))
df_clean = df.drop(columns=all_drops, errors='ignore')

# Target
target = 'F3924'

# Extract features and target
feature_cols = [c for c in df_clean.columns if c != target]

df_model = df_clean[feature_cols + [target]].copy()

# Encode categoricals
cat_cols = df_model.select_dtypes(include=['object']).columns.tolist()
for col in cat_cols:
    if col != target:
        df_model[col] = LabelEncoder().fit_transform(df_model[col].astype(str))

X = df_model.drop(target, axis=1)
y = df_model[target]

# OOF predictions
oof_probs = np.zeros(len(y))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scale_pos = (y==0).sum() / (y==1).sum()

print("Running 5-Fold OOF LightGBM...")
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    
    lgb_fold = lgb.LGBMClassifier(
        n_estimators=300,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    lgb_fold.fit(X_tr, y_tr)
    
    oof_probs[val_idx] = lgb_fold.predict_proba(X_val)[:, 1]
    print(f"Fold {fold+1} done")

df_oof = pd.DataFrame({
    'Actual': y.values,
    'oof_lgb_prob': oof_probs
})

# Metrics (Threshold 0.5)
preds = (df_oof['oof_lgb_prob'] >= 0.5).astype(int)

auc = roc_auc_score(df_oof['Actual'], df_oof['oof_lgb_prob'])
pr_auc = average_precision_score(df_oof['Actual'], df_oof['oof_lgb_prob'])
recall = recall_score(df_oof['Actual'], preds)
precision = precision_score(df_oof['Actual'], preds, zero_division=0)
f1 = f1_score(df_oof['Actual'], preds, zero_division=0)

print("\n=== OOF Final Metrics ===")
print(f"OOF ROC-AUC   : {auc:.4f}")
print(f"OOF PR-AUC    : {pr_auc:.4f}")
print(f"OOF Recall    : {recall:.4f}")
print(f"OOF Precision : {precision:.4f}")
print(f"OOF F1        : {f1:.4f}")

print("\n=== Top-K Capture Table ===")
df_sorted = df_oof.sort_values(by='oof_lgb_prob', ascending=False).reset_index(drop=True)
total_mules = df_oof['Actual'].sum()

for k in [50, 100, 150, 200]:
    top_k_df = df_sorted.head(k)
    mules_found = top_k_df['Actual'].sum()
    k_recall = mules_found / total_mules
    k_precision = mules_found / k
    print(f"Top {k}")
    print(f"Mules Found = {mules_found}")
    print(f"Recall = {k_recall*100:.1f}%")
    print(f"Precision = {k_precision*100:.1f}%\n")
