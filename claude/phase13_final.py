import shap
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')

cols_to_drop_init = ['Unnamed: 0', 'F2230']  
missing_pct = df.isnull().mean()
high_missing = missing_pct[missing_pct > 0.8].index.tolist()
constants = [col for col in df.columns if df[col].nunique() <= 1]
all_drops_init = list(set(cols_to_drop_init + high_missing + constants))
df_clean = df.drop(columns=all_drops_init, errors='ignore')

leakage_cols = ['F2230', 'F3912', 'Unnamed: 0', 'F3888']
feature_cols = [c for c in df_clean.columns if c not in leakage_cols + ['F3924']]

df_m = df_clean[feature_cols + ['F3924']].copy()
for col in df_m.select_dtypes(include='object').columns:
    if col != 'F3924':
        le = LabelEncoder()
        df_m[col] = le.fit_transform(df_m[col].astype(str))

X = df_m.drop('F3924', axis=1)
y = df_m['F3924']

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scale_pos = (y==0).sum() / (y==1).sum()

print("Recomputing stable features...")
fold_importances = []
for train_idx, val_idx in skf.split(X, y):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    lgb_fold = lgb.LGBMClassifier(n_estimators=300, scale_pos_weight=scale_pos, random_state=42, verbose=-1, n_jobs=-1)
    lgb_fold.fit(X_tr, y_tr)
    fold_importances.append(lgb_fold.feature_importances_)

avg_importance = np.mean(fold_importances, axis=0)
stable_clean = pd.DataFrame({'feature': X.columns, 'avg_importance': avg_importance}).sort_values('avg_importance', ascending=False)
top_50 = stable_clean.head(50)['feature'].tolist()
X_top = X[top_50]

print("Training final model...")
lgb_final = lgb.LGBMClassifier(n_estimators=300, scale_pos_weight=scale_pos, random_state=42, verbose=-1, n_jobs=-1)
lgb_final.fit(X_top, y)

df_clean['risk_score'] = lgb_final.predict_proba(X_top)[:, 1]
df_clean['risk_rank']  = df_clean['risk_score'].rank(ascending=False).astype(int)
df_clean['alert_flag'] = (df_clean['risk_rank'] <= 100).astype(int)

print("Calculating SHAP values...")
explainer = shap.TreeExplainer(lgb_final)
shap_values = explainer.shap_values(X_top)

if isinstance(shap_values, list):
    shap_vals = shap_values[1]
else:
    shap_vals = shap_values

top20_idx = df_clean.nlargest(20, 'risk_score').index
print("\nTop 20 Alerts with Reason Codes:")
for i, idx in enumerate(top20_idx):
    row_shap = shap_vals[idx]
    top3_feat = pd.Series(dict(zip(top_50, abs(row_shap)))).nlargest(3)
    print(f"\nAlert #{i+1} | Risk: {df_clean.loc[idx,'risk_score']:.3f} | Actual: {df_clean.loc[idx,'F3924']}")
    print(f"  Top reasons: {top3_feat.index.tolist()}")

output_cols = ['F3924', 'risk_score', 'risk_rank', 'alert_flag', 'F3886', 'F3891', 'F3892', 'F3890']
available_cols = [c for c in output_cols if c in df_clean.columns]
df_clean[available_cols].sort_values('risk_score', ascending=False).to_csv('mule_risk_scores.csv', index=False)

print("\nSaved: mule_risk_scores.csv")
print(f"Alerts generated: {df_clean['alert_flag'].sum()}")
print(f"Mules in alerts: {df_clean[df_clean['alert_flag']==1]['F3924'].sum()}")
