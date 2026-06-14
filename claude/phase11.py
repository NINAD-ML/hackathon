import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')

# Prep df_clean to match phase 10
cols_to_drop_init = ['Unnamed: 0', 'F2230']  
missing_pct = df.isnull().mean()
high_missing = missing_pct[missing_pct > 0.8].index.tolist()
constants = [col for col in df.columns if df[col].nunique() <= 1]
all_drops_init = list(set(cols_to_drop_init + high_missing + constants))
df_clean = df.drop(columns=all_drops_init, errors='ignore')

# Identify leakage cols to drop from features
leakage_cols = ['F2230', 'F3912', 'Unnamed: 0', 'F3888']
feature_cols  = [c for c in df_clean.columns 
                 if c not in leakage_cols + ['F3924']]

df_m = df_clean[feature_cols + ['F3924']].copy()
for col in df_m.select_dtypes(include='object').columns:
    if col != 'F3924':
        le = LabelEncoder()
        df_m[col] = le.fit_transform(df_m[col].astype(str))

X = df_m.drop('F3924', axis=1)
y = df_m['F3924']

# We need top_50 from Phase 10 to recreate X_top
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scale_pos = (y==0).sum() / (y==1).sum()

fold_importances = []
for train_idx, val_idx in skf.split(X, y):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    lgb_fold = lgb.LGBMClassifier(
        n_estimators=300,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    lgb_fold.fit(X_tr, y_tr)
    fold_importances.append(lgb_fold.feature_importances_)

avg_importance = np.mean(fold_importances, axis=0)
stable_clean = pd.DataFrame({
    'feature': X.columns,
    'avg_importance': avg_importance
}).sort_values('avg_importance', ascending=False)

top_50 = stable_clean.head(50)['feature'].tolist()
X_top  = X[top_50]

print("\n=== Phase 11A: Profile the new top features ===")
top_new = ['F3898', 'F3914', 'F3908', 'F3484', 
           'F3919', 'F3105', 'F1165', 'F2489', 'F3700']

print("Profile of new top features:\n")
results = []
for col in top_new:
    if col in df_clean.columns:
        mule_vals = df_clean[df_clean['F3924']==1][col]
        legit_vals = df_clean[df_clean['F3924']==0][col]
        results.append({
            'feature'    : col,
            'unique'     : df_clean[col].nunique(),
            'missing_%'  : round(df_clean[col].isnull().mean(), 3),
            'mule_mean'  : round(mule_vals.mean(), 4),
            'legit_mean' : round(legit_vals.mean(), 4),
            'mule_median': round(mule_vals.median(), 4),
            'legit_median':round(legit_vals.median(), 4),
            'min'        : round(df_clean[col].min(), 2),
            'max'        : round(df_clean[col].max(), 2),
            'corr_target': round(df_clean[[col, 'F3924']].dropna().corr().iloc[0, 1], 4)
        })

print(pd.DataFrame(results).to_string(index=False))

print("\n=== Phase 11B: Fix recall through threshold tuning ===")
all_probs = []
all_true  = []

for train_idx, val_idx in skf.split(X_top, y):
    X_tr, X_val = X_top.iloc[train_idx], X_top.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx],     y.iloc[val_idx]

    lgb_t = lgb.LGBMClassifier(
        n_estimators=300,
        scale_pos_weight=scale_pos,
        random_state=42, verbose=-1, n_jobs=-1
    )
    lgb_t.fit(X_tr, y_tr)
    all_probs.extend(lgb_t.predict_proba(X_val)[:, 1])
    all_true.extend(y_val)

all_probs = np.array(all_probs)
all_true  = np.array(all_true)

print("Threshold | Recall | Precision | F1  | Mules caught / 81")
print("-" * 60)
for thresh in [0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05]:
    preds     = (all_probs >= thresh).astype(int)
    recall    = recall_score(all_true, preds)
    precision = precision_score(all_true, preds, zero_division=0)
    f1        = f1_score(all_true, preds, zero_division=0)
    caught    = int(recall * 81)
    print(f"  {thresh:.2f}    | {recall:.3f} | {precision:.3f}     | "
          f"{f1:.3f}| {caught} / 81")

print("\n=== Phase 11C: Add Isolation Forest as anomaly score ===")
X_top_clean = X_top.fillna(X_top.median())

iso = IsolationForest(
    n_estimators=200,
    contamination=0.009,   # matches our 0.9% mule rate
    random_state=42,
    n_jobs=-1
)
iso.fit(X_top_clean)

raw_scores           = iso.decision_function(X_top_clean)
anomaly_score        = 1 - (raw_scores - raw_scores.min()) / \
                           (raw_scores.max() - raw_scores.min())

df_clean['anomaly_score'] = anomaly_score

print("Anomaly score by class:")
print(df_clean.groupby('F3924')['anomaly_score'].describe().round(3))

auc = roc_auc_score(df_clean['F3924'], df_clean['anomaly_score'])
print(f"\nIsolation Forest AUC: {auc:.3f}")

print("\n=== Phase 11D: Final ensemble: LightGBM + Isolation Forest ===")
lgb_final = lgb.LGBMClassifier(
    n_estimators=300,
    scale_pos_weight=scale_pos,
    random_state=42, verbose=-1, n_jobs=-1
)
lgb_final.fit(X_top, y)
lgb_probs = lgb_final.predict_proba(X_top)[:, 1]

ensemble_score = 0.7 * lgb_probs + 0.3 * anomaly_score

df_clean['lgb_risk_score']      = lgb_probs
df_clean['final_risk_score']    = ensemble_score

risk_cols = ['F3924', 'lgb_risk_score', 'anomaly_score', 'final_risk_score']
top_alerts = df_clean[risk_cols].sort_values(
    'final_risk_score', ascending=False
).head(20)

print("Top 20 highest risk accounts:")
print(top_alerts.round(3).to_string())

for n in [50, 100, 150, 200, 300, 500]:
    top_n      = df_clean.nlargest(n, 'final_risk_score')
    mules_in_n = top_n['F3924'].sum()
    print(f"Top {n} alerts → {mules_in_n} mules caught "
          f"({mules_in_n/81*100:.1f}% recall)")
