import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
import numpy as np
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

print("\n=== Phase 10A: Drop leakage and re-run feature selection ===")
leakage_cols = ['F2230', 'F3912', 'Unnamed: 0', 'F3888']
feature_cols = [c for c in df_clean.columns if c not in leakage_cols + ['F3924']]

df_model2 = df_clean[feature_cols + ['F3924']].copy()

cat_cols = [c for c in df_model2.select_dtypes(include='object').columns if c != 'F3924']
for col in cat_cols:
    le = LabelEncoder()
    df_model2[col] = le.fit_transform(df_model2[col].astype(str))

X_clean = df_model2.drop('F3924', axis=1)
y_clean = df_model2['F3924']

print(f"Features after leakage removal: {X_clean.shape[1]}")
print(f"Mule accounts: {y_clean.sum()}")

print("\n=== Phase 10B: Cross-validation based feature selection (clean) ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_importances = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_clean, y_clean)):
    X_tr, y_tr = X_clean.iloc[train_idx], y_clean.iloc[train_idx]
    
    scale_pos = (y_tr==0).sum() / (y_tr==1).sum()
    
    lgb_fold = lgb.LGBMClassifier(
        n_estimators=300,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    lgb_fold.fit(X_tr, y_tr)
    fold_importances.append(lgb_fold.feature_importances_)
    print(f"Fold {fold+1} done")

avg_importance = np.mean(fold_importances, axis=0)
std_importance = np.std(fold_importances, axis=0)

stable_clean = pd.DataFrame({
    'feature': X_clean.columns,
    'avg_importance': avg_importance,
    'std_importance': std_importance.round(2)
}).sort_values('avg_importance', ascending=False)

print("\nTop 50 stable features (no leakage):")
print(stable_clean.head(50).to_string(index=False))

known = ['F115','F321','F527','F531','F670','F1692','F2082','F2122',
         'F2582','F2678','F2737','F2956','F3043','F3836','F3887',
         'F3889','F3891','F3894']
top50 = stable_clean.head(50)['feature'].tolist()
print(f"\nKnown features in top 50: {[f for f in known if f in top50]}")

print("\n=== Phase 10C: True model performance without leakage ===")
top_50_clean = stable_clean.head(50)['feature'].tolist()
X_top_clean = X_clean[top_50_clean]

scale_pos = (y_clean==0).sum() / (y_clean==1).sum()

lgb_honest = lgb.LGBMClassifier(
    n_estimators=300,
    scale_pos_weight=scale_pos,
    random_state=42,
    verbose=-1
)

print("TRUE model performance (no leakage):")
for metric in ['roc_auc', 'f1', 'recall', 'average_precision']:
    scores = cross_val_score(
        lgb_honest, X_top_clean, y_clean,
        cv=skf, scoring=metric
    )
    print(f"{metric}: {scores.round(3)} | mean: {scores.mean().round(3)}")

print("\n=== Phase 10D: Leakage check on new top features ===")
corr_check = X_clean[top_50_clean].corrwith(y_clean).abs()
corr_check = corr_check.sort_values(ascending=False)

print("Correlation check on new top 50 (anything > 0.3 is suspicious):")
print(corr_check.round(4))
print(f"\nDanger zone (>0.3): {(corr_check > 0.3).sum()} features")
