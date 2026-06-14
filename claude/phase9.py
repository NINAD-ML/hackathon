import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')

cols_to_drop = ['Unnamed: 0', 'F2230']  
missing_pct = df.isnull().mean()
high_missing = missing_pct[missing_pct > 0.8].index.tolist()
constants = [col for col in df.columns if df[col].nunique() <= 1]
all_drops = list(set(cols_to_drop + high_missing + constants))
df_clean = df.drop(columns=all_drops, errors='ignore')

print("\n=== Phase 9A: Cross-validation based feature selection ===")
feature_cols = [c for c in df_clean.columns 
                if c not in ['F3924', 'F2230', 'Unnamed: 0', 'F3888']]

df_model = df_clean[feature_cols + ['F3924']].copy()
cat_cols = [c for c in df_model.select_dtypes(include='object').columns 
            if c != 'F3924']

for col in cat_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))

X_full = df_model.drop('F3924', axis=1)
y_full = df_model['F3924']

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_importances = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_full, y_full)):
    X_tr, y_tr = X_full.iloc[train_idx], y_full.iloc[train_idx]
    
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
stable_features = pd.DataFrame({
    'feature': X_full.columns,
    'avg_importance': avg_importance,
    'std_importance': np.std(fold_importances, axis=0)
}).sort_values('avg_importance', ascending=False)

print("\nTop 50 stable features (averaged across 5 folds):")
print(stable_features.head(50).to_string(index=False))

known = ['F115','F321','F527','F531','F670','F1692','F2082','F2122',
         'F2582','F2678','F2737','F2956','F3043','F3836','F3887','F3889',
         'F3891','F3894']
top50_stable = stable_features.head(50)['feature'].tolist()
known_in_stable = [f for f in known if f in top50_stable]
print(f"\nKnown features in stable top 50: {known_in_stable}")

print("\n=== Phase 9B: Profile the top unknown features ===")
top_unknown = [f for f in top50_stable if f not in known][:10]

print("Profile of top unknown features:\n")
results = []
for col in top_unknown:
    if col in df_clean.columns:
        # We can use df_clean for original means if it's numeric
        mule_mean = df_clean[df_clean['F3924']==1][col].mean() if pd.api.types.is_numeric_dtype(df_clean[col]) else np.nan
        legit_mean = df_clean[df_clean['F3924']==0][col].mean() if pd.api.types.is_numeric_dtype(df_clean[col]) else np.nan
        missing = df_clean[col].isnull().mean()
        unique = df_clean[col].nunique()
        
        # for min/max skip object types
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            col_min = df_clean[col].min()
            col_max = df_clean[col].max()
            diff_ratio = round(abs(mule_mean - legit_mean) / (abs(legit_mean) + 1e-9), 3)
        else:
            col_min = np.nan
            col_max = np.nan
            diff_ratio = np.nan
            
        results.append({
            'feature': col,
            'mule_mean': round(mule_mean, 4) if pd.notnull(mule_mean) else 'NaN',
            'legit_mean': round(legit_mean, 4) if pd.notnull(legit_mean) else 'NaN',
            'diff_ratio': diff_ratio,
            'missing_%': round(missing, 3),
            'unique': unique,
            'min': round(col_min, 2) if pd.notnull(col_min) else 'NaN',
            'max': round(col_max, 2) if pd.notnull(col_max) else 'NaN'
        })

print(pd.DataFrame(results).to_string(index=False))

print("\n=== Phase 9C: Leakage check on top features ===")
available = [f for f in top50_stable[:25] if f in df_model.columns]

corr = df_model[available + ['F3924']].corr(numeric_only=True)['F3924'].abs()
corr = corr.drop('F3924').sort_values(ascending=False)

print("Correlation with target (leakage check):")
print(corr.round(4))
print(f"\nFeatures with correlation > 0.3 (leakage risk): {(corr > 0.3).sum()}")
print(f"Features with correlation > 0.5 (high leakage risk): {(corr > 0.5).sum()}")

print("\n=== Phase 9D: Validate full model with proper CV ===")
X_top = X_full[top50_stable]

lgb_top = lgb.LGBMClassifier(
    n_estimators=300,
    scale_pos_weight=scale_pos,
    random_state=42,
    verbose=-1
)

print("Full model CV (top 50 features):")
for metric in ['roc_auc', 'f1', 'recall', 'average_precision']:
    scores = cross_val_score(lgb_top, X_top, y_full, cv=skf, scoring=metric)
    print(f"{metric}: {scores.round(3)} | mean: {scores.mean().round(3)}")

print("\nBaseline (18 known features) for comparison:")
print("roc_auc mean: 0.809 | recall mean: 0.221 | f1 mean: 0.313")
