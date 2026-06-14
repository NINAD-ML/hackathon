import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')

# Prep df_clean first to match phase 7E
cols_to_drop = ['Unnamed: 0', 'F2230']  
missing_pct = df.isnull().mean()
high_missing = missing_pct[missing_pct > 0.8].index.tolist()
constants = [col for col in df.columns if df[col].nunique() <= 1]
all_drops = list(set(cols_to_drop + high_missing + constants))
df_clean = df.drop(columns=all_drops, errors='ignore')

print("\n=== Phase 8A: Fix baseline with LightGBM ===")
known = ['F115','F321','F527','F531','F670',
         'F1692','F2082','F2122','F2582','F2678',
         'F2737','F2956','F3043','F3836','F3887',
         'F3889','F3891','F3894']

# Keep only available known
known_avail = [c for c in known if c in df_clean.columns]
temp = df_clean[known_avail + ['F3924']].copy()

for col in ['F3889', 'F3891']:
    if col in temp.columns:
        le = LabelEncoder()
        temp[col] = le.fit_transform(temp[col].astype(str))

X = temp[known_avail]
y = temp['F3924']

print("Samples used:", len(y), "| Mules:", y.sum())

scale_pos = (y==0).sum() / (y==1).sum()
print(f"Scale pos weight: {scale_pos:.1f}")

lgb_clf = lgb.LGBMClassifier(
    n_estimators=200,
    scale_pos_weight=scale_pos,
    random_state=42,
    verbose=-1
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for metric in ['roc_auc', 'f1', 'recall', 'average_precision']:
    scores = cross_val_score(lgb_clf, X, y, cv=skf, scoring=metric)
    print(f"{metric}: {scores.round(3)} | mean: {scores.mean().round(3)}")

print("\n=== Phase 8B: Feature importance from LightGBM ===")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

lgb_clf.fit(X_train, y_train)

importance_df = pd.DataFrame({
    'feature': known_avail,
    'importance': lgb_clf.feature_importances_
}).sort_values('importance', ascending=False)

print("Feature importance (known features):")
print(importance_df.to_string(index=False))

print("\n=== Phase 8C: Find top features from full columns ===")
feature_cols = [c for c in df_clean.columns 
                if c not in ['F3924', 'F2230', 'Unnamed: 0', 'F3888']]

df_model = df_clean[feature_cols + ['F3924']].copy()
cat_cols = df_model.select_dtypes(include='object').columns.tolist()
cat_cols = [c for c in cat_cols if c != 'F3924']

for col in cat_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))

X_full = df_model.drop('F3924', axis=1)
y_full = df_model['F3924']

X_tr, X_te, y_tr, y_te = train_test_split(
    X_full, y_full, test_size=0.2, stratify=y_full, random_state=42
)

scale_pos_full = (y_tr==0).sum() / (y_tr==1).sum()

lgb_full = lgb.LGBMClassifier(
    n_estimators=300,
    scale_pos_weight=scale_pos_full,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)

lgb_full.fit(X_tr, y_tr)

full_importance = pd.DataFrame({
    'feature': X_full.columns,
    'importance': lgb_full.feature_importances_
}).sort_values('importance', ascending=False)

print("Top 50 most important features:")
print(full_importance.head(50).to_string(index=False))

top50 = full_importance.head(50)['feature'].tolist()
known_in_top50 = [f for f in known if f in top50]
print(f"\nKnown features in top 50: {known_in_top50}")

print("\n=== Phase 8D: Engineer account age feature properly ===")
if 'F3888' in df.columns:
    df_clean['account_age_days'] = (
        pd.Timestamp('2025-10-01') - 
        pd.to_datetime(df['F3888'], errors='coerce')
    ).dt.days
    
    if 'F3889' in df_clean.columns:
        age_order = {'L7D':1,'L14D':2,'L31D':3,'L90D':4,
                     'L180D':5,'L365D':6,'G365D':7}
        df_clean['F3889_ordinal'] = df_clean['F3889'].map(age_order)
        
        print("Mule rate by age bucket (ordered):")
        print(df_clean.groupby('F3889_ordinal')['F3924'].agg(['sum','count','mean']).round(4))
        
    print("\nAccount age days stats by class:")
    print(df_clean.groupby('F3924')['account_age_days'].describe().round(0))
else:
    print("F3888 not in dataframe.")
