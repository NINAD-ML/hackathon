import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')

print("\n=== Phase 7A: Confirm F2230 leakage ===")
print("F2230 vs Target:")
print(df.groupby('F2230')['F3924'].value_counts().unstack(fill_value=0))

print("\n=== Phase 7B: Categorical features vs target ===")
cat_cols = ['F3886', 'F3889', 'F3890', 'F3891', 'F3892', 'F3893']

for col in cat_cols:
    print(f"\n{col} vs Target:")
    ct = df.groupby(col)['F3924'].agg(['sum', 'count'])
    ct.columns = ['mule_count', 'total']
    ct['mule_rate_%'] = (ct['mule_count'] / ct['total'] * 100).round(2)
    ct = ct.sort_values('mule_rate_%', ascending=False)
    print(ct)

print("\n=== Phase 7C: Fix the baseline properly ===")
known = ['F115','F321','F527','F531','F670',
         'F1692','F2082','F2122','F2582','F2678',
         'F2737','F2956','F3043','F3836','F3887',
         'F3889','F3891','F3894']

# Encode categoricals F3889, F3891
temp = df[known + ['F3924']].copy()
for col in ['F3889', 'F3891']:
    le = LabelEncoder()
    temp[col] = le.fit_transform(temp[col].astype(str))

temp = temp.dropna()
X = temp[known]
y = temp['F3924']

print("Class distribution after dropna:", y.value_counts().to_dict())

if y.nunique() > 1:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42
    )

    for metric in ['roc_auc', 'f1', 'recall', 'precision']:
        scores = cross_val_score(rf, X, y, cv=skf, scoring=metric)
        print(f"{metric}: {scores.round(3)} | mean: {scores.mean().round(3)}")
else:
    print("Not enough classes for StratifiedKFold.")

print("\n=== Phase 7D: Account age from F3888 ===")
df['account_open_date'] = pd.to_datetime(df['F3888'], errors='coerce')
reference_date = pd.Timestamp('2025-10-01')
df['account_age_days'] = (reference_date - df['account_open_date']).dt.days

print("Account age stats:")
print(df.groupby('F3924')['account_age_days'].describe().round(1))

# New accounts (<30 days) mule rate
df['is_new_account'] = (df['account_age_days'] < 30).astype(int)
print("\nNew account (<30 days) mule rate:")
print(df.groupby('is_new_account')['F3924'].mean().round(4))

print("\n=== Phase 7E: Clean dataset shape after drops ===")
cols_to_drop = ['Unnamed: 0', 'F2230']  # index + suspected leakage

# Drop >80% missing
missing_pct = df.isnull().mean()
high_missing = missing_pct[missing_pct > 0.8].index.tolist()

# Drop constants
constants = [col for col in df.columns if df[col].nunique() <= 1]

all_drops = list(set(cols_to_drop + high_missing + constants))
df_clean = df.drop(columns=all_drops, errors='ignore')

print(f"Original shape:  {df.shape}")
print(f"Columns dropped: {len(all_drops)}")
print(f"Clean shape:     {df_clean.shape}")
print(f"Mule accounts remaining: {df_clean['F3924'].sum()}")
