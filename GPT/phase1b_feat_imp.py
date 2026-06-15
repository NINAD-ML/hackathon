import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "/Users/ninad/hackathon/DataSet.csv"
TARGET = "F3924"
DROP_COLS = ["Unnamed: 0", "F2230", "F3912"]

print("Loading data...")
df = pd.read_csv(DATA_PATH, low_memory=False)

df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

missing_ratios = df.isnull().mean()
high_missing_cols = missing_ratios[missing_ratios > 0.8].index.tolist()
df = df.drop(columns=[c for c in high_missing_cols if c != TARGET], errors="ignore")

constant_cols = [c for c in df.columns if c != TARGET and df[c].nunique(dropna=False) <= 1]
df = df.drop(columns=constant_cols, errors="ignore")

if "F3888" in df.columns:
    parsed = pd.to_datetime(df["F3888"], errors="coerce")
    df["F3888_year"] = parsed.dt.year
    df["F3888_month"] = parsed.dt.month
    df["F3888_day"] = parsed.dt.day
    df["F3888_dow"] = parsed.dt.dayofweek
    df = df.drop(columns=["F3888"])

obj_cols = [c for c in df.columns if c != TARGET and df[c].dtype == "object"]
for c in obj_cols:
    df[c] = df[c].astype(str).replace("nan", "Missing").fillna("Missing")

# Quick model for feature importance
X = df.drop(columns=[TARGET])
y = df[TARGET]
cat_features = [X.columns.get_loc(c) for c in obj_cols if c in X.columns]

print("Training CatBoost for feature importances...")
model = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.1, cat_features=cat_features, verbose=50, random_state=42)
model.fit(X, y)

feat_imp = pd.DataFrame({
    "feature": X.columns,
    "importance": model.get_feature_importance()
}).sort_values("importance", ascending=False)

feat_imp.to_csv("catboost_top_features.csv", index=False)
print("Top 20 CatBoost features:")
print(feat_imp.head(20).to_string(index=False))

TOP_FEATURES = feat_imp["feature"].head(20).tolist()
results = []

print("\nRunning feature understanding...")
for col in TOP_FEATURES:
    if col not in df.columns: continue
    s = df[col]
    try:
        if s.dtype == "object":
            fraud_mode = df[df[TARGET] == 1][col].astype(str).mode()
            legit_mode = df[df[TARGET] == 0][col].astype(str).mode()
            results.append({
                "feature": col,
                "type": "categorical",
                "missing_%": round((s == "Missing").mean()*100,2) if "Missing" in s.values else round(s.isnull().mean()*100,2),
                "unique": s.nunique(),
                "fraud_mode": fraud_mode.iloc[0] if len(fraud_mode) else "NA",
                "legit_mode": legit_mode.iloc[0] if len(legit_mode) else "NA",
                "auc": np.nan, "fraud_mean": np.nan, "legit_mean": np.nan, "fraud_median": np.nan, "legit_median": np.nan, "fraud_min": np.nan, "fraud_max": np.nan, "legit_min": np.nan, "legit_max": np.nan
            })
        else:
            temp = pd.DataFrame({col: s.fillna(s.median()), TARGET: df[TARGET]})
            auc = roc_auc_score(temp[TARGET], temp[col])
            fraud = temp[temp[TARGET]==1][col]
            legit = temp[temp[TARGET]==0][col]
            results.append({
                "feature": col,
                "type": "numeric",
                "missing_%": round(s.isnull().mean()*100,2),
                "unique": s.nunique(),
                "auc": round(max(auc,1-auc),4),
                "fraud_mean": round(fraud.mean(),2),
                "legit_mean": round(legit.mean(),2),
                "fraud_median": round(fraud.median(),2),
                "legit_median": round(legit.median(),2),
                "fraud_min": round(fraud.min(),2),
                "fraud_max": round(fraud.max(),2),
                "legit_min": round(legit.min(),2),
                "legit_max": round(legit.max(),2),
                "fraud_mode": "NA", "legit_mode": "NA"
            })
    except Exception as e:
        print(col, e)

res_df = pd.DataFrame(results).sort_values("auc", ascending=False, na_position="last")
res_df.to_csv("feature_understanding.csv", index=False)
print("saved feature_understanding.csv")

print("\n--- TOP 10 FEATURES ---")
# Print first 10, handling potentially empty columns or all numeric subset
top_10 = res_df.head(10)
print(top_10[["feature", "auc", "fraud_mean", "legit_mean", "fraud_max", "legit_max"]].to_string(index=False))
