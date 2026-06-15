"""
Shared data loading / cleaning for Track 2 (graph-based mule detection).

Keeps the SAME conventions as Track 1:
  - DataSet.csv at repo root, last column = target (feature 3924)
  - Removes known leakage columns
"""
import os
import numpy as np
import pandas as pd

# DataSet.csv lives at the repo root (one level up from track2_graph/)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(REPO_ROOT, "DataSet.csv")

# Columns that leak the target -> must be dropped (found in Track 1)
LEAKAGE_COLS = ["Unnamed: 0", "F2230", "F3912"]

# Relationship columns that, IF present, let us build a REAL transaction graph.
# Names are guesses across common schemas; matching is case-insensitive substring.
RELATIONSHIP_HINTS = [
    "sender", "receiver", "from_acc", "to_acc", "src", "dst", "dest",
    "device", "phone", "mobile", "ip", "beneficiary", "benef", "address",
    "counterparty", "payer", "payee",
]


def load_clean():
    """Return (X, y, df_raw). X is numeric, leakage removed, NaNs filled with 0."""
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"DataSet.csv not found at {DATASET_PATH}\n"
            "Copy your dataset to the repo root and re-run."
        )
    df = pd.read_csv(DATASET_PATH, low_memory=False)

    target_col = df.columns[-1]            # feature 3924 = last column
    y = df[target_col].astype(int)

    drop = [c for c in LEAKAGE_COLS if c in df.columns] + [target_col]
    X = df.drop(columns=drop)

    X = X.dropna(axis=1, how="all")        # drop all-empty cols
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(0)

    print(f"Loaded {len(df)} accounts, {X.shape[1]} usable numeric features "
          f"(dropped leakage: {[c for c in LEAKAGE_COLS if c in df.columns]})")
    print(f"Class balance -> fraud={int(y.sum())}  legit={int((y == 0).sum())}")
    return X, y, df


def find_relationship_columns(df):
    """Return the list of columns that look like real account relationships."""
    found = []
    for c in df.columns:
        lc = str(c).lower()
        if any(h in lc for h in RELATIONSHIP_HINTS):
            found.append(c)
    return found
