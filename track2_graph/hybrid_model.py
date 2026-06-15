"""
Track 2 — Part B: Hybrid model = tabular features + NetworkX graph features.

Uses honest 5-fold out-of-fold validation (same standard as Track 1) so results
are directly comparable to Track 1 (ROC-AUC 0.967 / PR-AUC 0.81 / Recall 0.64).

Run (after graph_features.py):  python track2_graph/hybrid_model.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score)

from common import load_clean

HERE = os.path.dirname(os.path.abspath(__file__))


def get_model():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=400, learning_rate=0.03,
                              num_leaves=31, class_weight="balanced",
                              subsample=0.8, colsample_bytree=0.8, random_state=42)
    except Exception:
        from sklearn.ensemble import RandomForestClassifier
        print("lightgbm not installed -> using RandomForest")
        return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                      n_jobs=-1, random_state=42)


def main():
    X, y, _ = load_clean()

    gf_path = os.path.join(HERE, "graph_features.csv")
    if not os.path.exists(gf_path):
        raise FileNotFoundError("Run track2_graph/graph_features.py first.")
    gf = pd.read_csv(gf_path)
    graph_cols = ["degree_centrality", "pagerank", "clustering", "betweenness"]
    X = X.reset_index(drop=True)
    for c in graph_cols:
        X[c] = gf[c].values  # row order matches account_idx

    print(f"Hybrid feature matrix: {X.shape}")

    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        model = get_model()
        model.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        print(f"  fold {fold} done")

    pred = (oof >= 0.5).astype(int)
    print("\n=== Hybrid (tabular + graph) out-of-fold results ===")
    print(f"ROC-AUC  : {roc_auc_score(y, oof):.3f}")
    print(f"PR-AUC   : {average_precision_score(y, oof):.3f}")
    print(f"Recall   : {recall_score(y, pred):.3f}")
    print(f"Precision: {precision_score(y, pred, zero_division=0):.3f}")

    # top-K alert hit rate (compare to Track 1's 'top 100 -> 63/81')
    order = np.argsort(-oof)
    for k in (100, 200):
        hits = int(y.iloc[order[:k]].sum())
        print(f"Top {k} alerts: caught {hits} / {int(y.sum())} mules")

    out = pd.DataFrame({"account_idx": range(len(y)),
                        "risk_score": oof, "target": y.values})
    out.sort_values("risk_score", ascending=False).to_csv(
        os.path.join(HERE, "hybrid_risk_scores.csv"), index=False)
    print(f"\nSaved {os.path.join(HERE, 'hybrid_risk_scores.csv')}")


if __name__ == "__main__":
    main()
