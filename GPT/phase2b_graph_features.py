import pandas as pd
import numpy as np
import networkx as nx
from networkx.algorithms.community import louvain_communities, greedy_modularity_communities

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score, f1_score
from catboost import CatBoostClassifier

import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "/Users/ninad/hackathon/DataSet.csv"
TARGET = "F3924"
DROP_COLS = ["Unnamed: 0", "F2230", "F3912"]
RANDOM_STATE = 42
N_SPLITS = 5

print("Loading data...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

high_missing_cols = [c for c in df.columns if df[c].isnull().mean() > 0.80]
df = df.drop(columns=high_missing_cols, errors="ignore")
constant_cols = [c for c in df.columns if c != TARGET and df[c].nunique(dropna=False) <= 1]
df = df.drop(columns=constant_cols)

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

GRAPH_COLS = ["F3886", "F3889", "F3890", "F3891", "F3892", "F3893"]

print("Building graph...")
G = nx.Graph()

for idx in df.index:
    G.add_node(f"ACC_{idx}", node_type="account")

acc_attributes = {idx: [] for idx in df.index}

for c in GRAPH_COLS:
    if c not in df.columns: continue
    for idx, row in df.iterrows():
        val = row[c]
        attr_node = f"{c}_{val}"
        if not G.has_node(attr_node):
            G.add_node(attr_node, node_type="attribute")
        G.add_edge(f"ACC_{idx}", attr_node)
        acc_attributes[idx].append(attr_node)

print(f"Graph created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

print("Running community detection...")
try:
    communities = list(louvain_communities(G, seed=42))
except ImportError:
    communities = list(greedy_modularity_communities(G))

acc_to_comm = {}
comm_sizes = {}
for i, comm in enumerate(communities):
    comm_sizes[i] = len(comm)
    for node in comm:
        if node.startswith("ACC_"):
            idx = int(node.split("_")[1])
            acc_to_comm[idx] = i

df['community_id'] = df.index.map(acc_to_comm)
df['community_size'] = df['community_id'].map(comm_sizes)
df['community_id'] = df['community_id'].astype(str)

print("Calculating degree and pagerank...")
degree_dict = dict(G.degree())
df['account_degree'] = [degree_dict[f"ACC_{i}"] for i in df.index]

pr_dict = nx.pagerank(G, alpha=0.85)
df['pagerank_score'] = [pr_dict[f"ACC_{i}"] for i in df.index]

y = df[TARGET].astype(int)
X = df.drop(columns=[TARGET])
cat_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("string")]
cat_idx = [X.columns.get_loc(c) for c in cat_cols]

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
oof_prob = np.zeros(len(X), dtype=float)

print("Starting 5-fold CV for Model B (with Graph Features)...")
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
    
    train_df_comm = pd.DataFrame({'comm': X_tr['community_id'], 'fraud': y_tr})
    comm_density = train_df_comm.groupby('comm')['fraud'].mean()
    X_tr['community_fraud_density'] = X_tr['community_id'].map(comm_density).fillna(0)
    X_va['community_fraud_density'] = X_va['community_id'].map(comm_density).fillna(0)
    
    attr_risk_dict = {}
    train_indices_set = set(tr_idx)
    
    attribute_nodes = [n for n, attr in G.nodes(data=True) if attr.get("node_type") == "attribute"]
    for attr_node in attribute_nodes:
        acc_neighbors = [n for n in G.neighbors(attr_node) if n.startswith("ACC_")]
        train_acc_neighbors = [n for n in acc_neighbors if int(n.split("_")[1]) in train_indices_set]
        
        if len(train_acc_neighbors) == 0:
            attr_risk_dict[attr_node] = 0.0
            continue
            
        frauds_in_A = sum(1 for n in train_acc_neighbors if y_tr.loc[int(n.split("_")[1])] == 1)
        attr_risk_dict[attr_node] = frauds_in_A / len(train_acc_neighbors)
    
    def calc_acc_risk(idx):
        connected_attrs = acc_attributes[idx]
        if len(connected_attrs) == 0: return 0.0
        risks = [attr_risk_dict.get(a, 0.0) for a in connected_attrs]
        return sum(risks) / len(risks)
        
    X_tr['attribute_risk_score'] = [calc_acc_risk(i) for i in tr_idx]
    X_va['attribute_risk_score'] = [calc_acc_risk(i) for i in va_idx]

    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str).replace("nan", "Missing").fillna("Missing")
        X_va[c] = X_va[c].astype(str).replace("nan", "Missing").fillna("Missing")

    model = CatBoostClassifier(
        iterations=1200, depth=8, learning_rate=0.03, loss_function="Logloss",
        eval_metric="AUC", auto_class_weights="Balanced", random_seed=RANDOM_STATE,
        verbose=200, early_stopping_rounds=100, allow_writing_files=False,
    )
    model.fit(X_tr, y_tr, cat_features=cat_idx, eval_set=(X_va, y_va), use_best_model=True)
    
    oof_prob[va_idx] = model.predict_proba(X_va)[:, 1]
    print(f"Fold {fold} finished. AUC: {roc_auc_score(y_va, oof_prob[va_idx]):.4f}")
    
    if fold == N_SPLITS:
        feat_imp = pd.DataFrame({"feature": X_tr.columns, "importance": model.get_feature_importance()})
        feat_imp = feat_imp.sort_values("importance", ascending=False)

roc_auc = roc_auc_score(y, oof_prob)
prauc = average_precision_score(y, oof_prob)
pred_05 = (oof_prob >= 0.5).astype(int)
rec = recall_score(y, pred_05, zero_division=0)
prec = precision_score(y, pred_05, zero_division=0)

print("\n=== MODEL B (GRAPH FEATURES) OOF METRICS ===")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {prauc:.4f}")
print(f"Recall@0.5: {rec:.4f}")
print(f"Precision@0.5: {prec:.4f}")

out = pd.DataFrame({"y_true": y.values, "oof_prob": oof_prob})
out = out.sort_values("oof_prob", ascending=False).reset_index(drop=True)
total_mules = int(y.sum())

print("\n=== MODEL B TOP-K CAPTURE ===")
print("K\tMulesFound\tRecall\tPrecision")
for k in [50, 100, 150, 200]:
    topk = out.head(k)
    mules_found = int(topk["y_true"].sum())
    recall_k = mules_found / total_mules if total_mules else 0.0
    precision_k = mules_found / k
    print(f"{k}\t{mules_found}\t\t{recall_k:.4f}\t{precision_k:.4f}")

print("\n=== TOP 20 NEW GRAPH FEATURES BY IMPORTANCE ===")
graph_feature_names = ['community_id', 'community_size', 'community_fraud_density', 'account_degree', 'pagerank_score', 'attribute_risk_score']
graph_fi = feat_imp[feat_imp['feature'].isin(graph_feature_names)]
print(graph_fi.to_string(index=False))
