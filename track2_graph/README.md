# Track 2 — Graph-Based Mule Detection (NetworkX + GNN)

Alternative/advanced approach to Track 1. Answers a different question:

| Track 1 (tabular)            | Track 2 (graph)                          |
|------------------------------|------------------------------------------|
| "Is this account suspicious?"| "Is this account part of a suspicious **network**?" |

## How to run

```bash
pip install -r track2_graph/requirements.txt
# 1. NetworkX: build graph + centrality + fraud-ring (community) detection
python track2_graph/graph_features.py
# 2. Hybrid model: tabular + graph features, 5-fold out-of-fold
python track2_graph/hybrid_model.py
# 3. GNN (GraphSAGE) — needs torch + torch-geometric
python track2_graph/gnn_model.py
```

`DataSet.csv` must be at the repo root (last column = target / feature 3924).

## Edge strategy — auto-detected ⚠️

NetworkX/GNN need **edges**. The code inspects the columns:

- **Real graph** — if relationship columns exist (sender, receiver, device, phone, IP,
  beneficiary, address ...), accounts sharing those values are connected. This is real
  money-flow / shared-identity structure.
- **Similarity graph (fallback)** — if the data is strictly one row per account with no
  relationship columns (the likely case for this anonymized dataset), it builds a **k-NN
  graph on feature similarity**. This is a *documented proxy*, not real money flow — state
  this clearly when presenting results.

The script prints which mode it used.

## Outputs

- `graph_features.csv` — degree / betweenness / pagerank / clustering / community per account
- `fraud_rings.csv` — communities ranked by fraud rate (suspected rings + members)
- `hybrid_risk_scores.csv` — ranked alerts from the hybrid model
- `gnn_scores.csv` — per-account mule probability from GraphSAGE

## Files

- `common.py` — shared data loading, leakage removal, relationship-column detection
- `graph_features.py` — Part A (NetworkX)
- `hybrid_model.py` — Part B (tabular + graph)
- `gnn_model.py` — Part C (GraphSAGE)

## Baseline to beat (Track 1, out-of-fold)

ROC-AUC 0.967 · PR-AUC 0.81 · Recall 0.64 · Precision 0.96 · Top-100 alerts = 63/81 mules.
