# Track 2 — Graph-Based Mule Detection (NetworkX + GNN)

> **Paste this entire file into Cursor / Codex / any coding LLM as the task brief.**
> It is self-contained: it explains the problem, what already exists (Track 1), and exactly
> what to build for Track 2.

---

## 0. Your Role

You are a senior ML engineer. Build an **alternative, graph-based** mule-account detection
pipeline in this repo. Track 1 (tabular LightGBM/RandomForest) already exists. Do **not**
modify Track 1 files — add new code under a `track2_graph/` folder.

Work in small, runnable steps. After each step print a short result summary. Stop and ask
if the required relationship/transaction data is missing (see the Reality Check in §5).

---

## 1. Problem

Banks face cyber-enabled fraud using **mule accounts** that receive, transfer, and conceal
fraudulent funds across channels. Rule-based monitoring misses evolving patterns.

**Goal:** classify accounts as **suspicious/mule** vs **legitimate** from anonymized banking
features, then go further and detect **fraud rings** (networks of connected mules).

- **Target column:** feature `3924` (1 = mule/fraud, 0 = legit).
- **Bank-flagged useful features:** F115, F321, F527, F531, F670, F1692, F2082, F2122,
  F2582, F2678, F2737, F2956, F3043, F3836, F3887, F3889, F3891, F3894.

---

## 2. Dataset Facts (already audited in Track 1)

- Place raw data at repo root as `DataSet.csv` (git-ignored).
- **9082 rows** (accounts), **3925 columns**.
- **Class imbalance:** 81 fraud / 9001 legit (~0.9% positive).
- **Quality issues:** ~906 columns >80% missing; many constant columns; many binary columns.
- **Leakage — REMOVE these columns before any modeling:** `Unnamed: 0`, `F2230`, `F3912`
  (they directly/indirectly reveal the target and produce a fake ROC-AUC ≈ 1.0).
- Features F3799, F3805, F3811 separate classes well (legit = large balances/volumes,
  fraud = much smaller) — good candidate node features.

**Track 1 honest results (5-fold out-of-fold):** ROC-AUC 0.967, PR-AUC 0.81,
Recall 0.64, Precision 0.96. Top-100 risk-ranked alerts caught 63 of 81 mules.
**Track 2 should aim to beat recall by exploiting account connectivity.**

---

## 3. Why Graphs

Tabular ML treats every account as independent. Real mule networks are **connected** via
transfers, shared devices, phones, IPs, and shared beneficiaries. A mule that looks normal
in isolation is suspicious if it sits next to known mules.

- **NetworkX answers:** "Is this account part of a suspicious *network*?"
- **GNN answers:** "Is this account a mule, given its own features *and its neighbours*?"

---

## 4. What To Build

### Part A — NetworkX analysis (`track2_graph/build_graph.py`, `graph_features.py`)
1. Load `DataSet.csv`, drop leakage columns, keep target `3924`.
2. **Construct the account graph** (see §5 for edge sources). Node = account.
3. Compute per-node graph features:
   - Degree centrality (mules often become hubs)
   - Betweenness centrality (mules sit mid money-flow / in chains)
   - PageRank
   - Clustering coefficient
   - Community ID via **Louvain / greedy modularity** (fraud-ring discovery)
4. Output `track2_graph/graph_features.csv` (account_id + the metrics above) and a list of
   suspected fraud rings (community → member accounts, flagged if community fraud-rate high).

### Part B — Hybrid model (`track2_graph/hybrid_model.py`)
- Concatenate Track-1 selected tabular features **+** the NetworkX graph features.
- Train LightGBM/RandomForest with `class_weight`/`scale_pos_weight` for imbalance.
- Evaluate with **5-fold out-of-fold** (not a single split): report ROC-AUC, PR-AUC,
  Recall, Precision, plus top-K alert hit-rate. Compare against Track 1 numbers in §2.

### Part C — GNN (`track2_graph/gnn_model.py`)
- Use **PyTorch Geometric**. Build a `Data(x, edge_index, y)` object:
  - `x` = cleaned, imputed, scaled account features (F1…F3923 minus leakage/constants).
  - `edge_index` = the relationship edges from §5.
  - `y` = target `3924`.
- Train **GraphSAGE** (primary) and optionally **GCN** / **GAT**. Use a masked train/val/test
  split, weighted loss for imbalance, early stopping on val PR-AUC.
- Output per-account `P(mule)` and a risk ranking. Compare to Parts A/B.

### Deliverables
- Runnable scripts + a short `track2_graph/README.md` with results table and how to run.
- `requirements_track2.txt`: `networkx python-louvain pandas numpy scikit-learn lightgbm
  torch torch-geometric`.

---

## 5. ⚠️ Reality Check — READ FIRST

NetworkX/GNN need **edges**. Before coding Parts A/C, determine what relationship signal exists:

- **If the dataset has transaction / relationship columns** (sender, receiver, device id,
  phone, IP, beneficiary, shared address): build edges directly (e.g. Sender→Receiver,
  or connect accounts sharing a device/phone/IP). This is the real graph — prefer it.
- **If it is strictly one row per account with no relationship columns:** a true transaction
  graph is impossible. Then build a **similarity / k-NN graph** as a documented proxy:
  connect accounts whose feature vectors are highly similar (cosine/Euclidean k-NN on the
  cleaned features). State clearly in the README that edges are similarity-based, not real
  money flow, so reviewers understand the limitation.

**First action:** inspect `DataSet.csv` columns and print which relationship columns (if any)
exist, then tell me which edge strategy you'll use before proceeding.

---

## 6. Guardrails
- Never train on leakage columns (`Unnamed: 0`, F2230, F3912).
- Always validate with out-of-fold CV; never trust a 0.99+ AUC — investigate it.
- Keep Track 1 files untouched; all new work under `track2_graph/`.
- Prioritise **recall on the 81 mules** and ring detection over raw accuracy.

## 7. Repo Context (existing Track 1)
- `genetic_algorithm_v4.py` — NSGA-II feature selection + RandomForest (latest).
- `detect_anomalies.py` — scores/flags mules from a trained model.
- `best_features_v*.json`, `best_model_v*.pkl` — selected features / trained models to reuse.
- `claude/` and `GPT/` — phase-by-phase Track 1 experiment scripts and outputs.
