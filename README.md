# Mule Account & Anomaly Detection System

A high-performance machine learning system designed to identify mule accounts and detect financial anomalies. This repository implements genetic algorithm-based feature selection, CatBoost ensemble models, and network-graph feature engineering to detect rare anomaly/mule classes.

## 🚀 Key Features

- **Genetic Algorithm (NSGA-II) Optimization**: Employs NSGA-II to search the feature space to simultaneously maximize the Macro F1-Score and minimize the number of selected features (targeting sparse subsets under 100 features).
- **CatBoost & Gradient Boosting Models**: Leverages advanced CatBoost classifiers optimized for structured financial datasets with out-of-fold (OOF) scoring to prevent leakage.
- **Graph & Network Analytics (NetworkX)**: Builds transactional network graphs to extract structural features including PageRank score, community detection (Louvain/ID/size/fraud density), node degree, and attribute-based risk scores to flag clusters of suspicious activities.
- **Asymmetric Mutation & Sparse Init**: Optimizes genetic search convergence speed and prevents feature bloat by initializing with a low probability of feature selection and using asymmetric mutations.
- **Explainability & Feature Importance**: Generates detailed feature importance rankings, OOF score logs, and JSON specifications for selected features.

## 📁 Repository Structure

- `genetic_algorithm_*.py` - Iterative improvements of the genetic algorithm pipeline (V1 to V4).
- `detect_anomalies.py` - Evaluates trained models and predicts/flags potential mule accounts.
- `GPT/` - Work done by GPT agents:
  - `phase1a_catboost.py` - CatBoost training with class weights.
  - `phase1b_feat_imp.py` - Extracts top features and ranks their importances.
  - `phase1c_engineering.py` - High-level transactional feature engineering.
  - `phase2a_networkx.py` - Builds network graphs from transactions.
  - `phase2b_graph_features.py` - Extracts and evaluates graph/network centrality and community features.
- `claude/` - Work done by Claude agents:
  - `phase1a_catboost.py` - Claude's baseline CatBoost pipeline.
  - `phase13_final.py` - Final deployment script integrating various models.
- `.gitignore` - Excludes local datasets (`DataSet.csv`), virtual environments, serialized model files (`*.pkl`), and CatBoost system files (`catboost_info/`).

## 🛠️ Getting Started

### 1. Installation
Clone the repository and install required dependencies:
```bash
pip install pandas numpy scikit-learn deap joblib networkx catboost
```

### 2. Prepare the Dataset
Place the raw data in the root directory under the filename `DataSet.csv` (this file is automatically ignored by Git to avoid uploading large data payloads).

### 3. Run CatBoost Baseline & Feature Selection
Train the initial boosting model:
```bash
python GPT/phase1a_catboost.py
```

### 4. Run Network Graph Extraction
Construct the transaction network and compute graph features:
```bash
python GPT/phase2a_networkx.py
python GPT/phase2b_graph_features.py
```

### 5. Run the Genetic Optimization
Execute the latest iteration of the genetic algorithm to perform feature selection:
```bash
python genetic_algorithm_v4.py
```

