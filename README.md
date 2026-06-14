# Mule Account & Anomaly Detection System

A high-performance machine learning system designed to identify mule accounts and detect financial anomalies. This repository implements genetic algorithm-based feature selection combined with optimized ensemble modeling to detect rare anomaly/mule classes with extreme sparse feature subsets.

## 🚀 Key Features

- **Genetic Algorithm (NSGA-II) Optimization**: Employs NSGA-II to search the feature space to simultaneously maximize the Macro F1-Score and minimize the number of selected features (targeting sparse subsets under 100 features).
- **Asymmetric Mutation & Sparse Init**: Optimizes genetic search convergence speed and prevents feature bloat by initializing with a low probability of feature selection and using asymmetric mutations.
- **Ensemble Classifier**: Uses Random Forest classifiers with balanced class weights to deal with severe class imbalance (rare mule accounts).
- **Multi-Process Parallelism**: Speeds up cross-validation and evaluation phases utilizing python multiprocessing.
- **Explainability**: Outputs JSON files detailing the best feature sets selected by different runs and versions.

## 📁 Repository Structure

- `genetic_algorithm_*.py` - Iterative improvements of the genetic algorithm pipeline (V1 to V4).
- `detect_anomalies.py` - Evaluates trained models and predicts/flags potential mule accounts.
- `ask_deepseek.py` / `deepseek_*.py` - Automated prompt/LLM evaluator configurations.
- `.gitignore` - Excludes local data sets (`DataSet.csv`), virtual environments, and serialized model files (`*.pkl`).

## 🛠️ Getting Started

### 1. Installation
Clone the repository and install required dependencies:
```bash
pip install pandas numpy scikit-learn deap joblib
```

### 2. Prepare the Dataset
Place the raw data in the root directory under the filename `DataSet.csv` (this file is automatically ignored by Git to avoid uploading large data payloads).

### 3. Run the Genetic Optimization
Execute the latest iteration of the genetic algorithm to perform feature selection and train the final model:
```bash
python genetic_algorithm_v4.py
```

### 4. Detect Anomalies
Use the serialized model to detect mule accounts:
```bash
python detect_anomalies.py
```
