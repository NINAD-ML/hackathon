import pandas as pd
import numpy as np
import random
import time
import json
import joblib
import multiprocessing
import warnings

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from deap import base, creator, tools, algorithms

warnings.filterwarnings('ignore')

# --- Configuration ---
DATASET_PATH = 'DataSet.csv'
TARGET_COLUMN_INDEX = -1  # Assuming the last column is the target.
POPULATION_SIZE = 40      # Number of individuals in the population
NUM_GENERATIONS = 15      # Number of generations to evolve

def load_data():
    # Only print loading message from the main process
    if multiprocessing.current_process().name == 'MainProcess':
        print(f"Loading FULL data from {DATASET_PATH}...")
        
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    target_col = df.columns[TARGET_COLUMN_INDEX]
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Preprocessing
    X = X.dropna(axis=1, how='all')
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(0)
    
    # --- Mule Account Target Conversion ---
    # Convert anything > 0 to 1 (Mule Account), keep 0 as 0 (Normal Account)
    y = pd.to_numeric(y, errors='coerce').fillna(0)
    y = (y > 0).astype(int)
        
    feature_names = X.columns.tolist()
    return X, y, feature_names

# Load data globally so all spawned worker processes have access to it
X_global, y_global, feature_names_global = load_data()

# --- DEAP Setup ---
# Multi-objective: Maximize F1-Score (1.0) and minimize number of features (-1.0)
creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0))
creator.create("Individual", list, fitness=creator.FitnessMulti)

def evaluate(individual):
    """
    Evaluates an individual using Macro F1-score and Stratified K-Folds.
    Returns (f1_score, num_features)
    """
    selected_indices = [i for i, val in enumerate(individual) if val == 1]
    num_features = len(selected_indices)
    
    # If no features selected, return terrible fitness
    if num_features == 0:
        return (0.0, float('inf'))
        
    X_selected = X_global.iloc[:, selected_indices]
    
    # Use RandomForest with balanced class weights to hunt for rare mules
    clf = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42, class_weight='balanced', n_jobs=1)
    
    # Use Stratified K-Folds to ensure mules are evenly distributed across train/test batches
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Evaluate using macro F1-score (harmonic mean of precision and recall for both classes)
    scores = cross_val_score(clf, X_selected, y_global, cv=cv, scoring='f1_macro', n_jobs=1)
    
    return (scores.mean(), float(num_features))

def main():
    num_total_features = X_global.shape[1]
    
    if multiprocessing.current_process().name == 'MainProcess':
        print(f"Dataset loaded. Features: {num_total_features}, Total Samples: {X_global.shape[0]}")
        print(f"Mule Accounts (1): {sum(y_global == 1)}")
        print(f"Normal Accounts (0): {sum(y_global == 0)}")
    
    toolbox = base.Toolbox()
    
    # 1. Enable Multiprocessing (Evaluates individuals in parallel)
    pool = multiprocessing.Pool(processes=multiprocessing.cpu_count())
    toolbox.register("map", pool.map)
    
    # 2. Define individuals (Binary array)
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, num_total_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # 3. Define genetic operations
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    
    # 4. Use NSGA-II selection
    toolbox.register("select", tools.selNSGA2)

    pop = toolbox.population(n=POPULATION_SIZE)
    pareto_front = tools.ParetoFront()
    
    # Track statistics during evolution
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg_f1", lambda x: np.mean([val[0] for val in x]))
    stats.register("max_f1", lambda x: np.max([val[0] for val in x]))
    stats.register("min_feat", lambda x: np.min([val[1] for val in x]))
    stats.register("avg_feat", lambda x: np.mean([val[1] for val in x]))

    print(f"\nStarting Multi-Objective Evolution using NSGA-II")
    print(f"Population: {POPULATION_SIZE}, Generations: {NUM_GENERATIONS}, CPU Cores: {multiprocessing.cpu_count()}")
    start_time = time.time()
    
    # Execute the NSGA-II algorithm
    pop, log = algorithms.eaMuPlusLambda(pop, toolbox, mu=POPULATION_SIZE, lambda_=POPULATION_SIZE,
                                         cxpb=0.5, mutpb=0.2, ngen=NUM_GENERATIONS, 
                                         stats=stats, halloffame=pareto_front, verbose=True)
                                   
    pool.close()
    pool.join()
    
    end_time = time.time()
    print(f"\nEvolution finished in {end_time - start_time:.2f} seconds.")
    
    # Find the best individual (trade-off: highest F1-score on the Pareto Front)
    best_ind = max(pareto_front, key=lambda ind: ind.fitness.values[0])
    best_f1 = best_ind.fitness.values[0]
    num_selected = int(best_ind.fitness.values[1])
    
    best_features = [feature_names_global[i] for i, val in enumerate(best_ind) if val == 1]
    
    print("\n" + "="*60)
    print("BEST MODEL FOUND (Maximum F1-Score in Pareto Front):")
    print(f"Macro F1-Score: {best_f1:.4f}")
    print(f"Features Used:  {num_selected} / {num_total_features}")
    print("="*60)
    
    # --- Output Generation ---
    # 1. Save the best features
    with open('best_features_v3.json', 'w') as f:
        json.dump(best_features, f, indent=4)
    print("\n-> Saved selected features to 'best_features_v3.json'")
    
    # 2. Retrain a stronger model on the selected features and save it
    print("-> Retraining final Random Forest model on the best features...")
    final_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    X_best = X_global[best_features]
    final_clf.fit(X_best, y_global)
    
    joblib.dump(final_clf, 'best_model_v3.pkl')
    print("-> Saved final model to 'best_model_v3.pkl'")
    print("\nDone! You can now use 'best_model_v3.pkl' for Mule Account Detection.")

if __name__ == "__main__":
    main()
