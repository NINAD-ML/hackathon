import pandas as pd
import numpy as np
import random
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from deap import base, creator, tools, algorithms
import time
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- Configuration ---
DATASET_PATH = 'DataSet.csv'
TARGET_COLUMN_INDEX = -1  # Assuming the last column is the target.
NUM_ROWS_TO_LOAD = 2000   # Load a subset for speed. Set to None to load the whole dataset.
POPULATION_SIZE = 20      # Number of individuals (feature subsets) in each generation
NUM_GENERATIONS = 10      # Number of generations to evolve

def load_and_preprocess_data():
    print(f"Loading data from {DATASET_PATH}...")
    # 116MB is large and 3924 cols is very wide. We sample to speed up the GA process.
    df = pd.read_csv(DATASET_PATH, nrows=NUM_ROWS_TO_LOAD, low_memory=False)
    
    # Identify target column
    target_col = df.columns[TARGET_COLUMN_INDEX]
    print(f"Target column assumed to be: {target_col}")
    
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Basic Preprocessing:
    # 1. Drop columns that are entirely NA
    X = X.dropna(axis=1, how='all')
    
    # 2. Select only numeric columns for simplicity (GA feature selection usually works on numeric/encoded data)
    X = X.select_dtypes(include=[np.number])
    
    # 3. Fill remaining NAs with 0
    X = X.fillna(0)
    
    # 4. Encode target if it's categorical (like "Savings", "RETAIL" etc.)
    if y.dtype == 'object':
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))
        
    return X, y

def main():
    X, y = load_and_preprocess_data()
    num_features = X.shape[1]
    feature_names = X.columns.tolist()
    
    print(f"Dataset loaded. Features: {num_features}, Samples: {X.shape[0]}")
    print("Setting up Genetic Algorithm for Feature Selection...")

    # We want to maximize the model's accuracy
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    
    # Attribute generator: random binary (1=select feature, 0=drop feature)
    toolbox.register("attr_bool", random.randint, 0, 1)
    
    # Structure initializers
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, num_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # The evaluation function
    def evaluate(individual):
        # Determine which features are active
        selected_indices = [i for i, val in enumerate(individual) if val == 1]
        
        # If no features selected, return 0 fitness
        if len(selected_indices) == 0:
            return (0.0,)
            
        X_selected = X.iloc[:, selected_indices]
        
        # Fast model for evaluation
        clf = DecisionTreeClassifier(random_state=42, max_depth=5)
        
        # 3-fold cross-validation
        scores = cross_val_score(clf, X_selected, y, cv=3, scoring='accuracy')
        return (scores.mean(),)

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=POPULATION_SIZE)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    print(f"Starting Evolution (Population: {POPULATION_SIZE}, Generations: {NUM_GENERATIONS})...")
    start_time = time.time()
    
    # Run the genetic algorithm
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=NUM_GENERATIONS, 
                                   stats=stats, halloffame=hof, verbose=True)
                                   
    end_time = time.time()
    print(f"\nEvolution finished in {end_time - start_time:.2f} seconds.")
    
    best_ind = hof[0]
    best_features = [feature_names[i] for i, val in enumerate(best_ind) if val == 1]
    
    print("\n" + "="*60)
    print(f"Best Model Accuracy: {best_ind.fitness.values[0]:.4f}")
    print(f"Number of Features Selected: {len(best_features)} / {num_features}")
    print("Top Features Selected (First 20):")
    print(best_features[:20])
    print("="*60)

if __name__ == "__main__":
    main()
