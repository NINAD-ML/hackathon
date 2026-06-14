import pandas as pd

def run_phase_1():
    print("Loading dataset...")
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    print("\n--- Phase 1: Dataset Audit ---")

    print("\n1. Dataset shape")
    print(f"Rows = {df.shape[0]}")
    print(f"Columns = {df.shape[1]}")

    print("\n2. Target analysis (F3924)")
    if 'F3924' in df.columns:
        target_counts = df['F3924'].value_counts(dropna=False)
        for val, count in target_counts.items():
            print(f"Class {val} = {count}")
    else:
        print("Target column F3924 not found!")

    print("\n3. Data type inventory")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"{dtype} = {count}")

    print("\n4. Missing value analysis")
    missing_percentage = (df.isnull().sum() / len(df)) * 100
    print(f">90% missing : {(missing_percentage > 90).sum()} features")
    print(f"70-90% : {((missing_percentage > 70) & (missing_percentage <= 90)).sum()} features")
    print(f"50-70% : {((missing_percentage > 50) & (missing_percentage <= 70)).sum()} features")

    print("\n5. Constant features")
    constant_cols = (df.nunique(dropna=False) == 1).sum()
    print(f"Number of constant columns = {constant_cols}")

    print("\n6. Near constant features")
    near_constant_cols = 0
    n_rows = len(df)
    for col in df.columns:
        max_freq = df[col].value_counts(dropna=False).max()
        if max_freq / n_rows > 0.99:
            near_constant_cols += 1
    print(f"Number of near-constant columns = {near_constant_cols}")

    print("\n7. Duplicate rows")
    duplicate_count = df.duplicated().sum()
    print(f"Duplicate row count = {duplicate_count}")

if __name__ == "__main__":
    run_phase_1()
