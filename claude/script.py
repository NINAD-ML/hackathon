import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')

print("=== Phase 1 ===")
print(df['F3924'].value_counts())
print(df['F3924'].value_counts(normalize=True).round(3))
print("Missing in target:", df['F3924'].isnull().sum())

print("\n=== Phase 2 ===")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("\nData types:\n", df.dtypes.value_counts())
print("\nFirst 3 rows:\n", df.head(3))

print("\n=== Phase 3 ===")
known = ['F115','F321','F527','F531','F670',
         'F1692','F2082','F2122','F2582','F2678',
         'F2737','F2956','F3043','F3836','F3887',
         'F3889','F3891','F3894']

# Find available known features
available_known = [col for col in known if col in df.columns]
missing_known = [col for col in known if col not in df.columns]

if missing_known:
    print(f"Warning: Missing features in dataset: {missing_known}")

print("Missing %")
print(df[available_known].isnull().mean().round(3))

print("Mean by class")
num_available_known = df[available_known].select_dtypes(include='number').columns
print(df.groupby('F3924')[num_available_known].mean().round(3))

print("Value ranges")
print(df[available_known].describe().round(2))

print("\n=== Phase 4 ===")
audit = pd.DataFrame({
    'dtype': df.drop('F3924', axis=1, errors='ignore').dtypes,
    'missing_pct': df.drop('F3924', axis=1, errors='ignore').isnull().mean().round(3),
    'unique_count': df.drop('F3924', axis=1, errors='ignore').nunique(),
    'min': df.drop('F3924', axis=1, errors='ignore').min(numeric_only=True),
    'max': df.drop('F3924', axis=1, errors='ignore').max(numeric_only=True),
    'variance': df.drop('F3924', axis=1, errors='ignore').var(numeric_only=True).round(4)
})

print("Columns with >80% missing:", (audit['missing_pct'] > 0.8).sum())
print("Constant columns:", (audit['unique_count'] == 1).sum())
print("Binary columns:", (audit['unique_count'] == 2).sum())
print("\nMissingness distribution:")
print(pd.cut(audit['missing_pct'], 
             bins=[-0.01, 0.1, 0.3, 0.5, 0.8, 1.0]).value_counts().sort_index())

print("\n=== Phase 5 ===")
cat_cols = df.select_dtypes(include=['object', 'category']).columns
print("Categorical columns found:", list(cat_cols))

for col in cat_cols:
    print(f"\n{col}:\n", df[col].value_counts())

print("\n=== Phase 6 ===")
num_available_known = df[available_known].select_dtypes(include='number').columns
temp_df = df[list(num_available_known) + ['F3924']].dropna()
X = temp_df[num_available_known]
y = temp_df['F3924']

if not X.empty:
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    scores = cross_val_score(rf, X, y, cv=5, scoring='roc_auc')
    print("ROC-AUC with known features only:", scores.round(3))
    print("Mean:", scores.mean().round(3))
else:
    print("No data left after dropna() for known features.")
