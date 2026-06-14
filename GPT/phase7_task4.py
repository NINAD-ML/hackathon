import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def run_task_4():
    df = pd.read_csv('/Users/ninad/hackathon/DataSet.csv')
    target_col = 'F3924'
    y = df[target_col]
    
    print("\nTask 4: Individual ROC-AUC for organizer features")
    organizer_features = ['F115', 'F321', 'F527', 'F531', 'F670', 'F1692', 'F2082', 'F2122', 
                          'F2582', 'F2678', 'F2737', 'F2956', 'F3043', 'F3836', 'F3887', 
                          'F3889', 'F3891', 'F3894']
    
    auc_results = {}
    for feat in organizer_features:
        if feat in df.columns:
            series = df[feat].copy()
            series = series.fillna(0)
            
            if series.dtype == 'object':
                series = series.astype(str)
                le = LabelEncoder()
                series = le.fit_transform(series)
            
            try:
                auc = roc_auc_score(y, series)
                if auc < 0.5:
                    auc = 1 - auc
                auc_results[feat] = auc
            except Exception as e:
                auc_results[feat] = f"Error: {e}"
        else:
            auc_results[feat] = "Not Found"
            
    sorted_auc = sorted([(k, v) for k, v in auc_results.items() if isinstance(v, float)], key=lambda x: x[1], reverse=True)
    for feat, auc in sorted_auc:
        print(f"{feat}: {auc:.4f}")
        
    for feat, auc in auc_results.items():
        if not isinstance(auc, float):
            print(f"{feat}: {auc}")

if __name__ == "__main__":
    run_task_4()
