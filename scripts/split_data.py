import os
import pandas as pd
from sklearn.model_selection import train_test_split

def perform_split():
    # Paths
    base_dir = "c:/uni/4th_Year/customer-churn"
    data_path = os.path.join(base_dir, "data", "cell2celltrain.csv")
    train_path = os.path.join(base_dir, "data", "train.csv")
    test_path = os.path.join(base_dir, "data", "test.csv")
    
    print(f"Reading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    print(f"Original dataset shape: {df.shape}")
    print("\nOriginal Target Distribution:")
    churn_counts = df['Churn'].value_counts(dropna=False)
    churn_pct = df['Churn'].value_counts(normalize=True, dropna=False) * 100
    for idx in churn_counts.index:
        print(f"  {idx}: {churn_counts[idx]} ({churn_pct[idx]:.2f}%)")
        
    # Split
    print("\nPerforming 80/20 stratified split...")
    train_df, test_df = train_test_split(
        df, 
        test_size=0.20, 
        random_state=42, 
        stratify=df['Churn']
    )
    
    # Save
    print(f"Saving training set to {train_path}...")
    train_df.to_csv(train_path, index=False)
    
    print(f"Saving testing set to {test_path}...")
    test_df.to_csv(test_path, index=False)
    
    # Verification
    print("\nVerification:")
    print(f"  Training set shape: {train_df.shape} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Testing set shape:  {test_df.shape} ({len(test_df)/len(df)*100:.1f}%)")
    
    print("\nTraining set Target Distribution:")
    train_counts = train_df['Churn'].value_counts()
    train_pct = train_df['Churn'].value_counts(normalize=True) * 100
    for idx in train_counts.index:
        print(f"  {idx}: {train_counts[idx]} ({train_pct[idx]:.2f}%)")
        
    print("\nTesting set Target Distribution:")
    test_counts = test_df['Churn'].value_counts()
    test_pct = test_df['Churn'].value_counts(normalize=True) * 100
    for idx in test_counts.index:
        print(f"  {idx}: {test_counts[idx]} ({test_pct[idx]:.2f}%)")

if __name__ == "__main__":
    perform_split()
