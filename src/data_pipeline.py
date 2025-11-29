import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import os

def load_and_process_data():
    # Load data
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    
    # Split data
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    
    # Save to processed
    os.makedirs("data/processed", exist_ok=True)
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("Data processed and saved to data/processed/")

if __name__ == "__main__":
    load_and_process_data()
