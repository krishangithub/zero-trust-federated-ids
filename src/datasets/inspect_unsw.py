import pandas as pd
from pathlib import Path

import numpy as np

DATA_DIR = Path("data/raw/unsw_nb15")

train_file = DATA_DIR / "UNSW_NB15_training-set.csv"
test_file = DATA_DIR / "UNSW_NB15_testing-set.csv"

# Load datasets
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

# Basic information
print("\nTRAINING DATA")
print("Shape:", train_df.shape)
print(train_df.head())

print("\nTESTING DATA")
print("Shape:", test_df.shape)
print(test_df.head())

# Column information
print("\nCOLUMNS")
print(train_df.columns.tolist())

# Target distribution
print("\nTRAINING LABEL DISTRIBUTION")
print(train_df["label"].value_counts())

print("\nATTACK CATEGORY DISTRIBUTION")
print(train_df["attack_cat"].value_counts())

print("\nTRAINING LABEL DISTRIBUTION")
print(train_df["label"].value_counts())

print("\nTESTING LABEL DISTRIBUTION")
print(test_df["label"].value_counts())

print("\nTRAINING ATTACK DISTRIBUTION")
print(train_df["attack_cat"].value_counts())

print("\nTESTING ATTACK DISTRIBUTION")
print(test_df["attack_cat"].value_counts())

print("\nDATA TYPES")
print(train_df.dtypes)

print("\nMISSING VALUES")
print(train_df.isnull().sum())

print("\nDUPLICATE RECORDS")
print("Training:", train_df.duplicated().sum())
print("Testing:", test_df.duplicated().sum())

categorical_columns = ["proto", "service", "state"]

print("\nCATEGORICAL FEATURE DISTRIBUTION")

for column in categorical_columns:
    print(f"\n{column.upper()}")
    print("Unique values:", train_df[column].nunique())
    print(train_df[column].value_counts().head(20))


numeric_columns = train_df.select_dtypes(include="number").columns

print("\nINFINITE VALUES")

for column in numeric_columns:
    train_inf = np.isinf(train_df[column]).sum()
    test_inf = np.isinf(test_df[column]).sum()

    if train_inf > 0 or test_inf > 0:
        print(
            f"{column}: "
            f"Training={train_inf}, Testing={test_inf}"
        )

print("\nNUMERICAL FEATURE SUMMARY")
print(train_df[numeric_columns].describe().T)