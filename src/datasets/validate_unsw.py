import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/unsw_nb15/verified")

train_file = DATA_DIR / "UNSW_NB15_training-set.csv"
test_file = DATA_DIR / "UNSW_NB15_testing-set.csv"

train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

print("DATASET VALIDATION")
print("-" * 40)

print("\nTRAINING DATA")
print("Shape:", train_df.shape)
print("Label distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nTESTING DATA")
print("Shape:", test_df.shape)
print("Label distribution:")
print(test_df["label"].value_counts().sort_index())

print("\nCOLUMN VALIDATION")
print("Same columns:", train_df.columns.equals(test_df.columns))
print("Training columns:", len(train_df.columns))
print("Testing columns:", len(test_df.columns))

print("\nTARGET VALIDATION")
print("Training labels:", sorted(train_df["label"].unique()))
print("Testing labels:", sorted(test_df["label"].unique()))

print("\nATTACK CATEGORIES")
print(train_df["attack_cat"].value_counts())