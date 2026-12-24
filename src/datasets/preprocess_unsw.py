import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
VALIDATION_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "verified"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
MODEL_DIR = PROJECT_ROOT / "models" / "preprocessing"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

print("Loading UNSW-NB15 datasets...")

df_train = pd.read_csv(TRAIN_FILE)
df_test = pd.read_csv(TEST_FILE)

print(f"Official training dataset: {df_train.shape}")
print(f"Official testing dataset:  {df_test.shape}")


# --------------------------------------------------
# Separate features and targets
# --------------------------------------------------

EXCLUDED_COLUMNS = ["id", "label", "attack_cat"]

X = df_train.drop(columns=EXCLUDED_COLUMNS)
y = df_train["label"].astype(np.int64)
attack_cat = df_train["attack_cat"].astype(str)

X_test_raw = df_test.drop(columns=EXCLUDED_COLUMNS)
y_test = df_test["label"].astype(np.int64)
attack_cat_test = df_test["attack_cat"].astype(str)


# --------------------------------------------------
# Create stratified training and validation splits
# --------------------------------------------------

X_train_raw, X_val_raw, y_train, y_val, attack_cat_train, attack_cat_val = (
    train_test_split(
        X,
        y,
        attack_cat,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=y
    )
)

print("\nDataset partitioning:")
print(f"Training:   {len(X_train_raw)}")
print(f"Validation: {len(X_val_raw)}")
print(f"Testing:    {len(X_test_raw)}")


# --------------------------------------------------
# Identify numerical and categorical features
# --------------------------------------------------

NUMERICAL_FEATURES = X_train_raw.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

CATEGORICAL_FEATURES = X_train_raw.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print(f"\nNumerical features:    {len(NUMERICAL_FEATURES)}")
print(f"Categorical features:  {len(CATEGORICAL_FEATURES)}")


# --------------------------------------------------
# Build preprocessing pipeline
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            NUMERICAL_FEATURES
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            CATEGORICAL_FEATURES
        )
    ]
)


# --------------------------------------------------
# Fit ONLY on training data
# --------------------------------------------------

print("\nFitting preprocessor on training partition...")

X_train_processed = preprocessor.fit_transform(X_train_raw)

X_val_processed = preprocessor.transform(X_val_raw)

X_test_processed = preprocessor.transform(X_test_raw)


# --------------------------------------------------
# Convert to float32
# --------------------------------------------------

X_train_processed = X_train_processed.astype(np.float32)
X_val_processed = X_val_processed.astype(np.float32)
X_test_processed = X_test_processed.astype(np.float32)


# --------------------------------------------------
# Save processed datasets
# --------------------------------------------------

def save_dataset(filename, X_data, y_data, attack_categories):
    np.savez_compressed(
        OUTPUT_DIR / filename,
        X=X_data,
        y=y_data.to_numpy(dtype=np.int64),
        attack_cat=attack_categories.to_numpy(dtype="U")
    )


save_dataset(
    "train.npz",
    X_train_processed,
    y_train,
    attack_cat_train
)

save_dataset(
    "validation.npz",
    X_val_processed,
    y_val,
    attack_cat_val
)

save_dataset(
    "test.npz",
    X_test_processed,
    y_test,
    attack_cat_test
)


# --------------------------------------------------
# Save fitted preprocessor
# --------------------------------------------------

joblib.dump(
    preprocessor,
    MODEL_DIR / "unsw_preprocessor.joblib"
)


# --------------------------------------------------
# Save experiment metadata
# --------------------------------------------------

metadata = {
    "dataset": "UNSW-NB15",
    "random_seed": SEED,
    "validation_size": VALIDATION_SIZE,
    "training_records": len(X_train_raw),
    "validation_records": len(X_val_raw),
    "testing_records": len(X_test_raw),
    "numerical_features": NUMERICAL_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "processed_feature_count": X_train_processed.shape[1],
    "excluded_columns": EXCLUDED_COLUMNS
}

with open(OUTPUT_DIR / "preprocessing_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\nPreprocessing completed.")

print(f"Training features:   {X_train_processed.shape}")
print(f"Validation features: {X_val_processed.shape}")
print(f"Testing features:    {X_test_processed.shape}")

print("\nTraining label distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nValidation label distribution:")
print(pd.Series(y_val).value_counts().sort_index())

print("\nTesting label distribution:")
print(pd.Series(y_test).value_counts().sort_index())

print(f"\nProcessed files saved to: {OUTPUT_DIR}")