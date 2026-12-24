import hashlib
import json
import platform
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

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
# Utility functions
# --------------------------------------------------

def sha256_file(file_path, chunk_size=1024 * 1024):
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_dataset(df, dataset_name):
    """Validate basic dataset integrity before preprocessing."""
    if df.empty:
        raise ValueError(f"{dataset_name} is empty.")

    missing_columns = set(EXCLUDED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if df.isnull().any().any():
        missing_counts = df.isnull().sum()
        missing_counts = missing_counts[missing_counts > 0].to_dict()
        raise ValueError(
            f"{dataset_name} contains missing values: {missing_counts}"
        )

    labels = set(df["label"].unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(
            f"{dataset_name} contains unexpected labels: {sorted(labels)}"
        )

    numeric_columns = df.select_dtypes(include=["number"]).columns
    if len(numeric_columns):
        numeric_values = df[numeric_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"{dataset_name} contains infinite or non-finite numeric values."
            )


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

print("Loading UNSW-NB15 datasets...")

if not TRAIN_FILE.is_file():
    raise FileNotFoundError(f"Training dataset not found: {TRAIN_FILE}")
if not TEST_FILE.is_file():
    raise FileNotFoundError(f"Testing dataset not found: {TEST_FILE}")

df_train = pd.read_csv(TRAIN_FILE)
df_test = pd.read_csv(TEST_FILE)

print(f"Official training dataset: {df_train.shape}")
print(f"Official testing dataset:  {df_test.shape}")


# --------------------------------------------------
# Validate raw datasets
# --------------------------------------------------

EXCLUDED_COLUMNS = ["id", "label", "attack_cat"]

validate_dataset(df_train, "Official training dataset")
validate_dataset(df_test, "Official testing dataset")

if df_train.columns.tolist() != df_test.columns.tolist():
    raise ValueError(
        "Training and testing datasets do not have identical columns "
        "in the same order."
    )


# --------------------------------------------------
# Separate features and targets
# --------------------------------------------------

X = df_train.drop(columns=EXCLUDED_COLUMNS)
y = df_train["label"].astype(np.int64)
attack_cat = df_train["attack_cat"].astype(str)

X_test_raw = df_test.drop(columns=EXCLUDED_COLUMNS)
y_test = df_test["label"].astype(np.int64)
attack_cat_test = df_test["attack_cat"].astype(str)

if X.columns.tolist() != X_test_raw.columns.tolist():
    raise ValueError("Training and testing feature columns do not match.")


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

identified_features = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
if len(identified_features) != len(set(identified_features)):
    raise ValueError("A feature has been assigned to multiple feature groups.")

if set(identified_features) != set(X_train_raw.columns):
    unclassified = sorted(set(X_train_raw.columns) - set(identified_features))
    raise ValueError(f"Some input features were not classified: {unclassified}")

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
# Validate transformed data and convert to float32
# --------------------------------------------------

for split_name, features in [
    ("training", X_train_processed),
    ("validation", X_val_processed),
    ("testing", X_test_processed)
]:
    if not np.isfinite(features).all():
        raise ValueError(
            f"The processed {split_name} features contain non-finite values."
        )

X_train_processed = X_train_processed.astype(np.float32)
X_val_processed = X_val_processed.astype(np.float32)
X_test_processed = X_test_processed.astype(np.float32)

if not (
    X_train_processed.shape[1]
    == X_val_processed.shape[1]
    == X_test_processed.shape[1]
):
    raise ValueError("Processed feature dimensions differ between splits.")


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


save_dataset("train.npz", X_train_processed, y_train, attack_cat_train)
save_dataset("validation.npz", X_val_processed, y_val, attack_cat_val)
save_dataset("test.npz", X_test_processed, y_test, attack_cat_test)


# --------------------------------------------------
# Save fitted preprocessor
# --------------------------------------------------

joblib.dump(
    preprocessor,
    MODEL_DIR / "unsw_preprocessor.joblib"
)


# --------------------------------------------------
# Extract fitted preprocessing details
# --------------------------------------------------

categorical_encoder = preprocessor.named_transformers_["categorical"]
learned_categories = {
    feature: categories.tolist()
    for feature, categories in zip(
        CATEGORICAL_FEATURES,
        categorical_encoder.categories_
    )
}

transformed_feature_names = preprocessor.get_feature_names_out().tolist()

if len(transformed_feature_names) != X_train_processed.shape[1]:
    raise ValueError(
        "The number of transformed feature names does not match "
        "the processed feature dimension."
    )


# --------------------------------------------------
# Save experiment metadata
# --------------------------------------------------

metadata = {
    "dataset": "UNSW-NB15",
    "input_files": {
        "training": {
            "filename": TRAIN_FILE.name,
            "sha256": sha256_file(TRAIN_FILE),
            "records": len(df_train)
        },
        "testing": {
            "filename": TEST_FILE.name,
            "sha256": sha256_file(TEST_FILE),
            "records": len(df_test)
        }
    },
    "random_seed": SEED,
    "split_strategy": "stratified_train_validation_split",
    "validation_size": VALIDATION_SIZE,
    "split_records": {
        "training": len(X_train_raw),
        "validation": len(X_val_raw),
        "testing": len(X_test_raw)
    },
    "label_distribution": {
        "training": {
            str(label): int(count)
            for label, count in y_train.value_counts().sort_index().items()
        },
        "validation": {
            str(label): int(count)
            for label, count in y_val.value_counts().sort_index().items()
        },
        "testing": {
            str(label): int(count)
            for label, count in y_test.value_counts().sort_index().items()
        }
    },
    "numerical_features": NUMERICAL_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "learned_categorical_categories": learned_categories,
    "transformed_feature_names": transformed_feature_names,
    "processed_feature_count": int(X_train_processed.shape[1]),
    "processed_dtype": str(X_train_processed.dtype),
    "excluded_columns": EXCLUDED_COLUMNS,
    "preprocessing_configuration": {
        "numerical_transformer": "StandardScaler",
        "categorical_transformer": "OneHotEncoder",
        "one_hot_handle_unknown": "ignore",
        "column_transformer_remainder": preprocessor.remainder
    },
    "software_versions": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__
    }
}

with open(OUTPUT_DIR / "preprocessing_metadata.json", "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\nPreprocessing completed.")
print(f"Training features:   {X_train_processed.shape}")
print(f"Validation features: {X_val_processed.shape}")
print(f"Testing features:    {X_test_processed.shape}")

print("\nTraining label distribution:")
print(y_train.value_counts().sort_index())

print("\nValidation label distribution:")
print(y_val.value_counts().sort_index())

print("\nTesting label distribution:")
print(y_test.value_counts().sort_index())

print(f"\nProcessed files saved to: {OUTPUT_DIR}")
print(f"Preprocessing metadata saved to: {OUTPUT_DIR / 'preprocessing_metadata.json'}")
