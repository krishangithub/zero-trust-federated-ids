import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42
NUM_CLIENTS = 4
DIRICHLET_ALPHA = 0.5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
INPUT_FILE = DATA_DIR / "train.npz"
OUTPUT_DIR = DATA_DIR / "federated_clients"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Utility functions
# --------------------------------------------------

def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_input(X, y, attack_cat):
    """Validate the input arrays before partitioning."""
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix; received shape {X.shape}.")

    if y.ndim != 1 or attack_cat.ndim != 1:
        raise ValueError("Labels and attack categories must be one-dimensional.")

    if not (len(X) == len(y) == len(attack_cat)):
        raise ValueError("Feature, label and attack-category record counts differ.")

    if len(X) == 0:
        raise ValueError("The training dataset is empty.")

    if not np.issubdtype(X.dtype, np.number):
        raise TypeError(f"Features must be numeric; received dtype {X.dtype}.")

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")

    observed_labels = np.unique(y)
    if not np.array_equal(observed_labels, np.array([0, 1])):
        raise ValueError(
            f"Expected binary labels [0, 1]; found {observed_labels.tolist()}."
        )

    if NUM_CLIENTS < 2:
        raise ValueError("NUM_CLIENTS must be at least 2.")

    if not np.isfinite(DIRICHLET_ALPHA) or DIRICHLET_ALPHA <= 0:
        raise ValueError("DIRICHLET_ALPHA must be a positive finite number.")


def verify_partition(client_indices, total_records):
    """Ensure every source record is assigned to exactly one client."""
    all_indices = np.concatenate(client_indices)

    if len(all_indices) != total_records:
        raise AssertionError(
            f"Allocated {len(all_indices)} records; expected {total_records}."
        )

    if len(np.unique(all_indices)) != total_records:
        raise AssertionError("Duplicate records found across clients.")

    if not np.array_equal(np.sort(all_indices), np.arange(total_records)):
        raise AssertionError("Partition does not cover the original training dataset.")

    if any(len(indices) == 0 for indices in client_indices):
        raise AssertionError("At least one client received no records.")

    return all_indices


# --------------------------------------------------
# 3. Load and validate training dataset
# --------------------------------------------------

print("Loading training dataset...")

with np.load(INPUT_FILE, allow_pickle=False) as data:
    X = data["X"]
    y = data["y"]
    attack_cat = data["attack_cat"]

print(f"Total records: {len(X)}")
print(f"Feature count: {X.shape[1]}")

validate_input(X, y, attack_cat)

print("\nOriginal label distribution:")
print(pd.Series(y).value_counts().sort_index())


# --------------------------------------------------
# 4. Initialise client partitions
# --------------------------------------------------

rng = np.random.default_rng(SEED)

client_indices = [[] for _ in range(NUM_CLIENTS)]


# --------------------------------------------------
# 5. Distribute each binary class using Dirichlet sampling
# --------------------------------------------------

classes = np.unique(y)

for class_label in classes:
    class_indices = np.where(y == class_label)[0]

    rng.shuffle(class_indices)

    # Sample one client-proportion vector for this binary class.
    proportions = rng.dirichlet(
        np.repeat(DIRICHLET_ALPHA, NUM_CLIENTS)
    )

    # Allocate all records of this class using a multinomial draw.
    client_counts = rng.multinomial(
        len(class_indices),
        proportions
    )

    start = 0

    for client_id, count in enumerate(client_counts):
        end = start + count
        allocated_indices = class_indices[start:end]

        client_indices[client_id].extend(allocated_indices.tolist())
        start = end

    if start != len(class_indices):
        raise AssertionError(
            f"Class {class_label}: allocation did not consume all records."
        )


# --------------------------------------------------
# 6. Shuffle records within each client
# --------------------------------------------------

for indices in client_indices:
    rng.shuffle(indices)

client_indices = [
    np.asarray(indices, dtype=np.int64)
    for indices in client_indices
]


# --------------------------------------------------
# 7. Verify partition integrity before writing files
# --------------------------------------------------

all_allocated_indices = verify_partition(client_indices, len(X))

print("\nPartition integrity checks passed.")


# --------------------------------------------------
# 8. Save client datasets and detailed metadata
# --------------------------------------------------

metadata = {
    "dataset": "UNSW-NB15",
    "source_file": INPUT_FILE.name,
    "source_file_sha256": sha256_file(INPUT_FILE),
    "partitioning_method": "Class-wise Dirichlet sampling",
    "partitioning_target": "Binary label",
    "dirichlet_alpha": DIRICHLET_ALPHA,
    "number_of_clients": NUM_CLIENTS,
    "random_seed": SEED,
    "total_records": int(len(X)),
    "feature_count": int(X.shape[1]),
    "label_distribution": {
        str(int(label)): int(count)
        for label, count in zip(*np.unique(y, return_counts=True))
    },
    "software_versions": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    },
    "clients": [],
}

print("\nClient data distributions:")

for client_id, indices in enumerate(client_indices):
    X_client = X[indices]
    y_client = y[indices]
    attack_cat_client = attack_cat[indices]

    filename = f"client_{client_id + 1}.npz"
    output_file = OUTPUT_DIR / filename

    np.savez_compressed(
        output_file,
        X=X_client,
        y=y_client,
        attack_cat=attack_cat_client
    )

    label_values, label_value_counts = np.unique(
        y_client,
        return_counts=True
    )
    label_counts = {
        int(label): int(count)
        for label, count in zip(label_values, label_value_counts)
    }

    normal_count = label_counts.get(0, 0)
    attack_count = label_counts.get(1, 0)
    client_records = len(indices)

    attack_category_values, attack_category_counts = np.unique(
        attack_cat_client.astype(str),
        return_counts=True
    )

    attack_category_distribution = {
        str(category): {
            "records": int(count),
            "percentage": float(count / client_records * 100)
        }
        for category, count in zip(
            attack_category_values,
            attack_category_counts
        )
    }

    client_info = {
        "client_id": client_id + 1,
        "filename": filename,
        "records": int(client_records),
        "normal_records": normal_count,
        "attack_records": attack_count,
        "normal_percentage": float(normal_count / client_records * 100),
        "attack_percentage": float(attack_count / client_records * 100),
        "label_distribution": {
            str(label): {
                "records": count,
                "percentage": float(count / client_records * 100)
            }
            for label, count in label_counts.items()
        },
        "attack_category_distribution": attack_category_distribution,
        "client_file_sha256": sha256_file(output_file),
    }

    metadata["clients"].append(client_info)

    print(
        f"Client {client_id + 1}: "
        f"Total={client_records}, "
        f"Normal={normal_count}, "
        f"Attack={attack_count}, "
        f"Attack %={client_info['attack_percentage']:.2f}%"
    )


# --------------------------------------------------
# 9. Verify saved client files
# --------------------------------------------------

for client_id, indices in enumerate(client_indices):
    filename = f"client_{client_id + 1}.npz"

    with np.load(OUTPUT_DIR / filename, allow_pickle=False) as saved:
        if not np.array_equal(saved["X"], X[indices]):
            raise AssertionError(f"{filename}: saved features do not match allocation.")

        if not np.array_equal(saved["y"], y[indices]):
            raise AssertionError(f"{filename}: saved labels do not match allocation.")

        if not np.array_equal(saved["attack_cat"], attack_cat[indices]):
            raise AssertionError(
                f"{filename}: saved attack categories do not match allocation."
            )


# --------------------------------------------------
# 10. Save partition metadata
# --------------------------------------------------

metadata_path = OUTPUT_DIR / "partition_metadata.json"

with metadata_path.open("w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)


# --------------------------------------------------
# 11. Final summary
# --------------------------------------------------

print("\nPartition verification successful.")
print(f"Total clients: {NUM_CLIENTS}")
print(f"Total allocated records: {len(all_allocated_indices)}")
print(f"Partition metadata saved to: {metadata_path}")
print(f"Client datasets saved to: {OUTPUT_DIR}")
