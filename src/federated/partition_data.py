import json
import numpy as np
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42
NUM_CLIENTS = 4
DIRICHLET_ALPHA = 0.5

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"

OUTPUT_DIR = DATA_DIR / "federated_clients"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load training dataset
# --------------------------------------------------

print("Loading training dataset...")

data = np.load(DATA_DIR / "train.npz")

X = data["X"]
y = data["y"]
attack_cat = data["attack_cat"]

print(f"Total records: {len(X)}")
print(f"Feature count: {X.shape[1]}")

print("\nOriginal label distribution:")
print(pd.Series(y).value_counts().sort_index())


# --------------------------------------------------
# 3. Initialise client partitions
# --------------------------------------------------

rng = np.random.default_rng(SEED)

client_indices = [
    [] for _ in range(NUM_CLIENTS)
]


# --------------------------------------------------
# 4. Distribute each class using Dirichlet sampling
# --------------------------------------------------

classes = np.unique(y)

for class_label in classes:

    class_indices = np.where(y == class_label)[0]

    rng.shuffle(class_indices)

    # Generate client proportions
    proportions = rng.dirichlet(
        np.repeat(DIRICHLET_ALPHA, NUM_CLIENTS)
    )

    # Allocate records according to proportions
    client_counts = rng.multinomial(
        len(class_indices),
        proportions
    )

    start = 0

    for client_id, count in enumerate(client_counts):

        end = start + count

        allocated_indices = class_indices[start:end]

        client_indices[client_id].extend(
            allocated_indices.tolist()
        )

        start = end


# --------------------------------------------------
# 5. Shuffle records within each client
# --------------------------------------------------

for indices in client_indices:
    rng.shuffle(indices)


# --------------------------------------------------
# 6. Save client datasets
# --------------------------------------------------

metadata = {
    "dataset": "UNSW-NB15",
    "partitioning_method": "Dirichlet",
    "dirichlet_alpha": DIRICHLET_ALPHA,
    "number_of_clients": NUM_CLIENTS,
    "random_seed": SEED,
    "clients": []
}

all_allocated_indices = []

print("\nClient data distributions:")

for client_id, indices in enumerate(client_indices):

    indices = np.array(indices, dtype=np.int64)

    all_allocated_indices.extend(indices.tolist())

    X_client = X[indices]
    y_client = y[indices]
    attack_cat_client = attack_cat[indices]

    filename = f"client_{client_id + 1}.npz"

    np.savez_compressed(
        OUTPUT_DIR / filename,
        X=X_client,
        y=y_client,
        attack_cat=attack_cat_client
    )

    label_counts = np.bincount(
        y_client,
        minlength=len(classes)
    )

    client_info = {
        "client_id": client_id + 1,
        "records": len(indices),
        "normal_records": int(label_counts[0]),
        "attack_records": int(label_counts[1]),
        "normal_percentage": float(
            label_counts[0] / len(indices) * 100
        ),
        "attack_percentage": float(
            label_counts[1] / len(indices) * 100
        )
    }

    metadata["clients"].append(client_info)

    print(
        f"Client {client_id + 1}: "
        f"Total={len(indices)}, "
        f"Normal={label_counts[0]}, "
        f"Attack={label_counts[1]}, "
        f"Attack %={client_info['attack_percentage']:.2f}%"
    )


# --------------------------------------------------
# 7. Verify partition integrity
# --------------------------------------------------

all_allocated_indices = np.array(
    all_allocated_indices
)

assert len(all_allocated_indices) == len(X), (
    "Some records are missing or duplicated."
)

assert len(np.unique(all_allocated_indices)) == len(X), (
    "Duplicate records found across clients."
)

assert np.array_equal(
    np.sort(all_allocated_indices),
    np.arange(len(X))
), "Partition does not cover the original training dataset."


# --------------------------------------------------
# 8. Save partition metadata
# --------------------------------------------------

with open(
    OUTPUT_DIR / "partition_metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 9. Final summary
# --------------------------------------------------

print("\nPartition verification successful.")

print(f"Total clients: {NUM_CLIENTS}")
print(f"Total allocated records: {len(all_allocated_indices)}")

print(f"\nClient datasets saved to:")
print(OUTPUT_DIR)