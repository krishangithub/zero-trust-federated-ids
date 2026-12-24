import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42

NUM_CLIENTS = 4
COMMUNICATION_ROUNDS = 20
LOCAL_EPOCHS = 2

BATCH_SIZE = 256
LEARNING_RATE = 0.001

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
CLIENT_DIR = DATA_DIR / "federated_clients"
MODEL_DIR = PROJECT_ROOT / "models" / "federated"
RESULT_DIR = PROJECT_ROOT / "results" / "federated"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXPECTED_TRAINING_RECORDS = 140272
EXPECTED_INPUT_FEATURES = 192


# --------------------------------------------------
# 2. Reproducibility and provenance helpers
# --------------------------------------------------

def sha256_file(path):
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_arrays(X, y, dataset_name, expected_features=None):
    """Validate feature and label arrays before constructing tensors."""
    if X.ndim != 2:
        raise ValueError(
            f"{dataset_name}: expected a 2-D feature array; got shape {X.shape}."
        )

    if y.ndim != 1:
        raise ValueError(
            f"{dataset_name}: expected a 1-D label array; got shape {y.shape}."
        )

    if len(X) == 0:
        raise ValueError(f"{dataset_name}: dataset is empty.")

    if len(X) != len(y):
        raise ValueError(
            f"{dataset_name}: feature and label counts differ "
            f"({len(X)} versus {len(y)})."
        )

    if expected_features is not None and X.shape[1] != expected_features:
        raise ValueError(
            f"{dataset_name}: expected {expected_features} features; "
            f"got {X.shape[1]}."
        )

    if not np.issubdtype(X.dtype, np.number):
        raise TypeError(f"{dataset_name}: features must be numeric.")

    if not np.isfinite(X).all():
        raise ValueError(f"{dataset_name}: features contain NaN or infinity.")

    if not np.isin(np.unique(y), [0, 1]).all():
        raise ValueError(f"{dataset_name}: labels must be binary (0 and 1).")

    return X.shape[1]


def load_npz_arrays(path, dataset_name):
    """Load X and y from an NPZ file and validate their basic structure."""
    if not path.is_file():
        raise FileNotFoundError(f"{dataset_name} file not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        missing = {"X", "y"} - set(data.files)
        if missing:
            raise KeyError(
                f"{dataset_name}: missing required NPZ arrays: {sorted(missing)}"
            )

        X = data["X"]
        y = data["y"]

    return X, y




def main():
    """Run the FedAvg experiment."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Using device: {DEVICE}")


    # --------------------------------------------------
    # 3. Load and validate validation dataset
    # --------------------------------------------------

    print("\nLoading validation dataset...")

    VALIDATION_FILE = DATA_DIR / "validation.npz"
    X_val, y_val = load_npz_arrays(VALIDATION_FILE, "Validation dataset")
    input_features = validate_arrays(
        X_val, y_val, "Validation dataset", EXPECTED_INPUT_FEATURES
    )

    if set(np.unique(y_val).tolist()) != {0, 1}:
        raise ValueError(
            "Validation dataset must contain both classes for ROC-AUC evaluation."
        )

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Validation records: {len(X_val)}")
    print(f"Input features: {input_features}")


    # --------------------------------------------------
    # 4. Load and validate client datasets
    # --------------------------------------------------

    print("\nLoading client datasets...")

    client_datasets = []
    client_sizes = []
    client_files = []

    for client_id in range(1, NUM_CLIENTS + 1):
        client_file = CLIENT_DIR / f"client_{client_id}.npz"
        X_client, y_client = load_npz_arrays(
            client_file, f"Client {client_id} dataset"
        )

        validate_arrays(
            X_client,
            y_client,
            f"Client {client_id} dataset",
            input_features,
        )

        X_client_tensor = torch.tensor(X_client, dtype=torch.float32)
        y_client_tensor = torch.tensor(y_client, dtype=torch.long)

        dataset = TensorDataset(X_client_tensor, y_client_tensor)

        client_datasets.append(dataset)
        client_sizes.append(len(dataset))
        client_files.append(client_file)

        print(f"Client {client_id}: {len(dataset)} records")

    total_client_records = sum(client_sizes)

    if total_client_records != EXPECTED_TRAINING_RECORDS:
        raise ValueError(
            "Client record count does not match the expected training dataset "
            f"({total_client_records} versus {EXPECTED_TRAINING_RECORDS})."
        )

    TRAINING_FILE = DATA_DIR / "train.npz"
    X_train, y_train = load_npz_arrays(TRAINING_FILE, "Training dataset")
    validate_arrays(
        X_train, y_train, "Training dataset", input_features
    )

    if len(y_train) != total_client_records:
        raise ValueError(
            "The combined client record count does not match train.npz."
        )

    if not np.array_equal(
        np.bincount(y_train, minlength=2),
        np.bincount(
            np.concatenate(
                [dataset.tensors[1].cpu().numpy() for dataset in client_datasets]
            ),
            minlength=2,
        ),
    ):
        raise ValueError(
            "The combined client label distribution does not match train.npz."
        )


    # --------------------------------------------------
    # 5. Global class weights
    # --------------------------------------------------

    class_counts = np.bincount(y_train, minlength=2)

    if np.any(class_counts == 0):
        raise ValueError(
            "Both classes must be present in the training dataset to calculate "
            "class weights."
        )

    class_weights = len(y_train) / (len(class_counts) * class_counts)

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    print(f"\nGlobal class weights: {class_weights}")


    # --------------------------------------------------
    # 6. Define IDS neural network
    # --------------------------------------------------

    class IntrusionDetectionModel(nn.Module):
        def __init__(self, input_features):
            super().__init__()

            self.network = nn.Sequential(
                nn.Linear(input_features, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            return self.network(x)


    # --------------------------------------------------
    # 7. Local client training
    # --------------------------------------------------

    def train_client(global_state, client_dataset, client_id):
        local_model = IntrusionDetectionModel(
            input_features=input_features
        ).to(DEVICE)

        local_model.load_state_dict(global_state)

        local_loader = DataLoader(
            client_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        optimizer = torch.optim.Adam(
            local_model.parameters(),
            lr=LEARNING_RATE,
        )

        local_model.train()
        total_loss = 0.0

        for epoch in range(LOCAL_EPOCHS):
            epoch_loss = 0.0

            for features, labels in local_loader:
                features = features.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()
                outputs = local_model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(labels)

            total_loss += epoch_loss / len(client_dataset)

        average_loss = total_loss / LOCAL_EPOCHS

        return local_model.state_dict(), average_loss


    # --------------------------------------------------
    # 8. FedAvg aggregation
    # --------------------------------------------------

    def aggregate_models(client_states, client_sizes):
        if not client_states:
            raise ValueError("No client model states were supplied.")

        if len(client_states) != len(client_sizes):
            raise ValueError(
                "The number of client states and client sizes must match."
            )

        if any(size <= 0 for size in client_sizes):
            raise ValueError("Every client must have a positive record count.")

        reference_keys = set(client_states[0].keys())

        for client_index, state in enumerate(client_states[1:], start=2):
            if set(state.keys()) != reference_keys:
                raise ValueError(
                    f"Client {client_index} model state has different parameter keys."
                )

        for key in reference_keys:
            reference_tensor = client_states[0][key]

            for client_index, state in enumerate(client_states[1:], start=2):
                tensor = state[key]

                if tensor.shape != reference_tensor.shape:
                    raise ValueError(
                        f"Client {client_index} parameter '{key}' has an "
                        "incompatible shape."
                    )

                if tensor.dtype != reference_tensor.dtype:
                    raise ValueError(
                        f"Client {client_index} parameter '{key}' has an "
                        "incompatible dtype."
                    )

        total_records = sum(client_sizes)
        global_state = {}

        # Preserve the original sample-count weighted FedAvg calculation.
        for key in client_states[0].keys():
            weighted_parameters = []

            for state, size in zip(client_states, client_sizes):
                weight = size / total_records
                weighted_parameters.append(state[key] * weight)

            global_state[key] = torch.stack(
                weighted_parameters,
                dim=0,
            ).sum(dim=0)

        return global_state


    # --------------------------------------------------
    # 9. Global model evaluation
    # --------------------------------------------------

    def evaluate_global_model(model):
        model.eval()

        all_labels = []
        all_predictions = []
        all_probabilities = []

        total_loss = 0.0

        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(features)
                loss = criterion(outputs, labels)

                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)

                total_loss += loss.item() * len(labels)

                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities[:, 1].cpu().numpy())

        metrics = {
            "validation_loss": total_loss / len(val_dataset),
            "accuracy": accuracy_score(all_labels, all_predictions),
            "precision": precision_score(
                all_labels, all_predictions, zero_division=0
            ),
            "recall": recall_score(
                all_labels, all_predictions, zero_division=0
            ),
            "f1": f1_score(all_labels, all_predictions, zero_division=0),
            "roc_auc": roc_auc_score(all_labels, all_probabilities),
        }

        return metrics


    # --------------------------------------------------
    # 10. Initialise global model
    # --------------------------------------------------

    global_model = IntrusionDetectionModel(
        input_features=input_features
    ).to(DEVICE)

    global_state = {
        key: value.detach().clone()
        for key, value in global_model.state_dict().items()
    }


    # --------------------------------------------------
    # 11. Federated training
    # --------------------------------------------------

    print("\nStarting FedAvg training...")

    history = []
    best_val_loss = float("inf")
    best_round = 0

    training_start = time.perf_counter()

    for round_number in range(1, COMMUNICATION_ROUNDS + 1):
        print(
            f"\nCommunication Round "
            f"[{round_number}/{COMMUNICATION_ROUNDS}]"
        )

        client_states = []
        client_losses = []

        # Each client trains locally.
        for client_id in range(NUM_CLIENTS):
            local_state, local_loss = train_client(
                global_state,
                client_datasets[client_id],
                client_id + 1,
            )

            client_states.append(local_state)
            client_losses.append(local_loss)

            print(
                f"Client {client_id + 1} "
                f"local loss: {local_loss:.4f}"
            )

        # Aggregate client models.
        global_state = aggregate_models(client_states, client_sizes)
        global_model.load_state_dict(global_state)

        # Evaluate the global model on the validation set.
        metrics = evaluate_global_model(global_model)

        round_result = {
            "round": round_number,
            "average_local_loss": float(
                np.average(client_losses, weights=client_sizes)
            ),
            **metrics,
        }

        history.append(round_result)

        print(
            f"Validation Loss: {metrics['validation_loss']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )

        # Save the best global model using the original state_dict format.
        if metrics["validation_loss"] < best_val_loss:
            best_val_loss = metrics["validation_loss"]
            best_round = round_number

            torch.save(
                global_model.state_dict(),
                MODEL_DIR / "fedavg_ids_model.pth",
            )


    training_time = time.perf_counter() - training_start


    # --------------------------------------------------
    # 12. Save training history
    # --------------------------------------------------

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULT_DIR / "fedavg_training_history.csv",
        index=False,
    )


    # --------------------------------------------------
    # 13. Save experiment configuration and provenance
    # --------------------------------------------------

    input_file_hashes = {
        "training_dataset": sha256_file(TRAINING_FILE),
        "validation_dataset": sha256_file(VALIDATION_FILE),
        "client_partitions": {
            f"client_{index + 1}": sha256_file(path)
            for index, path in enumerate(client_files)
        },
    }

    config = {
        "dataset": "UNSW-NB15",
        "algorithm": "FedAvg",
        "seed": SEED,
        "number_of_clients": NUM_CLIENTS,
        "communication_rounds": COMMUNICATION_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "Weighted Cross Entropy",
        "dirichlet_alpha": 0.5,
        "aggregation": "Sample-count weighted averaging",
        "device": str(DEVICE),
        "best_round": best_round,
        "best_validation_loss": best_val_loss,
        "training_time_seconds": training_time,
        "client_sizes": client_sizes,
        "class_weights": class_weights.tolist(),
        "input_features": input_features,
        "expected_training_records": EXPECTED_TRAINING_RECORDS,
        "deterministic_algorithms": True,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "pytorch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
        },
        "input_file_sha256": input_file_hashes,
    }

    with open(
        RESULT_DIR / "fedavg_experiment_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, indent=4)


    # --------------------------------------------------
    # 14. Final summary
    # --------------------------------------------------

    best_result = history[best_round - 1]

    print("\n===================================")
    print("FedAvg training completed")
    print("===================================")

    print(f"Best communication round: {best_round}")
    print(f"Best validation loss: {best_val_loss:.4f}")

    print("\nBest validation metrics:")

    for key, value in best_result.items():
        print(f"{key}: {value}")

    print(f"\nTotal training time: {training_time:.2f} seconds")
    print(f"\nModel saved to: {MODEL_DIR}")
    print(f"Results saved to: {RESULT_DIR}")


if __name__ == "__main__":
    main()
