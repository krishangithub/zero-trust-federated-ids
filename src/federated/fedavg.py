import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. Reproducibility
# --------------------------------------------------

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
# 3. Load validation dataset
# --------------------------------------------------

print("\nLoading validation dataset...")

validation_data = np.load(
    DATA_DIR / "validation.npz"
)

X_val = validation_data["X"]
y_val = validation_data["y"]

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.long
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print(f"Validation records: {len(X_val)}")


# --------------------------------------------------
# 4. Load client datasets
# --------------------------------------------------

print("\nLoading client datasets...")

client_datasets = []
client_sizes = []

for client_id in range(1, NUM_CLIENTS + 1):

    client_file = CLIENT_DIR / f"client_{client_id}.npz"

    data = np.load(client_file)

    X_client = torch.tensor(
        data["X"],
        dtype=torch.float32
    )

    y_client = torch.tensor(
        data["y"],
        dtype=torch.long
    )

    dataset = TensorDataset(
        X_client,
        y_client
    )

    client_datasets.append(dataset)

    client_sizes.append(len(dataset))

    print(
        f"Client {client_id}: "
        f"{len(dataset)} records"
    )

total_client_records = sum(client_sizes)

assert total_client_records == 140272, (
    "Client record count does not match training dataset."
)


# --------------------------------------------------
# 5. Global class weights
# --------------------------------------------------

training_data = np.load(
    DATA_DIR / "train.npz"
)

y_train = training_data["y"]

class_counts = np.bincount(y_train)

class_weights = len(y_train) / (
    len(class_counts) * class_counts
)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor
)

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

            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.network(x)


# --------------------------------------------------
# 7. Local client training
# --------------------------------------------------

def train_client(global_state, client_dataset, client_id):

    local_model = IntrusionDetectionModel(
        input_features=X_val.shape[1]
    ).to(DEVICE)

    local_model.load_state_dict(global_state)

    local_loader = DataLoader(
        client_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=LEARNING_RATE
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

    return (
        local_model.state_dict(),
        average_loss
    )


# --------------------------------------------------
# 8. FedAvg aggregation
# --------------------------------------------------

def aggregate_models(client_states, client_sizes):

    total_records = sum(client_sizes)

    global_state = {}

    for key in client_states[0].keys():

        weighted_parameters = []

        for state, size in zip(
            client_states,
            client_sizes
        ):

            weight = size / total_records

            weighted_parameters.append(
                state[key] * weight
            )

        global_state[key] = torch.stack(
            weighted_parameters,
            dim=0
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

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total_loss += loss.item() * len(labels)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    metrics = {
        "validation_loss": total_loss / len(val_dataset),
        "accuracy": accuracy_score(
            all_labels,
            all_predictions
        ),
        "precision": precision_score(
            all_labels,
            all_predictions,
            zero_division=0
        ),
        "recall": recall_score(
            all_labels,
            all_predictions,
            zero_division=0
        ),
        "f1": f1_score(
            all_labels,
            all_predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            all_labels,
            all_probabilities
        )
    }

    return metrics


# --------------------------------------------------
# 10. Initialise global model
# --------------------------------------------------

global_model = IntrusionDetectionModel(
    input_features=X_val.shape[1]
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

    # Each client trains locally
    for client_id in range(NUM_CLIENTS):

        local_state, local_loss = train_client(
            global_state,
            client_datasets[client_id],
            client_id + 1
        )

        client_states.append(local_state)

        client_losses.append(local_loss)

        print(
            f"Client {client_id + 1} "
            f"local loss: {local_loss:.4f}"
        )

    # Aggregate client models
    global_state = aggregate_models(
        client_states,
        client_sizes
    )

    global_model.load_state_dict(global_state)

    # Evaluate global model
    metrics = evaluate_global_model(global_model)

    round_result = {
        "round": round_number,
        "average_local_loss": float(
            np.average(
                client_losses,
                weights=client_sizes
            )
        ),
        **metrics
    }

    history.append(round_result)

    print(
        f"Validation Loss: {metrics['validation_loss']:.4f} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"F1: {metrics['f1']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f}"
    )

    # Save best global model
    if metrics["validation_loss"] < best_val_loss:

        best_val_loss = metrics["validation_loss"]

        best_round = round_number

        torch.save(
            global_model.state_dict(),
            MODEL_DIR / "fedavg_ids_model.pth"
        )


training_time = (
    time.perf_counter() - training_start
)


# --------------------------------------------------
# 12. Save training history
# --------------------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULT_DIR / "fedavg_training_history.csv",
    index=False
)


# --------------------------------------------------
# 13. Save experiment configuration
# --------------------------------------------------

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
    "class_weights": class_weights.tolist()
}

with open(
    RESULT_DIR / "fedavg_experiment_config.json",
    "w"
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