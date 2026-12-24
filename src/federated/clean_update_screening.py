import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
CLIENT_DATA_DIR = DATA_DIR / "federated_clients"

MODEL_DIR = PROJECT_ROOT / "models" / "clean_screening"
RESULT_DIR = PROJECT_ROOT / "results" / "clean_screening"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

SEED = 42

NUM_CLIENTS = 4
NUM_ROUNDS = 20
LOCAL_EPOCHS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001

VALIDATION_LOSS_THRESHOLD = 0.05

DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------------------------------------------------
# Model definition
# ---------------------------------------------------------

class IDSModel(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.network(x)


# ---------------------------------------------------------
# Load validation data
# ---------------------------------------------------------

validation_data = np.load(DATA_DIR / "validation.npz")

X_val = torch.tensor(
    validation_data["X"],
    dtype=torch.float32
)

y_val = torch.tensor(
    validation_data["y"],
    dtype=torch.long
)

validation_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ---------------------------------------------------------
# Load client data
# ---------------------------------------------------------

clients = {}

for client_id in range(1, NUM_CLIENTS + 1):

    client_data = np.load(
        CLIENT_DATA_DIR / f"client_{client_id}.npz"
    )

    X_client = torch.tensor(
        client_data["X"],
        dtype=torch.float32
    )

    y_client = torch.tensor(
        client_data["y"],
        dtype=torch.long
    )

    # No label manipulation: all clients are honest.
    clients[client_id] = {
        "X": X_client,
        "y": y_client,
        "size": len(y_client)
    }


# ---------------------------------------------------------
# Class weights
# ---------------------------------------------------------

train_data = np.load(DATA_DIR / "train.npz")
y_train = train_data["y"]

class_counts = np.bincount(y_train)

class_weights = len(y_train) / (
    2.0 * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)


# ---------------------------------------------------------
# Validation function
# ---------------------------------------------------------

criterion = nn.CrossEntropyLoss()

def evaluate_model(model):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for X_batch, y_batch in validation_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            total_loss += loss.item() * len(y_batch)

            probabilities = torch.softmax(outputs, dim=1)

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(y_batch.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    average_loss = total_loss / len(y_val)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        all_labels,
        all_probabilities
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc
    }


# ---------------------------------------------------------
# Local client training
# ---------------------------------------------------------

def train_client(global_model, client_data):

    local_model = copy.deepcopy(global_model)

    local_model.train()

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=LEARNING_RATE
    )

    local_criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    loader = DataLoader(
        TensorDataset(
            client_data["X"],
            client_data["y"]
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    for epoch in range(LOCAL_EPOCHS):

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            outputs = local_model(X_batch)

            loss = local_criterion(
                outputs,
                y_batch
            )

            loss.backward()

            optimizer.step()

    return copy.deepcopy(local_model.state_dict())


# ---------------------------------------------------------
# FedAvg aggregation
# ---------------------------------------------------------

def aggregate_models(client_updates):

    total_samples = sum(
        clients[client_id]["size"]
        for client_id, _ in client_updates
    )

    aggregated_state = {}

    for key in client_updates[0][1]:

        aggregated_state[key] = torch.zeros_like(
            client_updates[0][1][key]
        )

        for client_id, state in client_updates:

            weight = (
                clients[client_id]["size"] /
                total_samples
            )

            aggregated_state[key] += (
                state[key] * weight
            )

    return aggregated_state


# ---------------------------------------------------------
# Federated training with update screening
# ---------------------------------------------------------

input_size = X_val.shape[1]

global_model = IDSModel(input_size).to(DEVICE)

training_history = []
diagnostic_records = []

total_rejected = 0
total_accepted = 0

start_time = time.time()

print("\nStarting clean update-screening experiment")
print("All four clients use their original labels.")
print(f"Screening threshold: {VALIDATION_LOSS_THRESHOLD}\n")


for round_number in range(1, NUM_ROUNDS + 1):

    print(f"\nCommunication round {round_number}")

    baseline_metrics = evaluate_model(global_model)

    baseline_loss = baseline_metrics["loss"]

    accepted_updates = []
    rejected_clients = []

    for client_id in range(1, NUM_CLIENTS + 1):

        client_data = clients[client_id]

        candidate_state = train_client(
            global_model,
            client_data
        )

        candidate_model = copy.deepcopy(global_model)

        candidate_model.load_state_dict(
            candidate_state
        )

        candidate_metrics = evaluate_model(
            candidate_model
        )

        loss_difference = (
            candidate_metrics["loss"] - baseline_loss
        )

        rejected = (
            loss_difference > VALIDATION_LOSS_THRESHOLD
        )

        if rejected:

            rejected_clients.append(client_id)
            total_rejected += 1

            decision = "REJECTED"

        else:

            accepted_updates.append(
                (client_id, candidate_state)
            )

            total_accepted += 1

            decision = "ACCEPTED"

        diagnostic_records.append({

            "round": round_number,
            "client_id": client_id,
            "baseline_loss": baseline_loss,
            "candidate_loss": candidate_metrics["loss"],
            "loss_difference": loss_difference,
            "decision": decision,
            "is_malicious": False

        })

        print(
            f"Client {client_id}: "
            f"loss difference={loss_difference:.4f}, "
            f"{decision}"
        )

    if accepted_updates:

        aggregated_state = aggregate_models(
            accepted_updates
        )

        global_model.load_state_dict(
            aggregated_state
        )

    else:

        print("No updates accepted. Global model unchanged.")

    round_metrics = evaluate_model(global_model)

    training_history.append({

        "round": round_number,
        "validation_loss": round_metrics["loss"],
        "accuracy": round_metrics["accuracy"],
        "precision": round_metrics["precision"],
        "recall": round_metrics["recall"],
        "f1": round_metrics["f1"],
        "roc_auc": round_metrics["roc_auc"],
        "accepted_clients": len(accepted_updates),
        "rejected_clients": len(rejected_clients)

    })

    print(
        f"Global validation loss: {round_metrics['loss']:.4f}, "
        f"Accuracy: {round_metrics['accuracy']:.4f}, "
        f"F1: {round_metrics['f1']:.4f}"
    )


# ---------------------------------------------------------
# Save experiment results
# ---------------------------------------------------------

training_time = time.time() - start_time

history_df = pd.DataFrame(training_history)

diagnostics_df = pd.DataFrame(diagnostic_records)

history_df.to_csv(
    RESULT_DIR / "clean_screening_training_history.csv",
    index=False
)

diagnostics_df.to_csv(
    RESULT_DIR / "clean_screening_update_diagnostics.csv",
    index=False
)

torch.save(
    global_model.state_dict(),
    MODEL_DIR / "clean_screening_ids_model.pth"
)


# ---------------------------------------------------------
# Screening summary
# ---------------------------------------------------------

total_updates = NUM_CLIENTS * NUM_ROUNDS

false_rejection_rate = (
    total_rejected / total_updates
)

best_index = history_df["validation_loss"].idxmin()

best_metrics = history_df.loc[best_index].to_dict()

experiment_config = {

    "experiment": "Clean Zero-Trust FedAvg with Update Screening",
    "attack": "None",
    "dataset": "UNSW-NB15",
    "clients": NUM_CLIENTS,
    "communication_rounds": NUM_ROUNDS,
    "local_epochs": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "screening_threshold": VALIDATION_LOSS_THRESHOLD,
    "seed": SEED,
    "device": str(DEVICE),
    "total_updates": total_updates,
    "accepted_updates": total_accepted,
    "rejected_updates": total_rejected,
    "false_rejection_rate": false_rejection_rate,
    "malicious_detection_rate": None,
    "best_round": int(best_metrics["round"]),
    "best_validation_loss": float(best_metrics["validation_loss"]),
    "best_accuracy": float(best_metrics["accuracy"]),
    "best_precision": float(best_metrics["precision"]),
    "best_recall": float(best_metrics["recall"]),
    "best_f1": float(best_metrics["f1"]),
    "best_roc_auc": float(best_metrics["roc_auc"]),
    "training_time_seconds": training_time

}

with open(
    RESULT_DIR / "clean_screening_experiment_config.json",
    "w"
) as file:

    json.dump(
        experiment_config,
        file,
        indent=4
    )


# ---------------------------------------------------------
# Final summary
# ---------------------------------------------------------

print("\n======================================")
print("CLEAN SCREENING EXPERIMENT COMPLETED")
print("======================================")

print(f"Total updates: {total_updates}")
print(f"Accepted updates: {total_accepted}")
print(f"Rejected updates: {total_rejected}")

print(
    f"False rejection rate: "
    f"{false_rejection_rate:.4f}"
)

print("Malicious detection rate: N/A (no attack present)")

print(f"Best round: {int(best_metrics['round'])}")
print(f"Best validation loss: {best_metrics['validation_loss']:.4f}")
print(f"Accuracy: {best_metrics['accuracy']:.4f}")
print(f"F1-score: {best_metrics['f1']:.4f}")

print(f"Training time: {training_time:.2f} seconds")

print("\nResults saved in:")
print(RESULT_DIR)