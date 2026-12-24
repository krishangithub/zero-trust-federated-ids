import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"

CLIENT_DATA_DIR = DATA_DIR / "federated_clients"

MODEL_DIR = PROJECT_ROOT / "models" / "poisoning_diagnostics_v2"
RESULT_DIR = PROJECT_ROOT / "results" / "poisoning_diagnostics_v2"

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

MALICIOUS_CLIENT_ID = 2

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
# Load client datasets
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

    is_malicious = (
        client_id == MALICIOUS_CLIENT_ID
    )

    # -----------------------------------------------------
    # Label-flipping attack
    # -----------------------------------------------------

    if is_malicious:

        print(
            f"Applying label flipping to Client {client_id}"
        )

        y_client = 1 - y_client

    clients[client_id] = {

        "X": X_client,
        "y": y_client,
        "size": len(y_client),
        "is_malicious": is_malicious

    }


# ---------------------------------------------------------
# Load training data for class weights
# ---------------------------------------------------------

train_data = np.load(DATA_DIR / "train.npz")

y_train = train_data["y"]

class_counts = np.bincount(y_train)

class_weights = torch.tensor(
    len(y_train) / (2.0 * class_counts),
    dtype=torch.float32
)


# ---------------------------------------------------------
# Model update utilities
# ---------------------------------------------------------

def flatten_state_difference(new_state, old_state):

    differences = []

    for key in old_state:

        difference = (
            new_state[key].detach().cpu()
            - old_state[key].detach().cpu()
        )

        differences.append(
            difference.reshape(-1).float()
        )

    return torch.cat(differences)


def cosine_similarity(vector_a, vector_b):

    norm_a = torch.linalg.vector_norm(vector_a)
    norm_b = torch.linalg.vector_norm(vector_b)

    if norm_a.item() == 0 or norm_b.item() == 0:
        return 0.0

    return F.cosine_similarity(
        vector_a.unsqueeze(0),
        vector_b.unsqueeze(0)
    ).item()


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

    criterion = nn.CrossEntropyLoss(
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

            loss = criterion(outputs, y_batch)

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
# Federated training and update diagnostics
# ---------------------------------------------------------

input_size = clients[1]["X"].shape[1]

global_model = IDSModel(input_size).to(DEVICE)

diagnostic_records = []
training_history = []

start_time = time.time()

print("\nStarting poisoned client update diagnostics")
print(
    f"Client {MALICIOUS_CLIENT_ID} performs "
    "a full binary label-flipping attack."
)
print("No client updates will be rejected.\n")


for round_number in range(1, NUM_ROUNDS + 1):

    print(f"\nCommunication round {round_number}")

    global_state = copy.deepcopy(
        global_model.state_dict()
    )

    client_updates = []
    client_deltas = {}

    # -----------------------------------------------------
    # Train all clients from the same global model
    # -----------------------------------------------------

    for client_id in range(1, NUM_CLIENTS + 1):

        candidate_state = train_client(
            global_model,
            clients[client_id]
        )

        delta = flatten_state_difference(
            candidate_state,
            global_state
        )

        client_deltas[client_id] = delta

        client_updates.append(
            (client_id, candidate_state)
        )

    # -----------------------------------------------------
    # Calculate update norms
    # -----------------------------------------------------

    update_norms = {

        client_id: torch.linalg.vector_norm(
            delta
        ).item()

        for client_id, delta in client_deltas.items()

    }

    median_norm = float(
        np.median(list(update_norms.values()))
    )

    # -----------------------------------------------------
    # Calculate weighted aggregate update direction
    # -----------------------------------------------------

    total_samples = sum(
        clients[client_id]["size"]
        for client_id in clients
    )

    weighted_mean_delta = torch.zeros_like(
        next(iter(client_deltas.values()))
    )

    for client_id, delta in client_deltas.items():

        weight = (
            clients[client_id]["size"] /
            total_samples
        )

        weighted_mean_delta += delta * weight

    # -----------------------------------------------------
    # Calculate pairwise and leave-one-out similarities
    # -----------------------------------------------------

    for client_id, delta in client_deltas.items():

        other_clients = [

            other_id
            for other_id in client_deltas
            if other_id != client_id

        ]

        pairwise_similarities = []

        for other_id in other_clients:

            similarity = cosine_similarity(
                delta,
                client_deltas[other_id]
            )

            pairwise_similarities.append(similarity)

        # Weighted aggregate direction of other clients.

        other_total_samples = sum(
            clients[other_id]["size"]
            for other_id in other_clients
        )

        other_mean_delta = torch.zeros_like(delta)

        for other_id in other_clients:

            weight = (
                clients[other_id]["size"] /
                other_total_samples
            )

            other_mean_delta += (
                client_deltas[other_id] * weight
            )

        leave_one_out_similarity = cosine_similarity(
            delta,
            other_mean_delta
        )

        aggregate_similarity = cosine_similarity(
            delta,
            weighted_mean_delta
        )

        mean_pairwise_similarity = float(
            np.mean(pairwise_similarities)
        )

        relative_norm = (

            update_norms[client_id] / median_norm

            if median_norm > 0 else 0.0

        )

        diagnostic_records.append({

            "round": round_number,
            "client_id": client_id,
            "sample_count": clients[client_id]["size"],
            "update_l2_norm": update_norms[client_id],
            "relative_update_norm": relative_norm,
            "mean_pairwise_cosine": mean_pairwise_similarity,
            "leave_one_out_cosine": leave_one_out_similarity,
            "aggregate_cosine": aggregate_similarity,
            "is_malicious": clients[client_id]["is_malicious"]

        })

        status = (
            "MALICIOUS"
            if clients[client_id]["is_malicious"]
            else "HONEST"
        )

        print(
            f"Client {client_id} ({status}): "
            f"norm={update_norms[client_id]:.4f}, "
            f"relative_norm={relative_norm:.4f}, "
            f"pairwise_cosine={mean_pairwise_similarity:.4f}, "
            f"leave_one_out_cosine={leave_one_out_similarity:.4f}"
        )

    # -----------------------------------------------------
    # Aggregate all updates without rejection
    # -----------------------------------------------------

    aggregated_state = aggregate_models(
        client_updates
    )

    global_model.load_state_dict(
        aggregated_state
    )

    # -----------------------------------------------------
    # Record global update magnitude
    # -----------------------------------------------------

    global_update_norm = torch.linalg.vector_norm(
        flatten_state_difference(
            aggregated_state,
            global_state
        )
    ).item()

    training_history.append({

        "round": round_number,
        "global_update_norm": global_update_norm,
        "clients_participated": NUM_CLIENTS

    })


# ---------------------------------------------------------
# Save results
# ---------------------------------------------------------

training_time = time.time() - start_time

diagnostics_df = pd.DataFrame(
    diagnostic_records
)

history_df = pd.DataFrame(
    training_history
)

diagnostics_df.to_csv(
    RESULT_DIR / "poisoning_update_diagnostics_v2.csv",
    index=False
)

history_df.to_csv(
    RESULT_DIR / "poisoning_update_training_history_v2.csv",
    index=False
)

torch.save(
    global_model.state_dict(),
    MODEL_DIR / "poisoning_diagnostics_v2_ids_model.pth"
)


# ---------------------------------------------------------
# Client-wise summary
# ---------------------------------------------------------

summary = diagnostics_df.groupby(
    ["client_id", "is_malicious"]
).agg({

    "update_l2_norm": ["mean", "min", "max"],
    "relative_update_norm": ["mean", "min", "max"],
    "mean_pairwise_cosine": ["mean", "min", "max"],
    "leave_one_out_cosine": ["mean", "min", "max"],
    "aggregate_cosine": ["mean", "min", "max"]

})

summary.to_csv(
    RESULT_DIR / "poisoning_update_diagnostics_summary_v2.csv"
)


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

experiment_config = {

    "experiment": "Label-Flipping Attack Update Diagnostics",
    "dataset": "UNSW-NB15",
    "attack": "Full binary label flipping",
    "malicious_client_id": MALICIOUS_CLIENT_ID,
    "malicious_clients": 1,
    "clients": NUM_CLIENTS,
    "communication_rounds": NUM_ROUNDS,
    "local_epochs": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "seed": SEED,
    "device": str(DEVICE),
    "updates_rejected": 0,
    "training_time_seconds": training_time

}

with open(
    RESULT_DIR / "poisoning_update_diagnostics_config_v2.json",
    "w"
) as file:

    json.dump(
        experiment_config,
        file,
        indent=4
    )


# ---------------------------------------------------------
# Final output
# ---------------------------------------------------------

print("\n======================================")
print("POISONING UPDATE DIAGNOSTICS COMPLETED")
print("======================================")

print(
    f"Malicious client: Client {MALICIOUS_CLIENT_ID}"
)

print(
    f"Total updates analysed: {len(diagnostics_df)}"
)

print("Updates rejected: 0")

print(
    f"Training time: {training_time:.2f} seconds"
)

print("\nClient-wise diagnostic summary:")
print(summary.round(4))

print("\nResults saved in:")
print(RESULT_DIR)