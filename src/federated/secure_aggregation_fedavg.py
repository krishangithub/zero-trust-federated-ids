"""
Pairwise-mask secure aggregation simulation for UNSW-NB15.

Run from the repository root:
    python src/federated/secure_aggregation_fedavg.py

This is a protocol-mechanics simulation, not production cryptography.
All clients and the coordinator run in one process. Pairwise secrets are
simulated locally, so this does NOT protect against a malicious coordinator.
All four clients are assumed to participate in every round; dropout recovery
is not implemented.

The coordinator receives only masked, sample-weighted model deltas and sums
them. Pairwise masks cancel in the aggregate.
"""

import copy
import hashlib
import json
import random
import secrets
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
CLIENT_DIR = DATA_DIR / "federated_clients"
MODEL_DIR = PROJECT_ROOT / "models" / "secure_aggregation"
RESULT_DIR = PROJECT_ROOT / "results" / "secure_aggregation"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_CLIENTS = 4
COMMUNICATION_ROUNDS = 20
LOCAL_EPOCHS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001
MASK_SCALE = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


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


# Load validation data and the four existing federated client partitions.
val_data = np.load(DATA_DIR / "validation.npz")
X_val, y_val = val_data["X"], val_data["y"]
val_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    ),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

client_datasets = []
client_sizes = []
all_train_labels = []

for client_number in range(1, NUM_CLIENTS + 1):
    data = np.load(CLIENT_DIR / f"client_{client_number}.npz")
    dataset = TensorDataset(
        torch.tensor(data["X"], dtype=torch.float32),
        torch.tensor(data["y"], dtype=torch.long),
    )
    client_datasets.append(dataset)
    client_sizes.append(len(dataset))
    all_train_labels.append(data["y"])
    print(f"Client {client_number}: {len(dataset):,} records")

if sum(client_sizes) != 140272:
    raise ValueError(f"Unexpected total client records: {sum(client_sizes)}")

# Use class weights derived only from the training partitions.
train_labels = np.concatenate(all_train_labels)
class_counts = np.bincount(train_labels, minlength=2)
class_weights = len(train_labels) / (2.0 * class_counts)
class_weights = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)


def train_client(global_state, dataset):
    model = IntrusionDetectionModel(X_val.shape[1]).to(DEVICE)
    model.load_state_dict(global_state)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model.train()
    total_loss = 0.0
    steps = 0

    for _ in range(LOCAL_EPOCHS):
        for features, labels in loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().item())
            steps += 1

    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    return state, total_loss / max(steps, 1)


def evaluate(model):
    model.eval()
    labels, predictions, probabilities = [], [], []

    with torch.inference_mode():
        for features, target in val_loader:
            logits = model(features.to(DEVICE))
            probs = torch.softmax(logits, dim=1)
            labels.extend(target.numpy())
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy())
            probabilities.extend(probs[:, 1].cpu().numpy())

    return {
        "validation_accuracy": float(accuracy_score(labels, predictions)),
        "validation_precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "validation_recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "validation_f1": float(f1_score(labels, predictions, zero_division=0)),
        "validation_roc_auc": float(roc_auc_score(labels, probabilities)),
    }


# One simulated pairwise secret per unordered pair of clients.
# In a real protocol, these secrets require authenticated key establishment.
pairwise_secrets = {
    (i, j): secrets.token_bytes(32)
    for i in range(NUM_CLIENTS)
    for j in range(i + 1, NUM_CLIENTS)
}


def pairwise_mask(secret, round_number, parameter_name, shape):
    """Create the same deterministic mask for both members of a client pair."""
    material = (
        secret
        + f"|round={round_number}|parameter={parameter_name}".encode("utf-8")
    )
    digest = hashlib.sha256(material).digest()
    seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
    rng = np.random.default_rng(seed)
    return torch.from_numpy(
        rng.normal(0.0, MASK_SCALE, size=shape).astype(np.float64)
    )


def mask_client_weighted_delta(client_index, weighted_delta, round_number):
    """
    Client-side masking:
      lower-index client adds a pairwise mask;
      higher-index client subtracts the same mask.
    """
    masked = {}
    for name, tensor in weighted_delta.items():
        value = tensor.detach().cpu().to(torch.float64).clone()

        for other in range(NUM_CLIENTS):
            if other == client_index:
                continue
            pair = tuple(sorted((client_index, other)))
            secret = pairwise_secrets[pair]
            mask = pairwise_mask(secret, round_number, name, tuple(value.shape))

            if client_index < other:
                value += mask
            else:
                value -= mask

        masked[name] = value
    return masked


def secure_aggregate(masked_client_updates):
    """
    Coordinator-side operation: sum masked updates.
    It does not receive or reconstruct individual unmasked updates.
    """
    if len(masked_client_updates) != NUM_CLIENTS:
        raise ValueError("This prototype requires all four clients each round.")

    aggregate = {}
    for name in masked_client_updates[0]:
        aggregate[name] = torch.stack(
            [update[name] for update in masked_client_updates], dim=0
        ).sum(dim=0)
    return aggregate


def verify_mask_cancellation():
    """Small deterministic check that pairwise masks cancel in the sum."""
    sample = {
        f"client_{i}": {
            "weight": torch.full((3, 2), float(i + 1), dtype=torch.float64)
        }
        for i in range(NUM_CLIENTS)
    }
    masked = []
    for i in range(NUM_CLIENTS):
        masked.append(
            mask_client_weighted_delta(i, sample[f"client_{i}"], 0)
        )
    recovered = secure_aggregate(masked)["weight"]
    expected = sum(
        sample[f"client_{i}"]["weight"] for i in range(NUM_CLIENTS)
    )
    max_error = float(torch.max(torch.abs(recovered - expected)).item())
    if max_error > 1e-9:
        raise RuntimeError(
            f"Pairwise mask cancellation failed; max error={max_error}"
        )
    return max_error


# Initialise global model.
global_model = IntrusionDetectionModel(X_val.shape[1]).to(DEVICE)
global_state = {
    key: value.detach().cpu().clone()
    for key, value in global_model.state_dict().items()
}

history = []
best_validation_f1 = -1.0
best_round = 0
audit_rows = []
mask_test_error = verify_mask_cancellation()
print(f"Pairwise-mask cancellation self-test passed; max error={mask_test_error:.2e}")

start_time = time.perf_counter()

for round_number in range(1, COMMUNICATION_ROUNDS + 1):
    print(f"\nCommunication round {round_number}/{COMMUNICATION_ROUNDS}")
    masked_updates = []
    local_losses = []

    total_records = sum(client_sizes)

    for client_index, dataset in enumerate(client_datasets):
        client_id = f"client_{client_index + 1}"

        # Simulated zero-trust gate before training.
        # This example intentionally uses the same simple checks as the
        # existing project; it is not real identity-provider/device attestation.
        # Import lazily to keep this file's data/aggregation logic clear.
        from sys import path as sys_path
        security_dir = str(PROJECT_ROOT / "src" / "security")
        if security_dir not in sys_path:
            sys_path.insert(0, security_dir)
        from zero_trust import (
            ZeroTrustAdmissionController,
            create_simulated_clients,
            get_simulated_credential,
        )

        if round_number == 1 and client_index == 0:
            registered = create_simulated_clients()
            admission_controller = ZeroTrustAdmissionController(registered)

        decision = admission_controller.evaluate(
            client_id=client_id,
            credential=get_simulated_credential(client_id),
            round_number=round_number,
        )
        audit_rows.append({
            "round": round_number,
            "client_id": client_id,
            "stage": "before_training",
            "admitted": bool(decision.admitted),
            "reason": decision.reason,
        })
        if not decision.admitted:
            raise RuntimeError(
                f"{client_id} failed admission; dropout handling is not implemented."
            )

        local_state, local_loss = train_client(global_state, dataset)
        local_losses.append(local_loss)

        # Convert model state to a weighted delta relative to global state.
        weight = client_sizes[client_index] / total_records
        weighted_delta = {
            name: (
                local_state[name].to(torch.float64)
                - global_state[name].to(torch.float64)
            ) * weight
            for name in global_state
        }

        # Re-authorise before the masked update is accepted.
        decision_after = admission_controller.evaluate(
            client_id=client_id,
            credential=get_simulated_credential(client_id),
            round_number=round_number,
        )
        audit_rows.append({
            "round": round_number,
            "client_id": client_id,
            "stage": "before_masked_update_submission",
            "admitted": bool(decision_after.admitted),
            "reason": decision_after.reason,
        })
        if not decision_after.admitted:
            raise RuntimeError(
                f"{client_id} failed re-authorisation; aborting round."
            )

        masked_updates.append(
            mask_client_weighted_delta(
                client_index, weighted_delta, round_number
            )
        )
        print(f"{client_id}: locally trained; masked update submitted")

    # Coordinator sums only masked, weighted deltas.
    aggregated_delta = secure_aggregate(masked_updates)

    # Apply aggregate delta to the global model.
    global_state = {
        name: (
            global_state[name].to(torch.float64) + aggregated_delta[name]
        ).to(torch.float32)
        for name in global_state
    }
    global_model.load_state_dict(global_state)
    metrics = evaluate(global_model)

    row = {
        "round": round_number,
        "participating_clients": len(masked_updates),
        "total_training_records": total_records,
        "weighted_mean_local_loss": float(
            np.average(local_losses, weights=client_sizes)
        ),
        **metrics,
    }
    history.append(row)

    print(
        f"Validation F1={metrics['validation_f1']:.4f} | "
        f"ROC-AUC={metrics['validation_roc_auc']:.4f}"
    )

    if metrics["validation_f1"] > best_validation_f1:
        best_validation_f1 = metrics["validation_f1"]
        best_round = round_number
        torch.save(
            global_model.state_dict(),
            MODEL_DIR / "secure_aggregation_fedavg_ids_model.pth",
        )

training_time = time.perf_counter() - start_time

pd.DataFrame(history).to_csv(
    RESULT_DIR / "secure_aggregation_training_history.csv", index=False
)
pd.DataFrame(audit_rows).to_csv(
    RESULT_DIR / "admission_audit_log.csv", index=False
)

config = {
    "dataset": "UNSW-NB15",
    "algorithm": "Pairwise-mask secure aggregation FedAvg simulation",
    "seed": SEED,
    "number_of_clients": NUM_CLIENTS,
    "client_sizes": client_sizes,
    "communication_rounds": COMMUNICATION_ROUNDS,
    "local_epochs_per_round": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "optimizer": "Adam; recreated for each client in each round",
    "loss": "Weighted CrossEntropyLoss; weights derived from training partitions",
    "aggregation": "Sample-count weighted model-delta aggregation",
    "secure_aggregation": (
        "Pairwise additive masks; opposite signs for each client pair; "
        "coordinator sums masked weighted deltas"
    ),
    "mask_scale": MASK_SCALE,
    "all_clients_required": True,
    "dropout_recovery": False,
    "cryptographic_security": False,
    "security_limitation": (
        "Single-process simulation. Pairwise secrets are held in the same "
        "process and are not protected from the coordinator. No authenticated "
        "key exchange, secret sharing, distributed execution, or dropout recovery."
    ),
    "coordinator_observation": (
        "The aggregation function receives masked weighted deltas only. "
        "The single-process simulation does not establish coordinator privacy."
    ),
    "mask_cancellation_self_test_max_error": mask_test_error,
    "device": str(DEVICE),
    "best_round": best_round,
    "best_validation_f1": best_validation_f1,
    "training_time_seconds": training_time,
    "test_set_used": False,
}

with open(
    RESULT_DIR / "secure_aggregation_experiment_config.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(config, f, indent=2)

print("\nSecure aggregation simulation completed.")
print(f"Best round: {best_round}")
print(f"Best validation F1: {best_validation_f1:.4f}")
print(f"Training time: {training_time:.2f} seconds")
print(f"Saved model: {MODEL_DIR / 'secure_aggregation_fedavg_ids_model.pth'}")
print(f"Saved results: {RESULT_DIR}")
