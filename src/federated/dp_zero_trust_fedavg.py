"""
Differentially private zero-trust FedAvg for UNSW-NB15.

Run from the repository root:
    python src/federated/dp_zero_trust_fedavg.py

This experiment:
- Uses record-level DP-SGD through Opacus.
- Keeps one PrivacyEngine/accountant per client across all communication rounds.
- Uses the same four federated client partitions as the existing FedAvg experiment.
- Retains the existing simulated zero-trust admission checks.
- Uses unweighted CrossEntropyLoss to avoid using globally data-derived class weights.
- Does not load or use the official test set.
"""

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
from opacus import PrivacyEngine
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SECURITY_DIR = PROJECT_ROOT / "src" / "security"
sys.path.insert(0, str(SECURITY_DIR))

from zero_trust import (  # noqa: E402
    ZeroTrustAdmissionController,
    create_simulated_clients,
    get_simulated_credential,
)

# -------------------- Configuration --------------------

SEED = 42
NUM_CLIENTS = 4
COMMUNICATION_ROUNDS = 20
LOCAL_EPOCHS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001

# Initial, explicit DP parameters. Epsilon is measured, not assumed.
NOISE_MULTIPLIER = 1.2
MAX_GRAD_NORM = 1.0
DELTA = 1e-5
ACCOUNTANT = "rdp"

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
CLIENT_DIR = DATA_DIR / "federated_clients"
MODEL_DIR = PROJECT_ROOT / "models" / "dp_zero_trust"
RESULT_DIR = PROJECT_ROOT / "results" / "dp_zero_trust"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"Device: {DEVICE}")
print(f"Opacus version: {__import__('opacus').__version__}")


# -------------------- Model --------------------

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


# -------------------- Data --------------------

validation_data = np.load(DATA_DIR / "validation.npz")
X_val = validation_data["X"]
y_val = validation_data["y"]

val_dataset = TensorDataset(
    torch.tensor(X_val, dtype=torch.float32),
    torch.tensor(y_val, dtype=torch.long),
)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

client_datasets = []
client_sizes = []

for client_id in range(1, NUM_CLIENTS + 1):
    data = np.load(CLIENT_DIR / f"client_{client_id}.npz")
    dataset = TensorDataset(
        torch.tensor(data["X"], dtype=torch.float32),
        torch.tensor(data["y"], dtype=torch.long),
    )
    client_datasets.append(dataset)
    client_sizes.append(len(dataset))
    print(f"Client {client_id}: {len(dataset):,} records")

if sum(client_sizes) != 140272:
    raise ValueError(
        f"Expected 140272 training records across clients; found {sum(client_sizes)}"
    )

# -------------------- Zero-trust admission --------------------

registered_clients = create_simulated_clients()
admission_controller = ZeroTrustAdmissionController(registered_clients)
audit_log = []


def check_admission(client_id, round_number, stage):
    credential = get_simulated_credential(client_id)
    result = admission_controller.evaluate(
        client_id=client_id,
        credential=credential,
        round_number=round_number,
    )
    audit_log.append({
        "round": round_number,
        "client_id": client_id,
        "stage": stage,
        "identity_check": result.identity_check,
        "authentication_check": result.authentication_check,
        "device_check": result.device_check,
        "authorisation_check": result.authorisation_check,
        "admitted": result.admitted,
        "reason": result.reason,
    })
    return result.admitted


# One accountant per client. Each engine is reused for that client's
# participation in every round, so privacy expenditure composes over rounds.
privacy_engines = {
    f"client_{i}": PrivacyEngine(accountant=ACCOUNTANT, secure_mode=False)
    for i in range(1, NUM_CLIENTS + 1)
}


# -------------------- Aggregation and evaluation --------------------

def aggregate_models(client_states, accepted_sizes):
    total_records = sum(accepted_sizes)
    aggregated = {}

    for key in client_states[0]:
        weighted_tensors = []
        for state, size in zip(client_states, accepted_sizes):
            weighted_tensors.append(state[key] * (size / total_records))
        aggregated[key] = torch.stack(weighted_tensors, dim=0).sum(dim=0)

    return aggregated


def evaluate(model):
    model.eval()
    labels = []
    predictions = []
    probabilities = []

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


# -------------------- Local DP training --------------------

def train_private_client(global_state, dataset, client_id):
    local_model = IntrusionDetectionModel(X_val.shape[1]).to(DEVICE)
    local_model.load_state_dict(global_state)

    base_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    base_optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=LEARNING_RATE,
    )

    privacy_engine = privacy_engines[client_id]

    private_model, private_optimizer, private_loader = privacy_engine.make_private(
        module=local_model,
        optimizer=base_optimizer,
        data_loader=base_loader,
        noise_multiplier=NOISE_MULTIPLIER,
        max_grad_norm=MAX_GRAD_NORM,
        poisson_sampling=True,
    )

    criterion = nn.CrossEntropyLoss()
    private_model.train()
    total_loss = 0.0
    batches_seen = 0

    for _ in range(LOCAL_EPOCHS):
        for features, labels in private_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            private_optimizer.zero_grad()
            logits = private_model(features)
            loss = criterion(logits, labels)
            loss.backward()
            private_optimizer.step()

            total_loss += float(loss.detach().item())
            batches_seen += 1

    # The accountant is updated by the DP optimizer on every private step.
    # Extract the underlying ordinary model's parameters for FedAvg.
    underlying_model = getattr(private_model, "_module", private_model)
    local_state = {
        key: value.detach().clone()
        for key, value in underlying_model.state_dict().items()
    }

    average_loss = total_loss / max(batches_seen, 1)
    return local_state, average_loss, batches_seen


# -------------------- Federated training --------------------

global_model = IntrusionDetectionModel(X_val.shape[1]).to(DEVICE)
global_state = {
    key: value.detach().clone()
    for key, value in global_model.state_dict().items()
}

history = []
best_validation_f1 = -1.0
best_round = 0
start_time = time.perf_counter()

for round_number in range(1, COMMUNICATION_ROUNDS + 1):
    print(f"\nCommunication round {round_number}/{COMMUNICATION_ROUNDS}")

    client_states = []
    accepted_sizes = []
    local_losses = []

    for index, dataset in enumerate(client_datasets):
        client_id = f"client_{index + 1}"

        if not check_admission(client_id, round_number, "before_training"):
            print(f"{client_id}: rejected before training")
            continue

        state, loss, steps = train_private_client(
            global_state, dataset, client_id
        )

        if not check_admission(client_id, round_number, "before_update_acceptance"):
            print(f"{client_id}: update rejected after training")
            continue

        client_states.append(state)
        accepted_sizes.append(client_sizes[index])
        local_losses.append(loss)
        print(
            f"{client_id}: accepted | mean batch loss={loss:.4f} | "
            f"DP steps this round={steps}"
        )

    if not client_states:
        raise RuntimeError("No client updates were accepted in this round.")

    global_state = aggregate_models(client_states, accepted_sizes)
    global_model.load_state_dict(global_state)
    metrics = evaluate(global_model)

    row = {
        "round": round_number,
        "accepted_clients": len(client_states),
        "weighted_mean_local_batch_loss": float(
            np.average(local_losses, weights=accepted_sizes)
        ),
        **metrics,
    }

    # Report each client's cumulative privacy expenditure after this round.
    epsilons = {}
    for client_id, engine in privacy_engines.items():
        epsilons[client_id] = float(engine.get_epsilon(delta=DELTA))
        row[f"{client_id}_epsilon"] = epsilons[client_id]

    row["max_client_epsilon"] = max(epsilons.values())
    history.append(row)

    print(
        f"Validation F1={metrics['validation_f1']:.4f} | "
        f"max client epsilon={row['max_client_epsilon']:.4f}, "
        f"delta={DELTA:g}"
    )

    # Model selection is based only on validation F1.
    if metrics["validation_f1"] > best_validation_f1:
        best_validation_f1 = metrics["validation_f1"]
        best_round = round_number
        torch.save(
            global_model.state_dict(),
            MODEL_DIR / "dp_zero_trust_fedavg_ids_model.pth",
        )

training_time = time.perf_counter() - start_time

# -------------------- Save results and privacy accounting --------------------

history_df = pd.DataFrame(history)
history_df.to_csv(RESULT_DIR / "dp_training_history.csv", index=False)
pd.DataFrame(audit_log).to_csv(
    RESULT_DIR / "admission_audit_log.csv", index=False
)

privacy_rows = []
for client_id, engine in privacy_engines.items():
    epsilon = float(engine.get_epsilon(delta=DELTA))
    privacy_rows.append({
        "client_id": client_id,
        "records": client_sizes[int(client_id.split("_")[1]) - 1],
        "accountant": ACCOUNTANT,
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm": MAX_GRAD_NORM,
        "delta": DELTA,
        "epsilon": epsilon,
        "accountant_history": str(engine.accountant),
    })

privacy_df = pd.DataFrame(privacy_rows)
privacy_df.to_csv(RESULT_DIR / "client_privacy_budgets.csv", index=False)

config = {
    "dataset": "UNSW-NB15",
    "algorithm": "Zero-Trust DP-FedAvg",
    "seed": SEED,
    "number_of_clients": NUM_CLIENTS,
    "communication_rounds": COMMUNICATION_ROUNDS,
    "local_epochs_per_round": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "optimizer": "Adam",
    "loss": "Unweighted CrossEntropyLoss",
    "aggregation": "Sample-count weighted FedAvg",
    "privacy_mechanism": "Record-level DP-SGD via Opacus",
    "accountant": ACCOUNTANT,
    "noise_multiplier": NOISE_MULTIPLIER,
    "max_grad_norm": MAX_GRAD_NORM,
    "delta": DELTA,
    "privacy_accounting": (
        "One persistent RDP accountant per client, composed across all "
        "communication rounds and local DP-SGD steps. Report maximum client epsilon."
    ),
    "secure_rng": False,
    "secure_rng_note": (
        "Opacus secure_mode is disabled in this prototype. The run is for "
        "experimental evaluation, not production cryptographic deployment."
    ),
    "device": str(DEVICE),
    "client_sizes": client_sizes,
    "best_round": best_round,
    "best_validation_f1": best_validation_f1,
    "training_time_seconds": training_time,
    "max_client_epsilon": float(privacy_df["epsilon"].max()),
    "delta": DELTA,
}

with open(RESULT_DIR / "dp_experiment_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

print("\nDP federated training completed.")
print(f"Best round: {best_round}")
print(f"Best validation F1: {best_validation_f1:.4f}")
print(f"Training time: {training_time:.2f} seconds")
print("\nClient privacy budgets:")
print(privacy_df[["client_id", "records", "epsilon", "delta"]].to_string(index=False))
print(f"\nSaved model: {MODEL_DIR / 'dp_zero_trust_fedavg_ids_model.pth'}")
print(f"Saved results: {RESULT_DIR}")
