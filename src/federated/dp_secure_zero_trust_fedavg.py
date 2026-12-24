"""
Integrated DP + pairwise-mask secure-aggregation + simulated zero-trust FedAvg.

Run from the repository root:
    python src/federated/dp_secure_zero_trust_fedavg.py

Important scope:
- Record-level DP-SGD is applied locally through Opacus.
- Each client has a persistent RDP accountant across all rounds.
- DP-trained, sample-weighted model deltas are pairwise masked before aggregation.
- The coordinator sums masked deltas; pairwise masks cancel.
- Simulated zero-trust checks run before local training and before submission.
- The official test set is never loaded. Checkpoint selection uses validation F1.

This is an experimental single-process simulation, NOT a production secure-
aggregation protocol. Pairwise secrets and client computations share one
process; there is no authenticated key exchange, distributed secret storage,
dropout recovery, or protection against a malicious coordinator. The mask
generator uses NumPy's PRNG seeded from pairwise secret material and is not a
cryptographic PRG. Opacus secure_mode is disabled, so DP noise generation is
also not configured for production cryptographic security.
"""

import copy
import hashlib
import json
import random
import secrets
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import opacus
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

# -------------------- Experiment configuration --------------------

SEED = 42
NUM_CLIENTS = 4
COMMUNICATION_ROUNDS = 20
LOCAL_EPOCHS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001

# DP-SGD settings: epsilon is calculated by the accountant after training.
NOISE_MULTIPLIER = 1.2
MAX_GRAD_NORM = 1.0
DELTA = 1e-5
ACCOUNTANT = "rdp"

# Pairwise mask scale is for numerical demonstration only.
MASK_SCALE = 1.0

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
CLIENT_DIR = DATA_DIR / "federated_clients"
MODEL_DIR = PROJECT_ROOT / "models" / "dp_secure_zero_trust"
RESULT_DIR = PROJECT_ROOT / "results" / "dp_secure_zero_trust"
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
print(f"PyTorch: {torch.__version__}")
print(f"Opacus: {opacus.__version__}")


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

for client_number in range(1, NUM_CLIENTS + 1):
    data = np.load(CLIENT_DIR / f"client_{client_number}.npz")
    dataset = TensorDataset(
        torch.tensor(data["X"], dtype=torch.float32),
        torch.tensor(data["y"], dtype=torch.long),
    )
    client_datasets.append(dataset)
    client_sizes.append(len(dataset))
    print(f"Client {client_number}: {len(dataset):,} records")

if sum(client_sizes) != 140272:
    raise ValueError(
        f"Expected 140272 training records across clients; found {sum(client_sizes)}"
    )


# -------------------- Simulated zero-trust admission --------------------

registered_clients = create_simulated_clients()
admission_controller = ZeroTrustAdmissionController(registered_clients)
audit_rows = []


def check_admission(client_id, round_number, stage):
    decision = admission_controller.evaluate(
        client_id=client_id,
        credential=get_simulated_credential(client_id),
        round_number=round_number,
    )
    audit_rows.append({
        "round": round_number,
        "client_id": client_id,
        "stage": stage,
        "identity_check": bool(decision.identity_check),
        "authentication_check": bool(decision.authentication_check),
        "device_check": bool(decision.device_check),
        "authorisation_check": bool(decision.authorisation_check),
        "admitted": bool(decision.admitted),
        "reason": decision.reason,
    })
    return bool(decision.admitted)


# One persistent RDP accountant per client. This tracks cumulative DP-SGD
# expenditure across that client's local steps in all communication rounds.
privacy_engines = {
    f"client_{i}": PrivacyEngine(accountant=ACCOUNTANT, secure_mode=False)
    for i in range(1, NUM_CLIENTS + 1)
}
cumulative_private_steps = {f"client_{i}": 0 for i in range(1, NUM_CLIENTS + 1)}


# -------------------- Pairwise masking simulation --------------------

# A distinct pairwise secret is generated for each unordered client pair.
# In this single-process demonstration, secrets are not isolated from the
# coordinator and do not establish a production security boundary.
pairwise_secrets = {
    (i, j): secrets.token_bytes(32)
    for i in range(NUM_CLIENTS)
    for j in range(i + 1, NUM_CLIENTS)
}


def pairwise_mask(secret, round_number, parameter_name, shape):
    material = (
        secret
        + f"|round={round_number}|parameter={parameter_name}".encode("utf-8")
    )
    digest = hashlib.sha256(material).digest()
    seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, MASK_SCALE, size=shape).astype(np.float64)
    return torch.from_numpy(values)


def mask_weighted_delta(client_index, weighted_delta, round_number):
    masked = {}
    for name, tensor in weighted_delta.items():
        value = tensor.detach().cpu().to(torch.float64).clone()

        for other in range(NUM_CLIENTS):
            if other == client_index:
                continue

            pair = tuple(sorted((client_index, other)))
            mask = pairwise_mask(
                pairwise_secrets[pair],
                round_number,
                name,
                tuple(value.shape),
            )

            if client_index < other:
                value += mask
            else:
                value -= mask

        masked[name] = value

    return masked


def secure_aggregate(masked_updates):
    if len(masked_updates) != NUM_CLIENTS:
        raise ValueError(
            "This prototype requires all four clients in every round; "
            "dropout recovery is not implemented."
        )

    aggregate = {}
    for name in masked_updates[0]:
        aggregate[name] = torch.stack(
            [update[name] for update in masked_updates], dim=0
        ).sum(dim=0)
    return aggregate


def verify_mask_cancellation():
    sample_updates = [
        {"weight": torch.full((3, 2), float(i + 1), dtype=torch.float64)}
        for i in range(NUM_CLIENTS)
    ]
    masked = [
        mask_weighted_delta(i, sample_updates[i], round_number=0)
        for i in range(NUM_CLIENTS)
    ]
    recovered = secure_aggregate(masked)["weight"]
    expected = sum(update["weight"] for update in sample_updates)
    error = float(torch.max(torch.abs(recovered - expected)).item())
    if error > 1e-9:
        raise RuntimeError(f"Mask cancellation failed: max error={error}")
    return error


# -------------------- Local DP-SGD training --------------------

def train_private_client(global_state, dataset, client_id):
    model = IntrusionDetectionModel(X_val.shape[1]).to(DEVICE)
    model.load_state_dict(global_state)

    base_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    private_model, private_optimizer, private_loader = (
        privacy_engines[client_id].make_private(
            module=model,
            optimizer=optimizer,
            data_loader=base_loader,
            noise_multiplier=NOISE_MULTIPLIER,
            max_grad_norm=MAX_GRAD_NORM,
            poisson_sampling=True,
        )
    )

    # Unweighted loss: avoids introducing global class weights derived from
    # the combined client labels into this DP experiment.
    criterion = nn.CrossEntropyLoss()
    private_model.train()
    total_loss = 0.0
    steps = 0

    for _ in range(LOCAL_EPOCHS):
        for features, labels in private_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            private_optimizer.zero_grad()
            loss = criterion(private_model(features), labels)
            loss.backward()
            private_optimizer.step()

            total_loss += float(loss.detach().item())
            steps += 1

    underlying_model = getattr(private_model, "_module", private_model)
    local_state = {
        key: value.detach().cpu().clone()
        for key, value in underlying_model.state_dict().items()
    }

    return local_state, total_loss / max(steps, 1), steps


# -------------------- Validation --------------------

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


# -------------------- Federated training --------------------

global_model = IntrusionDetectionModel(X_val.shape[1]).to(DEVICE)
global_state = {
    key: value.detach().cpu().clone()
    for key, value in global_model.state_dict().items()
}

mask_test_error = verify_mask_cancellation()
print(
    "Pairwise-mask cancellation self-test passed; "
    f"maximum error={mask_test_error:.2e}"
)

history = []
best_validation_f1 = -1.0
best_round = 0
start_time = time.perf_counter()

for round_number in range(1, COMMUNICATION_ROUNDS + 1):
    print(f"\nCommunication round {round_number}/{COMMUNICATION_ROUNDS}")

    masked_updates = []
    local_losses = []
    local_steps = []
    total_records = sum(client_sizes)

    for client_index, dataset in enumerate(client_datasets):
        client_id = f"client_{client_index + 1}"

        if not check_admission(client_id, round_number, "before_training"):
            raise RuntimeError(f"{client_id} failed admission before training.")

        local_state, local_loss, steps = train_private_client(
            global_state, dataset, client_id
        )

        if not check_admission(
            client_id, round_number, "before_masked_update_submission"
        ):
            raise RuntimeError(
                f"{client_id} failed re-authorisation before update submission."
            )

        sample_weight = client_sizes[client_index] / total_records
        weighted_delta = {
            name: (
                local_state[name].to(torch.float64)
                - global_state[name].to(torch.float64)
            ) * sample_weight
            for name in global_state
        }

        masked_updates.append(
            mask_weighted_delta(
                client_index, weighted_delta, round_number
            )
        )
        local_losses.append(local_loss)
        local_steps.append(steps)
        cumulative_private_steps[client_id] += steps

        print(
            f"{client_id}: admitted; DP-trained update masked and submitted "
            f"(steps={steps})"
        )

    # Coordinator sums masked weighted deltas. Pairwise masks cancel.
    aggregate_delta = secure_aggregate(masked_updates)

    global_state = {
        name: (
            global_state[name].to(torch.float64) + aggregate_delta[name]
        ).to(torch.float32)
        for name in global_state
    }
    global_model.load_state_dict(global_state)

    metrics = evaluate(global_model)
    epsilons = {
        client_id: float(engine.get_epsilon(delta=DELTA))
        for client_id, engine in privacy_engines.items()
    }

    row = {
        "round": round_number,
        "participating_clients": len(masked_updates),
        "total_training_records": total_records,
        "weighted_mean_local_loss": float(
            np.average(local_losses, weights=client_sizes)
        ),
        "total_private_optimizer_steps": int(sum(local_steps)),
        **metrics,
    }
    for client_id, epsilon in epsilons.items():
        row[f"{client_id}_epsilon"] = epsilon
    row["max_client_epsilon"] = max(epsilons.values())
    history.append(row)

    print(
        f"Validation F1={metrics['validation_f1']:.4f} | "
        f"ROC-AUC={metrics['validation_roc_auc']:.4f} | "
        f"max client epsilon={row['max_client_epsilon']:.4f} "
        f"(delta={DELTA:g})"
    )

    if metrics["validation_f1"] > best_validation_f1:
        best_validation_f1 = metrics["validation_f1"]
        best_round = round_number
        torch.save(
            global_model.state_dict(),
            MODEL_DIR / "dp_secure_zero_trust_fedavg_ids_model.pth",
        )

training_time = time.perf_counter() - start_time

# -------------------- Save outputs --------------------

history_df = pd.DataFrame(history)
history_df.to_csv(
    RESULT_DIR / "dp_secure_training_history.csv", index=False
)
pd.DataFrame(audit_rows).to_csv(
    RESULT_DIR / "admission_audit_log.csv", index=False
)

privacy_rows = []
for index, (client_id, engine) in enumerate(privacy_engines.items()):
    privacy_rows.append({
        "client_id": client_id,
        "records": client_sizes[index],
        "accountant": ACCOUNTANT,
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm": MAX_GRAD_NORM,
        "delta": DELTA,
        "epsilon": float(engine.get_epsilon(delta=DELTA)),
        "optimizer_steps": cumulative_private_steps[client_id],
    })

privacy_df = pd.DataFrame(privacy_rows)
privacy_df.to_csv(
    RESULT_DIR / "client_privacy_budgets.csv", index=False
)

config = {
    "dataset": "UNSW-NB15",
    "algorithm": "Simulated zero-trust DP-SecAgg FedAvg",
    "seed": SEED,
    "number_of_clients": NUM_CLIENTS,
    "client_sizes": client_sizes,
    "communication_rounds": COMMUNICATION_ROUNDS,
    "local_epochs_per_round": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "optimizer": "Adam; recreated for each client in each round",
    "loss": "Unweighted CrossEntropyLoss",
    "aggregation": "Sample-count weighted model-delta aggregation",
    "differential_privacy": {
        "mechanism": "Record-level DP-SGD using Opacus",
        "accountant": ACCOUNTANT,
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm": MAX_GRAD_NORM,
        "delta": DELTA,
        "accounting": (
            "Persistent per-client RDP accountant across all local DP-SGD "
            "steps and communication rounds; maximum client epsilon reported."
        ),
        "secure_rng": False,
        "secure_rng_note": (
            "Opacus secure_mode is disabled; this is not a production "
            "cryptographic DP deployment."
        ),
    },
    "secure_aggregation": {
        "mechanism": "Pairwise additive masking of sample-weighted DP model deltas",
        "mask_scale": MASK_SCALE,
        "mask_cancellation_self_test_max_error": mask_test_error,
        "all_clients_required": True,
        "dropout_recovery": False,
        "cryptographic_security": False,
        "limitation": (
            "Single-process mechanics simulation. Pairwise secrets share the "
            "process environment; no authenticated key exchange, distributed "
            "secret storage, secure PRG, or dropout recovery."
        ),
    },
    "zero_trust": (
        "Simulated identity, credential, device-posture, and authorisation "
        "checks before training and before update submission."
    ),
    "device": str(DEVICE),
    "best_round": best_round,
    "best_validation_f1": best_validation_f1,
    "training_time_seconds": training_time,
    "maximum_client_epsilon": float(privacy_df["epsilon"].max()),
    "delta": DELTA,
    "test_set_used": False,
}

with open(
    RESULT_DIR / "dp_secure_experiment_config.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(config, file, indent=2)

print("\nIntegrated DP + secure aggregation experiment completed.")
print(f"Best round: {best_round}")
print(f"Best validation F1: {best_validation_f1:.4f}")
print(f"Training time: {training_time:.2f} seconds")
print("\nClient privacy budgets:")
print(
    privacy_df[
        ["client_id", "records", "optimizer_steps", "epsilon", "delta"]
    ].to_string(index=False)
)
print(f"\nSaved model: {MODEL_DIR / 'dp_secure_zero_trust_fedavg_ids_model.pth'}")
print(f"Saved results: {RESULT_DIR}")
