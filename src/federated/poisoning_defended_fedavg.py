import json
import random
import time
import sys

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
# 1. Import zero-trust components
# --------------------------------------------------

SECURITY_DIR = Path(__file__).resolve().parents[1] / "security"

sys.path.insert(0, str(SECURITY_DIR))

from zero_trust import (
    ZeroTrustAdmissionController,
    create_simulated_clients,
    get_simulated_credential
)


# --------------------------------------------------
# 2. Experiment configuration
# --------------------------------------------------

SEED = 42

NUM_CLIENTS = 4
COMMUNICATION_ROUNDS = 20
LOCAL_EPOCHS = 2

BATCH_SIZE = 256
LEARNING_RATE = 0.001

MALICIOUS_CLIENT_ID = 2

# Reject an update if its validation loss increases
# by more than this absolute amount.
VALIDATION_LOSS_THRESHOLD = 0.05

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "unsw_nb15"
)

CLIENT_DIR = DATA_DIR / "federated_clients"

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "poisoning_defended"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "poisoning_defended"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")


# --------------------------------------------------
# 3. Reproducibility
# --------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# --------------------------------------------------
# 4. Initialise zero-trust admission controller
# --------------------------------------------------

registered_clients = create_simulated_clients()

admission_controller = ZeroTrustAdmissionController(
    registered_clients
)

audit_log = []


def check_client_admission(client_id, round_number):

    credential = get_simulated_credential(client_id)

    result = admission_controller.evaluate(
        client_id=client_id,
        credential=credential,
        round_number=round_number
    )

    audit_log.append({
        "round": round_number,
        "client_id": client_id,
        "identity_check": result.identity_check,
        "authentication_check": result.authentication_check,
        "device_check": result.device_check,
        "authorisation_check": result.authorisation_check,
        "admitted": result.admitted,
        "reason": result.reason
    })

    return result.admitted


# --------------------------------------------------
# 5. Load validation dataset
# --------------------------------------------------

validation_data = np.load(
    DATA_DIR / "validation.npz"
)

X_val = validation_data["X"]
y_val = validation_data["y"]

val_dataset = TensorDataset(
    torch.tensor(X_val, dtype=torch.float32),
    torch.tensor(y_val, dtype=torch.long)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# --------------------------------------------------
# 6. Load federated client datasets
# --------------------------------------------------

client_datasets = []
client_sizes = []

for client_id in range(1, NUM_CLIENTS + 1):

    data = np.load(
        CLIENT_DIR / f"client_{client_id}.npz"
    )

    X_client = torch.tensor(
        data["X"],
        dtype=torch.float32
    )

    y_client = torch.tensor(
        data["y"],
        dtype=torch.long
    )

    original_distribution = torch.bincount(
        y_client,
        minlength=2
    ).tolist()

    # Simulate complete binary label flipping
    # for the selected malicious client.
    if client_id == MALICIOUS_CLIENT_ID:

        y_client = 1 - y_client

        print(
            f"WARNING: Client {client_id} is malicious. "
            f"Labels have been reversed."
        )

    dataset = TensorDataset(
        X_client,
        y_client
    )

    client_datasets.append(dataset)
    client_sizes.append(len(dataset))

    print(
        f"Client {client_id}: {len(dataset)} records | "
        f"Original label distribution: "
        f"{original_distribution}"
    )

assert sum(client_sizes) == 140272


# --------------------------------------------------
# 7. Calculate global class weights
# --------------------------------------------------

training_data = np.load(
    DATA_DIR / "train.npz"
)

y_train = training_data["y"]

class_counts = np.bincount(y_train)

class_weights = len(y_train) / (
    len(class_counts) * class_counts
)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)
)


# --------------------------------------------------
# 8. Define IDS neural network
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
# 9. Local client training
# --------------------------------------------------

def train_client(global_state, client_dataset):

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

    return (
        local_model.state_dict(),
        total_loss / LOCAL_EPOCHS
    )


# --------------------------------------------------
# 10. FedAvg aggregation
# --------------------------------------------------

def aggregate_models(client_states, client_sizes):

    if not client_states:

        raise RuntimeError(
            "Cannot aggregate because no client updates were accepted."
        )

    total_records = sum(client_sizes)

    global_state = {}

    for key in client_states[0].keys():

        weighted_parameters = []

        for state, size in zip(client_states, client_sizes):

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
# 11. Model evaluation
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

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    return {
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


# --------------------------------------------------
# 12. Evaluate individual candidate update
# --------------------------------------------------

def evaluate_candidate_state(state_dict):

    candidate_model = IntrusionDetectionModel(
        input_features=X_val.shape[1]
    ).to(DEVICE)

    candidate_model.load_state_dict(state_dict)

    return evaluate_global_model(candidate_model)


# --------------------------------------------------
# 13. Initialise global model
# --------------------------------------------------

global_model = IntrusionDetectionModel(
    input_features=X_val.shape[1]
).to(DEVICE)

global_state = {
    key: value.detach().clone()
    for key, value in global_model.state_dict().items()
}


# --------------------------------------------------
# 14. Federated training with update screening
# --------------------------------------------------

history = []
update_diagnostics = []

best_val_loss = float("inf")
best_round = 0

training_start = time.perf_counter()

print("\nStarting defended federated training...")


for round_number in range(1, COMMUNICATION_ROUNDS + 1):

    print(
        f"\nCommunication Round "
        f"[{round_number}/{COMMUNICATION_ROUNDS}]"
    )

    # Evaluate the current global model.
    global_model.load_state_dict(global_state)

    baseline_metrics = evaluate_global_model(global_model)

    baseline_loss = baseline_metrics["validation_loss"]

    print(
        f"Current global validation loss: "
        f"{baseline_loss:.4f}"
    )

    accepted_states = []
    accepted_sizes = []
    accepted_losses = []

    rejected_clients = []

    # --------------------------------------------------
    # Process individual client updates
    # --------------------------------------------------

    for index in range(NUM_CLIENTS):

        client_id = f"client_{index + 1}"

        # Check 1: Admission before local training.
        if not check_client_admission(
            client_id,
            round_number
        ):

            print(
                f"{client_id}: rejected by admission controller"
            )

            continue

        # Train local client model.
        local_state, local_loss = train_client(
            global_state,
            client_datasets[index]
        )

        # Check 2: Re-authorisation before update evaluation.
        if not check_client_admission(
            client_id,
            round_number
        ):

            print(
                f"{client_id}: update rejected by admission controller"
            )

            continue

        # Evaluate candidate model.
        candidate_metrics = evaluate_candidate_state(
            local_state
        )

        candidate_loss = candidate_metrics["validation_loss"]

        loss_difference = candidate_loss - baseline_loss

        relative_loss_change = (
            loss_difference / baseline_loss
            if baseline_loss != 0
            else 0.0
        )

        # --------------------------------------------------
        # Validation-based update screening
        # --------------------------------------------------

        rejected = (
            loss_difference > VALIDATION_LOSS_THRESHOLD
        )

        if rejected:

            decision = "REJECTED"

            rejected_clients.append(client_id)

            print(
                f"{client_id}: UPDATE REJECTED | "
                f"Loss increase: {loss_difference:+.4f}"
            )

        else:

            decision = "ACCEPTED"

            accepted_states.append(local_state)

            accepted_sizes.append(client_sizes[index])

            accepted_losses.append(local_loss)

            print(
                f"{client_id}: UPDATE ACCEPTED | "
                f"Loss difference: {loss_difference:+.4f}"
            )

        # Record experimental ground truth.
        # This field is NOT used by the screening decision.
        update_diagnostics.append({

            "round": round_number,

            "client_id": client_id,

            "is_malicious": (
                index + 1 == MALICIOUS_CLIENT_ID
            ),

            "baseline_validation_loss": baseline_loss,

            "candidate_validation_loss": candidate_loss,

            "loss_difference": loss_difference,

            "relative_loss_change": relative_loss_change,

            "threshold": VALIDATION_LOSS_THRESHOLD,

            "decision": decision,

            "candidate_accuracy": candidate_metrics["accuracy"],

            "candidate_precision": candidate_metrics["precision"],

            "candidate_recall": candidate_metrics["recall"],

            "candidate_f1": candidate_metrics["f1"],

            "candidate_roc_auc": candidate_metrics["roc_auc"],

            "local_training_loss": local_loss
        })

    # --------------------------------------------------
    # Aggregate accepted updates
    # --------------------------------------------------

    if not accepted_states:

        raise RuntimeError(
            f"No client updates accepted in round {round_number}."
        )

    global_state = aggregate_models(
        accepted_states,
        accepted_sizes
    )

    global_model.load_state_dict(global_state)

    # Evaluate aggregated global model.
    metrics = evaluate_global_model(global_model)

    average_local_loss = np.average(
        accepted_losses,
        weights=accepted_sizes
    )

    round_result = {

        "round": round_number,

        "accepted_clients": len(accepted_states),

        "rejected_clients": len(rejected_clients),

        "accepted_client_ids": ",".join(
            [
                f"client_{i + 1}"
                for i in range(NUM_CLIENTS)
                if f"client_{i + 1}" not in rejected_clients
            ]
        ),

        "rejected_client_ids": ",".join(
            rejected_clients
        ),

        "average_local_loss": float(average_local_loss),

        **metrics
    }

    history.append(round_result)

    print(
        f"\nRound {round_number} summary:"
    )

    print(
        f"Accepted clients: {len(accepted_states)}"
    )

    print(
        f"Rejected clients: {len(rejected_clients)}"
    )

    print(
        f"Validation loss: {metrics['validation_loss']:.4f} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )

    # Save best model using validation loss.
    if metrics["validation_loss"] < best_val_loss:

        best_val_loss = metrics["validation_loss"]

        best_round = round_number

        torch.save(
            global_model.state_dict(),
            MODEL_DIR / "defended_fedavg_ids_model.pth"
        )


training_time = time.perf_counter() - training_start


# --------------------------------------------------
# 15. Calculate attack detection statistics
# --------------------------------------------------

diagnostics_df = pd.DataFrame(update_diagnostics)

true_malicious = diagnostics_df["is_malicious"]

predicted_malicious = (
    diagnostics_df["decision"] == "REJECTED"
)

true_positives = int(
    (true_malicious & predicted_malicious).sum()
)

false_positives = int(
    (~true_malicious & predicted_malicious).sum()
)

true_negatives = int(
    (~true_malicious & ~predicted_malicious).sum()
)

false_negatives = int(
    (true_malicious & ~predicted_malicious).sum()
)

detection_rate = (
    true_positives / (true_positives + false_negatives)
    if (true_positives + false_negatives) > 0
    else 0.0
)

false_rejection_rate = (
    false_positives / (false_positives + true_negatives)
    if (false_positives + true_negatives) > 0
    else 0.0
)

screening_metrics = {

    "true_positives": true_positives,

    "false_positives": false_positives,

    "true_negatives": true_negatives,

    "false_negatives": false_negatives,

    "detection_rate": detection_rate,

    "false_rejection_rate": false_rejection_rate
}


# --------------------------------------------------
# 16. Save experiment results
# --------------------------------------------------

pd.DataFrame(history).to_csv(
    RESULT_DIR / "defended_training_history.csv",
    index=False
)

diagnostics_df.to_csv(
    RESULT_DIR / "defended_update_diagnostics.csv",
    index=False
)

pd.DataFrame(audit_log).to_csv(
    RESULT_DIR / "defended_admission_audit_log.csv",
    index=False
)


# --------------------------------------------------
# 17. Save experiment configuration
# --------------------------------------------------

config = {

    "dataset": "UNSW-NB15",

    "algorithm": (
        "Zero-Trust FedAvg with Validation-Based "
        "Client Update Screening"
    ),

    "seed": SEED,

    "number_of_clients": NUM_CLIENTS,

    "communication_rounds": COMMUNICATION_ROUNDS,

    "local_epochs": LOCAL_EPOCHS,

    "batch_size": BATCH_SIZE,

    "learning_rate": LEARNING_RATE,

    "optimizer": "Adam",

    "aggregation": "Sample-count weighted FedAvg",

    "admission_checks": [
        "Identity",
        "Authentication",
        "Device posture",
        "Round-level authorisation"
    ],

    "attack_type": "Label flipping",

    "malicious_client_id": MALICIOUS_CLIENT_ID,

    "malicious_clients": 1,

    "attack_strategy": "Complete binary label reversal",

    "defence": "Validation-based individual update screening",

    "validation_loss_threshold": VALIDATION_LOSS_THRESHOLD,

    "rejection_condition": (
        "candidate_validation_loss - baseline_validation_loss > threshold"
    ),

    "update_rejection_enabled": True,

    "device": str(DEVICE),

    "best_round": best_round,

    "best_validation_loss": best_val_loss,

    "training_time_seconds": training_time,

    "client_sizes": client_sizes,

    "screening_metrics": screening_metrics
}

with open(
    RESULT_DIR / "defended_experiment_config.json",
    "w"
) as file:

    json.dump(config, file, indent=4)


# --------------------------------------------------
# 18. Final summary
# --------------------------------------------------

print("\nDefended federated training completed.")

print(f"Best round: {best_round}")

print(f"Best validation loss: {best_val_loss:.4f}")

print(f"Training time: {training_time:.2f} seconds")

print("\nUpdate screening results:")

print(f"True positives: {true_positives}")

print(f"False positives: {false_positives}")

print(f"True negatives: {true_negatives}")

print(f"False negatives: {false_negatives}")

print(f"Detection rate: {detection_rate:.4f}")

print(f"False rejection rate: {false_rejection_rate:.4f}")

print(
    "\nResults saved to:",
    RESULT_DIR
)