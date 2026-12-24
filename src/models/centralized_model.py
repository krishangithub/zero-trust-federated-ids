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
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.001

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
MODEL_DIR = PROJECT_ROOT / "models" / "centralized"
RESULT_DIR = PROJECT_ROOT / "results" / "centralized"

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

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"Using device: {DEVICE}")


# --------------------------------------------------
# 3. Load datasets
# --------------------------------------------------

print("\nLoading processed datasets...")

train_data = np.load(DATA_DIR / "train.npz")
val_data = np.load(DATA_DIR / "validation.npz")

X_train = train_data["X"]
y_train = train_data["y"]

X_val = val_data["X"]
y_val = val_data["y"]

print(f"Training shape:   {X_train.shape}")
print(f"Validation shape: {X_val.shape}")


# --------------------------------------------------
# 4. Convert datasets to PyTorch tensors
# --------------------------------------------------

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.long
)

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.long
)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# --------------------------------------------------
# 5. Define IDS neural network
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


model = IntrusionDetectionModel(
    input_features=X_train.shape[1]
).to(DEVICE)

print("\nModel architecture:")
print(model)


# --------------------------------------------------
# 6. Class weights and loss function
# --------------------------------------------------

class_counts = np.bincount(y_train)

class_weights = len(y_train) / (
    len(class_counts) * class_counts
)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print(f"\nClass weights: {class_weights}")

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 7. Validation function
# --------------------------------------------------

def evaluate_model(model, data_loader):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for features, labels in data_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * len(labels)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    average_loss = total_loss / len(data_loader.dataset)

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

    auc = roc_auc_score(
        all_labels,
        all_probabilities
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc
    }


# --------------------------------------------------
# 8. Training loop
# --------------------------------------------------

print("\nStarting model training...")

history = []

best_val_loss = float("inf")
best_epoch = 0

start_time = time.perf_counter()

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item() * len(labels)

    train_loss = (
        total_train_loss / len(train_dataset)
    )

    val_metrics = evaluate_model(
        model,
        val_loader
    )

    epoch_result = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_metrics["loss"],
        "validation_accuracy": val_metrics["accuracy"],
        "validation_precision": val_metrics["precision"],
        "validation_recall": val_metrics["recall"],
        "validation_f1": val_metrics["f1"],
        "validation_roc_auc": val_metrics["roc_auc"]
    }

    history.append(epoch_result)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val F1: {val_metrics['f1']:.4f}"
    )

    # Save model with lowest validation loss
    if val_metrics["loss"] < best_val_loss:

        best_val_loss = val_metrics["loss"]
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            MODEL_DIR / "centralized_ids_model.pth"
        )


training_time = time.perf_counter() - start_time

print(f"\nTraining completed in {training_time:.2f} seconds")
print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.4f}")


# --------------------------------------------------
# 9. Save training history
# --------------------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)


# --------------------------------------------------
# 10. Load best model
# --------------------------------------------------

model.load_state_dict(
    torch.load(
        MODEL_DIR / "centralized_ids_model.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# --------------------------------------------------
# 11. Inference performance measurement
# --------------------------------------------------

def measure_inference_performance(model, X):

    model.eval()

    # Warm-up
    with torch.no_grad():

        for _ in range(10):
            sample = torch.tensor(
                X[:1],
                dtype=torch.float32
            ).to(DEVICE)

            model(sample)

    # Single-record latency
    sample = torch.tensor(
        X[:1],
        dtype=torch.float32
    ).to(DEVICE)

    single_times = []

    with torch.no_grad():

        for _ in range(1000):

            start = time.perf_counter()

            model(sample)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            single_times.append(
                time.perf_counter() - start
            )

    single_record_latency_ms = (
        np.median(single_times) * 1000
    )

    # Batch throughput
    batch = torch.tensor(
        X,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():

        start = time.perf_counter()

        model(batch)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        batch_time = time.perf_counter() - start

    throughput = len(X) / batch_time

    return {
        "single_record_latency_ms": single_record_latency_ms,
        "batch_inference_time_seconds": batch_time,
        "batch_throughput_records_per_second": throughput
    }


inference_metrics = measure_inference_performance(
    model,
    X_val
)


# --------------------------------------------------
# 12. Save experiment configuration
# --------------------------------------------------

config = {
    "dataset": "UNSW-NB15",
    "seed": SEED,
    "architecture": "194/192-128-64-2",
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "optimizer": "Adam",
    "loss": "Weighted Cross Entropy",
    "device": str(DEVICE),
    "input_features": int(X_train.shape[1]),
    "class_weights": class_weights.tolist(),
    "best_epoch": best_epoch,
    "best_validation_loss": best_val_loss,
    "training_time_seconds": training_time,
    **inference_metrics
}

with open(
    RESULT_DIR / "experiment_config.json",
    "w"
) as file:

    json.dump(config, file, indent=4)


# --------------------------------------------------
# 13. Display final validation results
# --------------------------------------------------

best_metrics = history[best_epoch - 1]

print("\nBest model validation results:")

for metric, value in best_metrics.items():
    print(f"{metric}: {value}")

print("\nInference performance:")

for metric, value in inference_metrics.items():
    print(f"{metric}: {value:.6f}")


print("\nExperiment configuration saved.")
print(f"Model: {MODEL_DIR}")
print(f"Results: {RESULT_DIR}")