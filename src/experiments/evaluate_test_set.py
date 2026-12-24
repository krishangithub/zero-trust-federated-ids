"""
Final held-out test evaluation for the UNSW-NB15 IDS experiments.

Run from the project root:
    python src/experiments/evaluate_test_set.py

The script loads the already-fitted preprocessing outputs in test.npz and
saved model checkpoints. It does not train models or fit preprocessing.
"""

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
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
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "unsw_nb15" / "test.npz"
RESULT_DIR = PROJECT_ROOT / "results" / "final_test_evaluation"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
DECISION_RULE = "argmax over the two output logits"
WARMUP_RUNS = 20
LATENCY_RUNS = 500
THROUGHPUT_REPEATS = 100

MODEL_CHECKPOINTS = {
    "Centralised": PROJECT_ROOT / "models" / "centralized" / "centralized_ids_model.pth",
    "FedAvg": PROJECT_ROOT / "models" / "federated" / "fedavg_ids_model.pth",
    "Zero-trust FedAvg": PROJECT_ROOT / "models" / "zero_trust" / "zero_trust_fedavg_ids_model.pth",
    "Label-flipped FedAvg": PROJECT_ROOT / "models" / "poisoning" / "poisoned_fedavg_ids_model.pth",
    "Screened FedAvg (exploratory)": PROJECT_ROOT / "models" / "poisoning_defended" / "defended_fedavg_ids_model.pth",
    "DP Zero-trust FedAvg": PROJECT_ROOT / "models" / "dp_zero_trust" / "dp_zero_trust_fedavg_ids_model.pth",
    "Secure Aggregation FedAvg": PROJECT_ROOT / "models" / "secure_aggregation" / "secure_aggregation_fedavg_ids_model.pth",
    "Integrated DP + Secure Aggregation": (
    PROJECT_ROOT
    / "models"
    / "dp_secure_zero_trust"
    / "dp_secure_zero_trust_fedavg_ids_model.pth"
    ),
}


class IntrusionDetectionModel(nn.Module):
    def __init__(self, input_features: int):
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


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file, read in bounded-size chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_test_arrays(X, y, attack_cat):
    """Validate test arrays before loading any model checkpoint."""
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D feature array; found shape {X.shape}.")
    if len(X) == 0:
        raise ValueError("The test set is empty.")
    if len(X) != len(y) or len(X) != len(attack_cat):
        raise ValueError(
            "X, y, and attack_cat must contain the same number of records."
        )
    if X.shape[1] != 192:
        raise ValueError(
            f"Expected 192 input features based on saved checkpoints; found {X.shape[1]}."
        )
    if not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all():
        raise ValueError("Test features must be numeric and contain no NaN or infinity.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Test labels must contain only binary values 0 and 1.")
    if pd.isna(attack_cat).any():
        raise ValueError("attack_cat contains missing values.")

    # In UNSW-NB15, label 0 denotes Normal and label 1 denotes an attack.
    is_normal_category = attack_cat.astype(str) == "Normal"
    if not np.array_equal(y == 0, is_normal_category):
        raise ValueError(
            "Binary labels are inconsistent with attack_cat: label 0 must "
            "correspond to 'Normal', and label 1 to an attack category."
        )


def synchronise():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def measure_latency(model, X):
    """Measure model-only latency with tensors already resident on the device."""
    sample = torch.as_tensor(X[:1], dtype=torch.float32, device=DEVICE)

    model.eval()
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(sample)
        synchronise()

        timings = []
        for _ in range(LATENCY_RUNS):
            synchronise()
            start = time.perf_counter()
            model(sample)
            synchronise()
            timings.append(time.perf_counter() - start)

    # Fixed-size batch throughput, rather than one huge full-test-set batch.
    n = min(BATCH_SIZE, len(X))
    batch = torch.as_tensor(X[:n], dtype=torch.float32, device=DEVICE)
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(batch)
        synchronise()

        start = time.perf_counter()
        for _ in range(THROUGHPUT_REPEATS):
            model(batch)
        synchronise()
        elapsed = time.perf_counter() - start

    return {
        "single_record_median_latency_ms": float(np.median(timings) * 1000),
        "single_record_p95_latency_ms": float(np.percentile(timings, 95) * 1000),
        "throughput_batch_size": int(n),
        "throughput_records_per_second": float(
            (n * THROUGHPUT_REPEATS) / elapsed
        ),
        "throughput_measurement_seconds": float(elapsed),
    }


def evaluate_one(name, checkpoint, X, y, attack_cat):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found for {name}: {checkpoint}")

    model = IntrusionDetectionModel(X.shape[1]).to(DEVICE)
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    x_tensor = torch.as_tensor(X, dtype=torch.float32)
    all_logits = []

    with torch.inference_mode():
        for start in range(0, len(x_tensor), BATCH_SIZE):
            batch = x_tensor[start:start + BATCH_SIZE].to(DEVICE)
            logits = model(batch)
            all_logits.append(logits.cpu())

    logits = torch.cat(all_logits, dim=0)
    probabilities = torch.softmax(logits, dim=1)[:, 1].numpy()
    # Binary decision rule: argmax over the two class logits.
    predictions = torch.argmax(logits, dim=1).numpy()

    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()

    metrics = {
        "model": name,
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
        "test_records": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision_attack_class": float(
            precision_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "recall_attack_class": float(
            recall_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "f1_attack_class": float(
            f1_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "macro_precision": float(
            precision_score(y, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y, predictions, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    per_class = classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=["Normal (0)", "Attack (1)"],
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for class_name in ["Normal (0)", "Attack (1)"]:
        row = {"model": name, "class": class_name}
        row.update(per_class[class_name])
        per_class_rows.append(row)

    cm = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual normal", "Actual attack"],
        columns=["Predicted normal", "Predicted attack"],
    )
    cm.index.name = "actual"
    cm.to_csv(RESULT_DIR / f"{safe_name(name)}_confusion_matrix.csv")

    # Attack-category breakdown is descriptive: the model predicts binary labels.
    category_rows = []
    for category in np.unique(attack_cat):
        mask = attack_cat == category
        category_rows.append({
            "model": name,
            "attack_category": str(category),
            "records": int(mask.sum()),
            "positive_prediction_rate": float((predictions[mask] == 1).mean()),
        })

    latency = measure_latency(model, X)
    metrics.update(latency)
    return metrics, per_class_rows, category_rows


def safe_name(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
    )


def main():
    print(f"Device: {DEVICE}")
    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"Test data not found: {TEST_PATH}")

    data = np.load(TEST_PATH, allow_pickle=False)
    X = data["X"]
    y = data["y"]
    attack_cat = data["attack_cat"]

    validate_test_arrays(X, y, attack_cat)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    test_sha256 = sha256_file(TEST_PATH)

    print(f"Test records: {len(y):,}")
    print(f"Feature count: {X.shape[1]}")
    print(f"Class counts: {dict(zip(*np.unique(y, return_counts=True)))}")
    print("Evaluating saved checkpoints. No training or preprocessing fit is performed.")

    summary_rows = []
    per_class_rows = []
    category_rows = []
    checkpoint_hashes = {}

    for name, checkpoint in MODEL_CHECKPOINTS.items():
        print(f"\nEvaluating: {name}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found for {name}: {checkpoint}")
        checkpoint_hashes[name] = {
            "path": str(checkpoint.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(checkpoint),
        }
        metrics, classes, categories = evaluate_one(
            name, checkpoint, X, y, attack_cat
        )
        summary_rows.append(metrics)
        per_class_rows.extend(classes)
        category_rows.extend(categories)
        print(
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"F1={metrics['f1_attack_class']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULT_DIR / "test_metrics_summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(
        RESULT_DIR / "per_class_metrics.csv", index=False
    )
    pd.DataFrame(category_rows).to_csv(
        RESULT_DIR / "attack_category_detection_rates.csv", index=False
    )

    run_info = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
        "branch": "main",
        "commit": "9da82dfed136b73fb3ab4bd937bb86fce95c5c7b"
        },
        "dataset": "UNSW-NB15",
        "split": "saved official test split",
        "test_records": int(len(y)),
        "input_features": int(X.shape[1]),
        "test_file": str(TEST_PATH.relative_to(PROJECT_ROOT)),
        "test_file_sha256": test_sha256,
        "checkpoint_sha256": checkpoint_hashes,
        "decision_rule": DECISION_RULE,
        "decision_threshold_note": (
            "Binary predictions use argmax over logits. This is equivalent "
            "to a class-1 probability threshold of 0.5 for a two-class softmax."
        ),
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "torch": torch.__version__,
        },
        "device": str(DEVICE),
        "batch_size_for_evaluation": BATCH_SIZE,
        "latency_warmup_runs": WARMUP_RUNS,
        "latency_measurement_runs": LATENCY_RUNS,
        "throughput_repeats": THROUGHPUT_REPEATS,
        "note": (
            "Models were loaded from existing checkpoints. The test set was not "
            "used for training, checkpoint selection, or preprocessing fitting. "
            "Latency is model-only on preloaded tensors and excludes data loading, "
            "preprocessing, network transfer, and end-to-end application overhead. "
            "Timing results are hardware- and runtime-dependent."
        ),
    }
    with open(RESULT_DIR / "evaluation_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    print("\nEvaluation complete.")
    print(f"Results saved under: {RESULT_DIR}")
    print("\nMain comparison:")
    columns = [
        "model", "accuracy", "precision_attack_class",
        "recall_attack_class", "f1_attack_class", "macro_f1",
        "roc_auc", "false_positive_rate",
        "single_record_median_latency_ms",
        "throughput_records_per_second",
    ]
    print(summary[columns].to_string(index=False))


if __name__ == "__main__":
    main()
