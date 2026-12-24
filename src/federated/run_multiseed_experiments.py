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


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"

EXPERIMENT_DIR = DATA_DIR / "experiments" / "multiseed"

RESULT_DIR = PROJECT_ROOT / "results" / "multiseed"

MODEL_DIR = PROJECT_ROOT / "models" / "multiseed"

PARTITION_SEEDS = [42, 7, 21, 84, 123]

TRAINING_SEED = 2026

NUM_CLIENTS = 4
NUM_ROUNDS = 20
LOCAL_EPOCHS = 2

BATCH_SIZE = 256
LEARNING_RATE = 0.001

DIRICHLET_ALPHA = 0.5

MALICIOUS_CLIENT_ID = 2

DEVICE = torch.device("cpu")


# =========================================================
# 2. CREATE OUTPUT DIRECTORIES
# =========================================================

EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 3. REPRODUCIBILITY
# =========================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =========================================================
# 4. MODEL DEFINITION
# =========================================================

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


# =========================================================
# 5. GENERATE DIRICHLET PARTITION
# =========================================================

def generate_partition(X, y, attack_cat, partition_seed):

    rng = np.random.default_rng(partition_seed)

    client_indices = [
        [] for _ in range(NUM_CLIENTS)
    ]

    for class_label in np.unique(y):

        class_indices = np.where(y == class_label)[0]

        rng.shuffle(class_indices)

        proportions = rng.dirichlet(
            np.repeat(DIRICHLET_ALPHA, NUM_CLIENTS)
        )

        client_counts = rng.multinomial(
            len(class_indices),
            proportions
        )

        start = 0

        for client_id, count in enumerate(client_counts):

            end = start + count

            allocated = class_indices[start:end]

            client_indices[client_id].extend(
                allocated.tolist()
            )

            start = end

    for indices in client_indices:
        rng.shuffle(indices)

    all_indices = np.concatenate([
        np.asarray(indices, dtype=np.int64)
        for indices in client_indices
    ])

    assert len(all_indices) == len(X)
    assert len(np.unique(all_indices)) == len(X)

    assert np.array_equal(
        np.sort(all_indices),
        np.arange(len(X))
    )

    partition_path = (
        EXPERIMENT_DIR /
        f"seed_{partition_seed}" /
        "clients"
    )

    partition_path.mkdir(
        parents=True,
        exist_ok=True
    )

    clients = {}

    metadata = {
        "dataset": "UNSW-NB15",
        "partition_seed": partition_seed,
        "partitioning_method": "Dirichlet",
        "dirichlet_alpha": DIRICHLET_ALPHA,
        "number_of_clients": NUM_CLIENTS,
        "clients": []
    }

    for index, indices in enumerate(client_indices):

        client_id = index + 1

        indices = np.asarray(
            indices,
            dtype=np.int64
        )

        X_client = X[indices]
        y_client = y[indices]
        attack_cat_client = attack_cat[indices]

        np.savez_compressed(
            partition_path / f"client_{client_id}.npz",
            X=X_client,
            y=y_client,
            attack_cat=attack_cat_client
        )

        counts = np.bincount(
            y_client,
            minlength=2
        )

        clients[client_id] = {
            "X": X_client,
            "y": y_client,
            "size": len(y_client)
        }

        metadata["clients"].append({

            "client_id": client_id,
            "records": len(y_client),
            "normal_records": int(counts[0]),
            "attack_records": int(counts[1]),
            "attack_percentage": float(
                counts[1] / len(y_client) * 100
            )

        })

    with open(
        partition_path.parent / "partition_metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    return clients


# =========================================================
# 6. MODEL UPDATE UTILITIES
# =========================================================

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


# =========================================================
# 7. LOCAL CLIENT TRAINING
# =========================================================

def train_client(global_model, client_data, class_weights):

    local_model = copy.deepcopy(global_model)

    local_model.train()

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    dataset = TensorDataset(
        torch.tensor(
            client_data["X"],
            dtype=torch.float32
        ),
        torch.tensor(
            client_data["y"],
            dtype=torch.long
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    for _ in range(LOCAL_EPOCHS):

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            outputs = local_model(X_batch)

            loss = criterion(
                outputs,
                y_batch
            )

            loss.backward()

            optimizer.step()

    return copy.deepcopy(
        local_model.state_dict()
    )


# =========================================================
# 8. FEDAVG AGGREGATION
# =========================================================

def aggregate_models(client_updates, clients):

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
                clients[client_id]["size"]
                / total_samples
            )

            aggregated_state[key] += (
                state[key] * weight
            )

    return aggregated_state


# =========================================================
# 9. RUN ONE EXPERIMENT
# =========================================================

def run_experiment(
    partition_seed,
    scenario,
    original_clients,
    class_weights
):

    is_poisoned = scenario == "poisoned"

    # Reset training randomness.
    # Clean and poisoned runs therefore start identically.

    set_seed(TRAINING_SEED)

    clients = {}

    for client_id, client_data in original_clients.items():

        X_client = client_data["X"].copy()
        y_client = client_data["y"].copy()

        is_malicious = (
            is_poisoned
            and client_id == MALICIOUS_CLIENT_ID
        )

        if is_malicious:

            y_client = 1 - y_client

        clients[client_id] = {
            "X": X_client,
            "y": y_client,
            "size": len(y_client),
            "is_malicious": is_malicious
        }

    input_size = clients[1]["X"].shape[1]

    global_model = IDSModel(input_size).to(DEVICE)

    diagnostic_records = []
    training_history = []

    print("\n" + "=" * 65)
    print(
        f"Partition seed: {partition_seed} | "
        f"Scenario: {scenario.upper()}"
    )
    print("=" * 65)

    start_time = time.time()

    for round_number in range(1, NUM_ROUNDS + 1):

        global_state = copy.deepcopy(
            global_model.state_dict()
        )

        client_updates = []
        client_deltas = {}

        # ---------------------------------------------
        # Train all clients
        # ---------------------------------------------

        for client_id in range(1, NUM_CLIENTS + 1):

            candidate_state = train_client(
                global_model,
                clients[client_id],
                class_weights
            )

            delta = flatten_state_difference(
                candidate_state,
                global_state
            )

            client_deltas[client_id] = delta

            client_updates.append(
                (client_id, candidate_state)
            )

        # ---------------------------------------------
        # Update norms
        # ---------------------------------------------

        update_norms = {

            client_id: torch.linalg.vector_norm(
                delta
            ).item()

            for client_id, delta in client_deltas.items()

        }

        median_norm = float(
            np.median(list(update_norms.values()))
        )

        # ---------------------------------------------
        # Weighted aggregate update direction
        # ---------------------------------------------

        total_samples = sum(
            clients[cid]["size"]
            for cid in clients
        )

        weighted_mean_delta = torch.zeros_like(
            next(iter(client_deltas.values()))
        )

        for client_id, delta in client_deltas.items():

            weight = (
                clients[client_id]["size"]
                / total_samples
            )

            weighted_mean_delta += delta * weight

        # ---------------------------------------------
        # Per-client diagnostics
        # ---------------------------------------------

        for client_id, delta in client_deltas.items():

            other_clients = [
                cid for cid in client_deltas
                if cid != client_id
            ]

            pairwise_similarities = [

                cosine_similarity(
                    delta,
                    client_deltas[other_id]
                )

                for other_id in other_clients

            ]

            other_total_samples = sum(
                clients[cid]["size"]
                for cid in other_clients
            )

            other_mean_delta = torch.zeros_like(delta)

            for other_id in other_clients:

                weight = (
                    clients[other_id]["size"]
                    / other_total_samples
                )

                other_mean_delta += (
                    client_deltas[other_id] * weight
                )

            leave_one_out_cosine = cosine_similarity(
                delta,
                other_mean_delta
            )

            aggregate_cosine = cosine_similarity(
                delta,
                weighted_mean_delta
            )

            relative_norm = (
                update_norms[client_id] / median_norm
                if median_norm > 0 else 0.0
            )

            diagnostic_records.append({

                "partition_seed": partition_seed,
                "scenario": scenario,
                "round": round_number,
                "client_id": client_id,

                "sample_count": clients[client_id]["size"],

                "update_l2_norm": update_norms[client_id],
                "relative_update_norm": relative_norm,

                "mean_pairwise_cosine": float(
                    np.mean(pairwise_similarities)
                ),

                "leave_one_out_cosine": leave_one_out_cosine,
                "aggregate_cosine": aggregate_cosine,

                "is_malicious": clients[client_id]["is_malicious"]

            })

        # ---------------------------------------------
        # Aggregate all updates
        # ---------------------------------------------

        aggregated_state = aggregate_models(
            client_updates,
            clients
        )

        global_model.load_state_dict(
            aggregated_state
        )

        global_update_norm = torch.linalg.vector_norm(
            flatten_state_difference(
                aggregated_state,
                global_state
            )
        ).item()

        training_history.append({

            "partition_seed": partition_seed,
            "scenario": scenario,
            "round": round_number,
            "global_update_norm": global_update_norm,
            "clients_participated": NUM_CLIENTS

        })

        print(
            f"Round {round_number:02d}/{NUM_ROUNDS} "
            f"completed | "
            f"Global update norm: {global_update_norm:.4f}"
        )

    training_time = time.time() - start_time

    # =====================================================
    # 10. SAVE RESULTS
    # =====================================================

    output_dir = (
        RESULT_DIR /
        f"seed_{partition_seed}" /
        scenario
    )

    model_output_dir = (
        MODEL_DIR /
        f"seed_{partition_seed}" /
        scenario
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    diagnostics_df = pd.DataFrame(
        diagnostic_records
    )

    history_df = pd.DataFrame(
        training_history
    )

    diagnostics_df.to_csv(
        output_dir / "update_diagnostics.csv",
        index=False
    )

    history_df.to_csv(
        output_dir / "training_history.csv",
        index=False
    )

    torch.save(
        global_model.state_dict(),
        model_output_dir / "ids_model.pth"
    )

    summary = diagnostics_df.groupby(
        ["client_id", "is_malicious"]
    ).agg({

        "update_l2_norm": ["mean", "std"],
        "relative_update_norm": ["mean", "std"],
        "mean_pairwise_cosine": ["mean", "std"],
        "leave_one_out_cosine": ["mean", "std"],
        "aggregate_cosine": ["mean", "std"]

    })

    summary.to_csv(
        output_dir / "client_summary.csv"
    )

    config = {

        "partition_seed": partition_seed,
        "training_seed": TRAINING_SEED,
        "scenario": scenario,

        "dataset": "UNSW-NB15",

        "clients": NUM_CLIENTS,
        "communication_rounds": NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,

        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,

        "dirichlet_alpha": DIRICHLET_ALPHA,

        "malicious_client_id": (
            MALICIOUS_CLIENT_ID if is_poisoned else None
        ),

        "attack": (
            "Full binary label flipping"
            if is_poisoned else "None"
        ),

        "updates_rejected": 0,
        "device": str(DEVICE),
        "training_time_seconds": training_time

    }

    with open(
        output_dir / "experiment_config.json",
        "w"
    ) as file:

        json.dump(config, file, indent=4)

    print(
        f"\nCompleted {scenario} experiment "
        f"for seed {partition_seed}."
    )

    print(
        f"Training time: {training_time:.2f} seconds"
    )

    return diagnostics_df, history_df


# =========================================================
# 11. MAIN EXPERIMENT RUNNER
# =========================================================

def main():

    print("Loading UNSW-NB15 training data...")

    train_data = np.load(
        DATA_DIR / "train.npz"
    )

    X = train_data["X"]
    y = train_data["y"]
    attack_cat = train_data["attack_cat"]

    class_counts = np.bincount(
        y,
        minlength=2
    )

    class_weights = torch.tensor(
        len(y) / (2.0 * class_counts),
        dtype=torch.float32
    )

    print(f"Training records: {len(X)}")
    print(f"Feature count: {X.shape[1]}")

    print("\nClass weights:")
    print(class_weights)

    all_diagnostics = []
    all_histories = []

    total_start_time = time.time()

    for partition_seed in PARTITION_SEEDS:

        print("\n" + "#" * 70)
        print(f"GENERATING PARTITION: SEED {partition_seed}")
        print("#" * 70)

        clients = generate_partition(
            X,
            y,
            attack_cat,
            partition_seed
        )

        for scenario in ["clean", "poisoned"]:

            diagnostics, history = run_experiment(
                partition_seed,
                scenario,
                clients,
                class_weights
            )

            all_diagnostics.append(diagnostics)
            all_histories.append(history)

    # =====================================================
    # 12. CONSOLIDATE ALL EXPERIMENTS
    # =====================================================

    diagnostics_df = pd.concat(
        all_diagnostics,
        ignore_index=True
    )

    history_df = pd.concat(
        all_histories,
        ignore_index=True
    )

    diagnostics_df.to_csv(
        RESULT_DIR / "all_client_diagnostics.csv",
        index=False
    )

    history_df.to_csv(
        RESULT_DIR / "all_training_histories.csv",
        index=False
    )

    # First calculate one mean per client per seed.
    # Then compare those seed-level means.
    # This avoids treating communication rounds as
    # independent experimental replications.

    seed_level_summary = diagnostics_df.groupby(
        [
            "partition_seed",
            "scenario",
            "client_id",
            "is_malicious"
        ]
    ).agg({

        "update_l2_norm": "mean",
        "relative_update_norm": "mean",
        "mean_pairwise_cosine": "mean",
        "leave_one_out_cosine": "mean",
        "aggregate_cosine": "mean"

    }).reset_index()

    seed_level_summary.to_csv(
        RESULT_DIR / "client_metrics_by_seed.csv",
        index=False
    )

    overall_summary = seed_level_summary.groupby(
        [
            "scenario",
            "client_id",
            "is_malicious"
        ]
    ).agg({

        "update_l2_norm": ["mean", "std"],
        "relative_update_norm": ["mean", "std"],
        "mean_pairwise_cosine": ["mean", "std"],
        "leave_one_out_cosine": ["mean", "std"],
        "aggregate_cosine": ["mean", "std"]

    })

    overall_summary.to_csv(
        RESULT_DIR / "overall_client_summary.csv"
    )

    total_time = time.time() - total_start_time

    final_config = {

        "experiment": "Multi-seed Federated Poisoning Diagnostics",

        "dataset": "UNSW-NB15",

        "partition_seeds": PARTITION_SEEDS,
        "training_seed": TRAINING_SEED,

        "total_partition_seeds": len(PARTITION_SEEDS),
        "scenarios_per_seed": 2,
        "total_experimental_runs": len(PARTITION_SEEDS) * 2,

        "total_clients": NUM_CLIENTS,
        "communication_rounds": NUM_ROUNDS,

        "local_epochs": LOCAL_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,

        "dirichlet_alpha": DIRICHLET_ALPHA,

        "malicious_client_id": MALICIOUS_CLIENT_ID,

        "total_training_time_seconds": total_time

    }

    with open(
        RESULT_DIR / "multiseed_experiment_config.json",
        "w"
    ) as file:

        json.dump(
            final_config,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("MULTI-SEED EXPERIMENTS COMPLETED")
    print("=" * 70)

    print(f"Partition seeds: {PARTITION_SEEDS}")

    print("Total runs: 10")

    print(
        f"Total diagnostic records: {len(diagnostics_df)}"
    )

    print(
        f"Total training time: {total_time:.2f} seconds"
    )

    print("\nOverall client summary:")

    print(overall_summary.round(4))

    print("\nResults saved in:")

    print(RESULT_DIR)


if __name__ == "__main__":

    main()