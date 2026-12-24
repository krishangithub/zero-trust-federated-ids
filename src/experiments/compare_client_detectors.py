"""
Compare four client-update anomaly detection strategies.

Strategies:
  1. cosine_only:
       Flag a client when its mean leave-one-out cosine anomaly exceeds
       the 95th percentile of clean calibration clients.
  2. update_norm_only:
       Flag a client when its absolute log-relative-norm deviation from the
       clean calibration median exceeds the 95th percentile of clean clients.
  3. temporal_cosine:
       Count the fraction of rounds in which cosine is below the clean
       calibration 5th-percentile round-level cosine. Flag using the
       95th-percentile clean client fraction.
  4. combined_cosine_norm:
       Convert cosine and norm anomalies to empirical percentile scores
       using clean calibration clients. Use their maximum as the combined
       score and calibrate its threshold at the 95th percentile of clean
       calibration clients. This is an OR-like combination: either signal
       can contribute a strong anomaly score.

All thresholds are calibrated only from clean clients in the other four
partition seeds. The held-out seed is never used for calibration.

Ground-truth malicious labels are used only for final evaluation.

This is an exploratory comparison on one label-flipping attack and five
partition seeds. It does not establish general Byzantine robustness.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "results" / "multiseed" / "all_client_diagnostics.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "detector_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATION_QUANTILE = 0.95
COSINE_ROUND_QUANTILE = 0.05
EPSILON = 1e-12

REQUIRED_COLUMNS = {
    "partition_seed",
    "scenario",
    "round",
    "client_id",
    "leave_one_out_cosine",
    "relative_update_norm",
    "is_malicious",
}


def client_level_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create one independent evaluation row per seed/scenario/client."""
    rows = []

    for (seed, scenario, client_id), group in data.groupby(
        ["partition_seed", "scenario", "client_id"], sort=True
    ):
        group = group.sort_values("round")
        cosine = group["leave_one_out_cosine"].astype(float)
        norm = group["relative_update_norm"].astype(float)

        rows.append({
            "partition_seed": int(seed),
            "scenario": str(scenario),
            "client_id": int(client_id),
            "is_malicious": bool(group["is_malicious"].iloc[0]),
            "round_count": int(group["round"].nunique()),
            "mean_cosine": float(cosine.mean()),
            "cosine_anomaly": float(-cosine.mean()),
            "mean_relative_norm": float(norm.mean()),
            "log_mean_relative_norm": float(np.log(norm.mean() + EPSILON)),
            "cosine_below_round_median_fraction": float(
                (
                    cosine
                    < group.groupby("round")["leave_one_out_cosine"]
                    .transform("median")
                ).mean()
            ),
        })

    return pd.DataFrame(rows)


def empirical_upper_percentile(value, calibration_values):
    """Empirical upper-tail percentile; ties receive a conservative rank."""
    values = np.asarray(calibration_values, dtype=float)
    return float(np.mean(values <= float(value)))


def evaluate_one_held_out_seed(features, raw, held_out_seed):
    calibration = features[
        (features["partition_seed"] != held_out_seed)
        & (features["scenario"] == "clean")
    ].copy()

    test_features = features[
        features["partition_seed"] == held_out_seed
    ].copy()

    if calibration.empty or test_features.empty:
        raise ValueError(f"Missing calibration/test rows for seed {held_out_seed}")

    # 1. Cosine-only: high values of -mean cosine are anomalous.
    cosine_threshold = float(
        calibration["cosine_anomaly"].quantile(CALIBRATION_QUANTILE)
    )

    # 2. Norm-only: unusually small OR unusually large norm can be anomalous.
    norm_centre = float(calibration["log_mean_relative_norm"].median())
    calibration["norm_anomaly"] = (
        calibration["log_mean_relative_norm"] - norm_centre
    ).abs()
    test_features["norm_anomaly"] = (
        test_features["log_mean_relative_norm"] - norm_centre
    ).abs()
    norm_threshold = float(
        calibration["norm_anomaly"].quantile(CALIBRATION_QUANTILE)
    )

    # 3. Temporal cosine: threshold raw round-level cosine using clean
    # calibration rounds, then score each client by its low-cosine fraction.
    clean_raw = raw[
        (raw["partition_seed"] != held_out_seed)
        & (raw["scenario"] == "clean")
    ]
    low_cosine_cutoff = float(
        clean_raw["leave_one_out_cosine"].quantile(COSINE_ROUND_QUANTILE)
    )

    temporal_calibration = []
    temporal_test = []

    for _, row in calibration.iterrows():
        g = clean_raw[
            (clean_raw["partition_seed"] == row["partition_seed"])
            & (clean_raw["client_id"] == row["client_id"])
        ]
        temporal_calibration.append(
            float((g["leave_one_out_cosine"] < low_cosine_cutoff).mean())
        )

    held_raw = raw[raw["partition_seed"] == held_out_seed]
    for _, row in test_features.iterrows():
        g = held_raw[
            (held_raw["scenario"] == row["scenario"])
            & (held_raw["client_id"] == row["client_id"])
        ]
        temporal_test.append(
            float((g["leave_one_out_cosine"] < low_cosine_cutoff).mean())
        )

    calibration["temporal_anomaly"] = temporal_calibration
    test_features["temporal_anomaly"] = temporal_test
    temporal_threshold = float(
        calibration["temporal_anomaly"].quantile(CALIBRATION_QUANTILE)
    )

    # 4. Combined: max of clean-calibrated empirical upper-tail percentiles.
    # This makes the combination OR-like, without hand-selecting weights.
    calibration_cosine_percentiles = [
        empirical_upper_percentile(v, calibration["cosine_anomaly"])
        for v in calibration["cosine_anomaly"]
    ]
    calibration_norm_percentiles = [
        empirical_upper_percentile(v, calibration["norm_anomaly"])
        for v in calibration["norm_anomaly"]
    ]
    calibration["combined_score"] = np.maximum(
        calibration_cosine_percentiles,
        calibration_norm_percentiles,
    )

    test_cosine_percentiles = [
        empirical_upper_percentile(v, calibration["cosine_anomaly"])
        for v in test_features["cosine_anomaly"]
    ]
    test_norm_percentiles = [
        empirical_upper_percentile(v, calibration["norm_anomaly"])
        for v in test_features["norm_anomaly"]
    ]
    test_features["combined_score"] = np.maximum(
        test_cosine_percentiles,
        test_norm_percentiles,
    )
    combined_threshold = float(
        calibration["combined_score"].quantile(CALIBRATION_QUANTILE)
    )

    test_features["pred_cosine_only"] = (
        test_features["cosine_anomaly"] > cosine_threshold
    )
    test_features["pred_norm_only"] = (
        test_features["norm_anomaly"] > norm_threshold
    )
    test_features["pred_temporal_cosine"] = (
        test_features["temporal_anomaly"] > temporal_threshold
    )
    test_features["pred_combined_cosine_norm"] = (
        test_features["combined_score"] > combined_threshold
    )

    thresholds = {
        "held_out_seed": int(held_out_seed),
        "cosine_anomaly_threshold": cosine_threshold,
        "norm_anomaly_threshold": norm_threshold,
        "clean_round_cosine_5th_percentile": low_cosine_cutoff,
        "temporal_anomaly_threshold": temporal_threshold,
        "combined_score_threshold": combined_threshold,
        "calibration_clean_client_count": int(len(calibration)),
    }

    return test_features, thresholds


def metric_row(frame, strategy):
    y_true = frame["is_malicious"].astype(bool).astype(int)
    y_pred = frame[f"pred_{strategy}"].astype(bool).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "strategy": strategy,
        "observations": int(len(frame)),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input not found: {INPUT_FILE}. Run the multi-seed experiment first."
        )

    raw = pd.read_csv(INPUT_FILE)
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    if raw[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Required input columns contain missing values.")

    raw["scenario"] = raw["scenario"].astype(str).str.lower()
    if not set(raw["scenario"].unique()).issubset({"clean", "poisoned"}):
        raise ValueError("Scenario must contain only 'clean' and 'poisoned'.")

    # Verify each seed/scenario/client has one observation per round and
    # consistent ground-truth label.
    consistency = raw.groupby(
        ["partition_seed", "scenario", "client_id"]
    ).agg(
        unique_rounds=("round", "nunique"),
        label_values=("is_malicious", "nunique"),
    )
    if (consistency["label_values"] != 1).any():
        raise ValueError("Ground-truth label changes within a client run.")

    features = client_level_features(raw)
    seeds = sorted(features["partition_seed"].unique())
    if len(seeds) < 2:
        raise ValueError("At least two partition seeds are required.")

    all_results = []
    threshold_rows = []

    for seed in seeds:
        result, thresholds = evaluate_one_held_out_seed(features, raw, seed)
        all_results.append(result)
        threshold_rows.append(thresholds)

    predictions = pd.concat(all_results, ignore_index=True)
    predictions.to_csv(
        OUTPUT_DIR / "client_level_predictions.csv", index=False
    )
    pd.DataFrame(threshold_rows).to_csv(
        OUTPUT_DIR / "calibration_thresholds.csv", index=False
    )
    features.to_csv(
        OUTPUT_DIR / "client_level_features.csv", index=False
    )

    strategies = [
        "cosine_only",
        "norm_only",
        "temporal_cosine",
        "combined_cosine_norm",
    ]
    summary = pd.DataFrame(
        [metric_row(predictions, strategy) for strategy in strategies]
    )
    summary.to_csv(OUTPUT_DIR / "strategy_comparison.csv", index=False)

    # Per-seed metrics expose whether one partition dominates the aggregate.
    per_seed_rows = []
    for seed, group in predictions.groupby("partition_seed"):
        for strategy in strategies:
            row = metric_row(group, strategy)
            row["held_out_seed"] = int(seed)
            per_seed_rows.append(row)
    pd.DataFrame(per_seed_rows).to_csv(
        OUTPUT_DIR / "metrics_by_seed.csv", index=False
    )

    metadata = {
        "evaluation": "leave-one-partition-seed-out",
        "partition_seeds": [int(x) for x in seeds],
        "calibration_quantile": CALIBRATION_QUANTILE,
        "temporal_round_cosine_quantile": COSINE_ROUND_QUANTILE,
        "evaluation_unit": "one client per partition seed and scenario",
        "calibration_source": (
            "clean client observations from the other four partition seeds"
        ),
        "strategies": strategies,
        "caveats": [
            "Only one label-flipping attack was evaluated.",
            "Only five partition seeds were evaluated.",
            "Four clients provide a small population for round-wise comparisons.",
            "Thresholds are exploratory and require independent validation.",
            "Detection is not proof of malicious intent.",
            "No updates are rejected by this experiment.",
        ],
    }
    with open(OUTPUT_DIR / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nDetector comparison completed.")
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_DIR}")
    print("\nStrategy comparison:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
