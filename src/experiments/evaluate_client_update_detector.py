"""
Evaluate the temporal client-update anomaly detector.

Input:
    results/multiseed/all_client_diagnostics.csv

Method:
    Leave-one-partition-seed-out evaluation.
    For each held-out partition seed, calibrate the cosine threshold using
    clean client-level mean cosine scores from the other four seeds.
    Evaluate the held-out seed's clean and poisoned clients.

The malicious label is used only for evaluation, never for calibration or
the detector decision.
"""

import json
from pathlib import Path
import sys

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
sys.path.insert(0, str(PROJECT_ROOT / "src" / "security"))

from client_update_detector import ClientUpdateDetector


INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "multiseed"
    / "all_client_diagnostics.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "update_detector"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COSINE_QUANTILE = 0.05
MIN_OBSERVATIONS = 5

REQUIRED_COLUMNS = {
    "partition_seed",
    "scenario",
    "round",
    "client_id",
    "relative_update_norm",
    "leave_one_out_cosine",
    "is_malicious",
}


def calculate_metrics(results: pd.DataFrame) -> dict:
    y_true = results["is_malicious"].astype(bool).astype(int)
    y_pred = results["final_alert"].astype(bool).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "observations": int(len(results)),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Run the multi-seed experiment first."
        )

    data = pd.read_csv(INPUT_FILE)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")

    if data[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Required diagnostic columns contain missing values.")

    data["scenario"] = data["scenario"].astype(str).str.lower()
    if not set(data["scenario"].unique()).issubset({"clean", "poisoned"}):
        raise ValueError("Scenario column must contain only clean/poisoned.")

    # One row per client per partition/scenario, using all 20 rounds.
    client_means = (
        data.groupby(
            ["partition_seed", "scenario", "client_id", "is_malicious"],
            as_index=False,
        )
        .agg(
            mean_leave_one_out_cosine=("leave_one_out_cosine", "mean"),
            mean_relative_update_norm=("relative_update_norm", "mean"),
            round_count=("round", "nunique"),
        )
    )

    if not (client_means["round_count"] == data["round"].nunique()).all():
        raise ValueError(
            "At least one client/scenario/seed does not contain the same "
            "number of communication rounds."
        )

    seeds = sorted(data["partition_seed"].unique())
    if len(seeds) < 2:
        raise ValueError("At least two partition seeds are required.")

    evaluation_rows = []

    for held_out_seed in seeds:
        calibration = client_means[
            (client_means["partition_seed"] != held_out_seed)
            & (client_means["scenario"] == "clean")
        ]

        if calibration.empty:
            raise ValueError("No clean calibration observations available.")

        threshold = float(
            calibration["mean_leave_one_out_cosine"].quantile(
                COSINE_QUANTILE
            )
        )

        held_out = data[data["partition_seed"] == held_out_seed].copy()

        for (scenario, client_id), group in held_out.groupby(
            ["scenario", "client_id"]
        ):
            detector = ClientUpdateDetector(
                threshold=threshold,
                min_observations=MIN_OBSERVATIONS,
            )

            group = group.sort_values("round")
            round_assessments = []

            for row in group.itertuples(index=False):
                assessment = detector.observe(
                    client_id=str(client_id),
                    round_number=int(row.round),
                    leave_one_out_cosine=float(row.leave_one_out_cosine),
                    relative_update_norm=float(row.relative_update_norm),
                )
                round_assessments.append(assessment)

            final_assessment = round_assessments[-1]
            first_alert_round = next(
                (
                    item["round_number"]
                    for item in round_assessments
                    if item["alert"]
                ),
                None,
            )

            # Ground-truth label is copied only after detector decisions.
            is_malicious = bool(group["is_malicious"].iloc[0])

            evaluation_rows.append(
                {
                    "partition_seed": int(held_out_seed),
                    "scenario": scenario,
                    "client_id": int(client_id),
                    "is_malicious": is_malicious,
                    "calibrated_threshold": threshold,
                    "mean_leave_one_out_cosine": float(
                        final_assessment["mean_leave_one_out_cosine"]
                    ),
                    "mean_relative_update_norm": float(
                        final_assessment["mean_relative_update_norm"]
                    ),
                    "final_alert": bool(final_assessment["alert"]),
                    "first_alert_round": first_alert_round,
                    "round_count": len(round_assessments),
                }
            )

    results = pd.DataFrame(evaluation_rows)
    results.to_csv(
        OUTPUT_DIR / "client_detection_results.csv", index=False
    )

    overall = calculate_metrics(results)
    overall.update(
        {
            "evaluation": "leave-one-partition-seed-out",
            "partition_seeds": [int(seed) for seed in seeds],
            "cosine_calibration_quantile": COSINE_QUANTILE,
            "minimum_observations_before_alert": MIN_OBSERVATIONS,
            "thresholds_by_held_out_seed": {
                str(seed): float(
                    results.loc[
                        results["partition_seed"] == seed,
                        "calibrated_threshold",
                    ].iloc[0]
                )
                for seed in seeds
            },
            "note": (
                "Relative update norm is diagnostic only. Detection uses "
                "the cumulative mean leave-one-out cosine. This evaluation "
                "covers one label-flipping attack and five partition seeds."
            ),
        }
    )

    seed_metrics = []
    for seed, group in results.groupby("partition_seed"):
        metrics = calculate_metrics(group)
        metrics["held_out_partition_seed"] = int(seed)
        seed_metrics.append(metrics)

    pd.DataFrame(seed_metrics).to_csv(
        OUTPUT_DIR / "metrics_by_held_out_seed.csv", index=False
    )

    with open(OUTPUT_DIR / "overall_metrics.json", "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)

    print("\nClient update detector evaluation complete.")
    print(f"Input: {INPUT_FILE}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nOverall metrics:")
    for key, value in overall.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
