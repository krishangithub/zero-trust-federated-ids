"""
Evaluate round-wise median/MAD client-update anomaly detection.

Input:
  results/multiseed/all_client_diagnostics.csv

Evaluation:
  Leave-one-partition-seed-out.
  Thresholds are calibrated using clean data from the other partition seeds.
  For each round, client cosine values are compared with that round's client
  median and MAD. Scores are smoothed over five rounds. An alert requires
  three consecutive rolling-window exceedances.

Ground-truth malicious labels are used only after predictions are generated.

Outputs:
  results/roundwise_mad_detector/round_level_scores.csv
  results/roundwise_mad_detector/client_detection_results.csv
  results/roundwise_mad_detector/metrics_by_held_out_seed.csv
  results/roundwise_mad_detector/overall_metrics.json
"""

import json
from pathlib import Path
import sys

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

from roundwise_mad_detector import RoundwiseMADDetector

INPUT_FILE = PROJECT_ROOT / "results" / "multiseed" / "all_client_diagnostics.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "roundwise_mad_detector"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 5
CONSECUTIVE_WINDOWS = 3
CALIBRATION_QUANTILE = 0.95

REQUIRED = {
    "partition_seed", "scenario", "round", "client_id",
    "leave_one_out_cosine", "relative_update_norm", "is_malicious",
}


def metrics(frame):
    y_true = frame["is_malicious"].astype(bool).astype(int)
    y_pred = frame["final_alert"].astype(bool).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "observations": int(len(frame)),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
    }


def make_round_scores(frame):
    rows = []
    for (seed, scenario, round_no), group in frame.groupby(
        ["partition_seed", "scenario", "round"], sort=True
    ):
        cosines = {
            str(row.client_id): float(row.leave_one_out_cosine)
            for row in group.itertuples(index=False)
        }
        result = RoundwiseMADDetector.score_round(cosines)
        for row in group.itertuples(index=False):
            cid = str(row.client_id)
            rows.append({
                "partition_seed": int(seed),
                "scenario": str(scenario),
                "round": int(round_no),
                "client_id": int(row.client_id),
                "round_median_cosine": result["round_median"],
                "round_mad": result["mad"],
                "scale": result["scale"],
                "mad_fallback_used": result["used_fallback"],
                "round_anomaly_score": result["scores"][cid],
                "relative_update_norm": float(row.relative_update_norm),
                # Ground truth retained for evaluation, not used in score.
                "is_malicious": bool(row.is_malicious),
            })
    return pd.DataFrame(rows)


def apply_temporal_detector(frame, threshold):
    output = []
    for (seed, scenario, client_id), group in frame.groupby(
        ["partition_seed", "scenario", "client_id"], sort=True
    ):
        detector = RoundwiseMADDetector(
            threshold=threshold,
            window_size=WINDOW_SIZE,
            consecutive_windows=CONSECUTIVE_WINDOWS,
        )
        group = group.sort_values("round")
        decisions = []
        for row in group.itertuples(index=False):
            decisions.append(
                detector.observe(
                    client_id=str(client_id),
                    round_number=int(row.round),
                    round_score=float(row.round_anomaly_score),
                )
            )

        final = decisions[-1]
        output.append({
            "partition_seed": int(seed),
            "scenario": str(scenario),
            "client_id": int(client_id),
            "is_malicious": bool(group["is_malicious"].iloc[0]),
            "threshold": float(threshold),
            "mean_round_anomaly_score": float(group["round_anomaly_score"].mean()),
            "mean_relative_update_norm": float(group["relative_update_norm"].mean()),
            "final_alert": bool(final["alert"]),
            "first_alert_round": final["first_alert_round"],
            "round_count": int(len(group)),
        })
    return pd.DataFrame(output)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input CSV: {INPUT_FILE}")

    raw = pd.read_csv(INPUT_FILE)
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if raw[list(REQUIRED)].isnull().any().any():
        raise ValueError("Required columns contain missing values.")

    raw["scenario"] = raw["scenario"].astype(str).str.lower()
    if not set(raw["scenario"].unique()).issubset({"clean", "poisoned"}):
        raise ValueError("Scenario values must be clean or poisoned.")

    round_scores = make_round_scores(raw)
    round_scores.to_csv(OUTPUT_DIR / "round_level_scores.csv", index=False)

    seeds = sorted(round_scores["partition_seed"].unique())
    if len(seeds) < 2:
        raise ValueError("At least two partition seeds are required.")

    all_predictions = []
    threshold_by_seed = {}

    for held_out in seeds:
        calibration = round_scores[
            (round_scores["partition_seed"] != held_out)
            & (round_scores["scenario"] == "clean")
        ]

        # Calibration unit is the client-level mean over rounds, not every
        # round as if rounds were independent experimental replications.
        calibration_client_scores = (
            calibration.groupby(
                ["partition_seed", "client_id"], as_index=False
            )["round_anomaly_score"].mean()
        )
        threshold = float(
            calibration_client_scores["round_anomaly_score"].quantile(
                CALIBRATION_QUANTILE
            )
        )
        threshold_by_seed[str(int(held_out))] = threshold

        held_out_data = round_scores[
            round_scores["partition_seed"] == held_out
        ]
        predictions = apply_temporal_detector(held_out_data, threshold)
        all_predictions.append(predictions)

    results = pd.concat(all_predictions, ignore_index=True)
    results.to_csv(OUTPUT_DIR / "client_detection_results.csv", index=False)

    overall = metrics(results)
    overall.update({
        "evaluation": "leave-one-partition-seed-out",
        "partition_seeds": [int(x) for x in seeds],
        "calibration_quantile": CALIBRATION_QUANTILE,
        "window_size_rounds": WINDOW_SIZE,
        "consecutive_exceedances_required": CONSECUTIVE_WINDOWS,
        "thresholds_by_held_out_seed": threshold_by_seed,
        "note": (
            "Round-wise median/MAD scores are temporally smoothed. Relative "
            "update norm is diagnostic only. One label-flipping attack and "
            "five partition seeds were evaluated; results do not establish "
            "general Byzantine robustness."
        ),
    })

    per_seed = []
    for seed, group in results.groupby("partition_seed"):
        item = metrics(group)
        item["held_out_partition_seed"] = int(seed)
        per_seed.append(item)
    pd.DataFrame(per_seed).to_csv(
        OUTPUT_DIR / "metrics_by_held_out_seed.csv", index=False
    )

    with open(OUTPUT_DIR / "overall_metrics.json", "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)

    print("\nRound-wise median/MAD detector evaluation complete.")
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_DIR}")
    print("\nOverall metrics:")
    for key, value in overall.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
