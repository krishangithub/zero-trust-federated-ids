"""
Round-wise robust anomaly scoring for federated client updates.

For each communication round:
  1. Find the median leave-one-out cosine across clients.
  2. Estimate dispersion using median absolute deviation (MAD).
  3. Score clients whose cosine is below the round median.
  4. Smooth scores over a rolling window.
  5. Raise an alert only after repeated threshold exceedances.

This is an experimental anomaly detector, not a proven Byzantine defence.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Deque, Optional
import math
import statistics


@dataclass
class RoundwiseMADDetector:
    threshold: float
    window_size: int = 5
    consecutive_windows: int = 3
    histories: Dict[str, Deque[float]] = None
    exceedance_counts: Dict[str, int] = None
    first_alert_rounds: Dict[str, Optional[int]] = None

    def __post_init__(self):
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.consecutive_windows < 1:
            raise ValueError("consecutive_windows must be >= 1")
        self.histories = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self.exceedance_counts = defaultdict(int)
        self.first_alert_rounds = defaultdict(lambda: None)

    @staticmethod
    def score_round(cosines: dict) -> dict:
        """
        Return robust low-cosine anomaly scores for one round.

        cosines: {client_id: leave_one_out_cosine}
        Higher scores mean greater directional disagreement relative to
        the other clients in the same round.
        """
        if len(cosines) < 3:
            raise ValueError(
                "At least three clients are required for round-wise MAD scoring."
            )

        values = [float(v) for v in cosines.values()]
        centre = statistics.median(values)
        abs_deviations = [abs(v - centre) for v in values]
        mad = statistics.median(abs_deviations)

        # MAD can be zero with a small client population. Fall back to
        # scaled median absolute deviation around the mean; if still zero,
        # use a small numerical floor. The fallback is logged by the caller.
        scale = 1.4826 * mad
        used_fallback = False
        if scale < 1e-8:
            mean_value = statistics.mean(values)
            mean_abs_dev = statistics.mean(
                abs(v - mean_value) for v in values
            )
            scale = 1.4826 * mean_abs_dev
            used_fallback = True
        if scale < 1e-8:
            scale = 1e-8
            used_fallback = True

        scores = {
            str(client_id): max(0.0, (centre - float(value)) / scale)
            for client_id, value in cosines.items()
        }
        return {
            "scores": scores,
            "round_median": centre,
            "mad": mad,
            "scale": scale,
            "used_fallback": used_fallback,
        }

    def observe(self, client_id: str, round_number: int, round_score: float):
        key = str(client_id)
        history = self.histories[key]
        history.append(float(round_score))

        rolling_score = (
            sum(history) / len(history)
            if len(history) == self.window_size
            else None
        )

        if rolling_score is not None and rolling_score > self.threshold:
            self.exceedance_counts[key] += 1
        else:
            self.exceedance_counts[key] = 0

        alert = self.exceedance_counts[key] >= self.consecutive_windows
        if alert and self.first_alert_rounds[key] is None:
            self.first_alert_rounds[key] = int(round_number)

        return {
            "client_id": key,
            "round_number": int(round_number),
            "round_anomaly_score": float(round_score),
            "rolling_score": rolling_score,
            "consecutive_exceedances": self.exceedance_counts[key],
            "alert": bool(alert),
            "first_alert_round": self.first_alert_rounds[key],
        }
