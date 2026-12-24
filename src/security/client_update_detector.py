"""
Temporal client-update anomaly detector.

The detector uses the running mean of leave-one-out cosine similarity.
Relative update norm is recorded as a diagnostic only; it is not part of
the rejection decision.

This is an experimental detector, not a proven Byzantine defence.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ClientUpdateObservation:
    round_number: int
    leave_one_out_cosine: float
    relative_update_norm: float


@dataclass
class ClientUpdateDetector:
    threshold: float
    min_observations: int = 5
    history: Dict[str, List[ClientUpdateObservation]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def observe(
        self,
        client_id: str,
        round_number: int,
        leave_one_out_cosine: float,
        relative_update_norm: float,
    ) -> dict:
        """
        Record one update diagnostic and return the current anomaly assessment.

        The score is the cumulative mean cosine over observations received so
        far. An alert is possible only after min_observations have been seen.
        """
        key = str(client_id)
        self.history[key].append(
            ClientUpdateObservation(
                round_number=int(round_number),
                leave_one_out_cosine=float(leave_one_out_cosine),
                relative_update_norm=float(relative_update_norm),
            )
        )

        observations = self.history[key]
        mean_cosine = sum(
            item.leave_one_out_cosine for item in observations
        ) / len(observations)

        alert = (
            len(observations) >= self.min_observations
            and mean_cosine < self.threshold
        )

        return {
            "client_id": key,
            "round_number": int(round_number),
            "observations_seen": len(observations),
            "mean_leave_one_out_cosine": mean_cosine,
            "mean_relative_update_norm": sum(
                item.relative_update_norm for item in observations
            ) / len(observations),
            "threshold": self.threshold,
            "alert": bool(alert),
        }

    def reset(self, client_id: Optional[str] = None) -> None:
        """Reset one client's history, or all histories when client_id is None."""
        if client_id is None:
            self.history.clear()
        else:
            self.history.pop(str(client_id), None)
