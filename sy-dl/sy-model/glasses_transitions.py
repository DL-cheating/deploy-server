"""Confirm a person's glasses state from timestamped wearing scores."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class GlassesChange:
    previous: int
    current: int
    confirmed_at: float
    evidence_times: tuple[float, ...]


class GlassesState:
    """Keep the last confirmed state while the available observations are inconclusive."""

    def __init__(self, *, removal_max_score=.20, initial_state=None):
        if not 0 <= removal_max_score <= .50:
            raise ValueError("The removal threshold must be between 0 and .50.")
        self.state = initial_state
        self.removal_max_score = removal_max_score
        self.pending_state = None
        self.pending_times = []

    def update(self, time_sec, wearing_score):
        """Process a one-second sample and return a switch after three matching observations."""
        if self.pending_times and time_sec - self.pending_times[0] > 3:
            self.pending_state = None
            self.pending_times.clear()
        if wearing_score is None or not isfinite(wearing_score):
            return None

        observed = int(wearing_score >= .50)
        if self.state == 1 and observed == 0 and wearing_score > self.removal_max_score:
            # Weak non-wearing evidence often occurs when the frames or eyes are obscured.
            return None
        if observed == self.state:
            self.pending_state = None
            self.pending_times.clear()
            return None

        if observed != self.pending_state:
            self.pending_state = observed
            self.pending_times = [time_sec]
        else:
            self.pending_times.append(time_sec)
        if len(self.pending_times) < 3:
            return None

        previous = self.state
        self.state = observed
        evidence_times = tuple(self.pending_times)
        self.pending_state = None
        self.pending_times.clear()
        if previous is None:
            return None
        return GlassesChange(previous, observed, time_sec, evidence_times)
