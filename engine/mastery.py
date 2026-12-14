"""Per-topic mastery estimate using a difficulty-weighted Beta distribution.

Each topic has a Beta(alpha, beta) belief, starting at Beta(1, 1) (uniform).
A correct answer adds the difficulty weight to alpha; a wrong answer adds
(2 - weight) to beta. So a correct HARD answer (w=1.5) is strong positive
evidence, while a wrong EASY answer (2 - 0.5 = 1.5) is strong negative evidence.
"""
from __future__ import annotations

import numpy as np

from engine.constants import DIFFICULTY_WEIGHT


class MasteryTracker:
    """Tracks a Beta(alpha, beta) mastery belief for each topic.

    This is the system's ESTIMATE of a learner. Strategies read it; they never
    see the simulator's hidden true mastery.
    """

    def __init__(self, topics: list[str], seed: int | None = None) -> None:
        if not topics:
            raise ValueError("topics must be a non-empty list")
        self.topics = list(topics)
        self.alpha = {t: 1.0 for t in self.topics}
        self.beta = {t: 1.0 for t in self.topics}
        self._rng = np.random.default_rng(seed)

    def update(self, topic: str, difficulty: str, correct: bool) -> None:
        """Update one topic's belief given a single answered question."""
        w = DIFFICULTY_WEIGHT[difficulty]
        if correct:
            self.alpha[topic] += w
        else:
            self.beta[topic] += 2.0 - w

    def estimate(self, topic: str) -> float:
        """Point estimate of mastery = mean of the Beta distribution."""
        a, b = self.alpha[topic], self.beta[topic]
        return a / (a + b)

    def variance(self, topic: str) -> float:
        """Variance of the Beta belief. Drives the bandit's info-gain reward."""
        a, b = self.alpha[topic], self.beta[topic]
        total = a + b
        return float((a * b) / (total**2 * (total + 1.0)))

    def uncertainty(self, topic: str) -> float:
        """Standard deviation of the Beta belief (shrinks as evidence grows)."""
        return float(np.sqrt(self.variance(topic)))

    def estimates(self) -> dict[str, float]:
        """Mastery estimate for every topic."""
        return {t: self.estimate(t) for t in self.topics}

    def percentile_band(
        self,
        topic: str,
        lo: float = 10.0,
        hi: float = 90.0,
        samples: int = 20000,
    ) -> tuple[float, float]:
        """Monte-Carlo (lo, hi) percentile band of the Beta belief.

        Uses numpy sampling (no scipy dependency), seeded via the tracker's rng
        so the band is reproducible. Intended for the dashboard's uncertainty bar.
        """
        a, b = self.alpha[topic], self.beta[topic]
        draws = self._rng.beta(a, b, size=samples)
        low, high = np.percentile(draws, [lo, hi])
        return float(low), float(high)
