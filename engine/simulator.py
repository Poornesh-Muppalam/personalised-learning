"""A simulated learner with hidden TRUE mastery, used to evaluate strategies.

The learner is the 'ground truth' world. Strategies never see true mastery;
they only act on the MasteryTracker's estimate. We use the simulator to measure
which strategy actually moves true mastery fastest.
"""
from __future__ import annotations

import numpy as np

from engine.constants import DIFFICULTY_LEVEL


def sigmoid(x: float) -> float:
    """Standard logistic function."""
    return 1.0 / (1.0 + np.exp(-x))


class SimulatedLearner:
    """A learner whose hidden per-topic skill rises as they practise.

    - p(correct) = clip(sigmoid(8 * (true_mastery - difficulty_level)), .05, .95)
    - After every attempt on a topic, true mastery rises most when the question
      sits slightly above the learner's current level (the sweet spot).
    """

    def __init__(
        self,
        true_mastery: dict[str, float],
        lr: float = 0.15,
        mastery_threshold: float = 0.8,
        seed: int | None = None,
    ) -> None:
        self.true_mastery = dict(true_mastery)
        self.lr = lr
        self.mastery_threshold = mastery_threshold
        self._rng = np.random.default_rng(seed)

    @classmethod
    def random(
        cls,
        topics: list[str],
        low: float = 0.1,
        high: float = 0.7,
        seed: int | None = None,
        **kwargs,
    ) -> "SimulatedLearner":
        """Draw a learner with per-topic true mastery uniform in [low, high]."""
        rng = np.random.default_rng(seed)
        true = {t: float(rng.uniform(low, high)) for t in topics}
        # Derive a seed for answer-sampling so it is independent but reproducible.
        answer_seed = int(rng.integers(0, 2**31 - 1))
        return cls(true, seed=answer_seed, **kwargs)

    def p_correct(self, topic: str, difficulty: str) -> float:
        """Probability this learner answers a (topic, difficulty) correctly."""
        m = self.true_mastery[topic]
        d = DIFFICULTY_LEVEL[difficulty]
        p = sigmoid(8.0 * (m - d))
        return float(np.clip(p, 0.05, 0.95))

    def answer(self, topic: str, difficulty: str) -> bool:
        """Simulate answering one question: sample correctness, then learn."""
        p = self.p_correct(topic, difficulty)
        correct = bool(self._rng.random() < p)
        self._learn(topic, difficulty)
        return correct

    def _learn(self, topic: str, difficulty: str) -> None:
        """Nudge true mastery up; biggest gain just above current level."""
        m = self.true_mastery[topic]
        d = DIFFICULTY_LEVEL[difficulty]
        gain = self.lr * (1.0 - m) * np.exp(-((d - m - 0.1) ** 2) / 0.05)
        self.true_mastery[topic] = float(min(1.0, m + gain))

    def is_mastered(self) -> bool:
        """True once every topic's true mastery reaches the threshold."""
        return all(m >= self.mastery_threshold for m in self.true_mastery.values())
