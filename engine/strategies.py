"""The three recommendation strategies, sharing one interface.

    select(state) -> (topic, difficulty, reason)
    update(state, action, reward) -> None

`state` is a MasteryTracker (the system's belief about the learner).
An `action` is a (topic, difficulty) pair = one of 5 x 3 = 15 arms.
`reward` is the gain in ESTIMATED mastery (computed by the session runner),
never raw correctness.
"""
from __future__ import annotations

import numpy as np

from engine.constants import DIFFICULTIES, DIFFICULTY_LEVEL
from engine.mastery import MasteryTracker


class Strategy:
    """Shared interface. Subclasses implement select(); update() is optional."""

    name = "base"
    learns = False  # True only for strategies worth warming up (the bandit)

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def select(self, state: MasteryTracker) -> tuple[str, str, str]:
        raise NotImplementedError

    def update(self, state: MasteryTracker, action, reward: float) -> None:
        """Strategies that do not learn ignore the reward."""
        return None

    def _arms(self, state: MasteryTracker) -> list[tuple[str, str]]:
        """All (topic, difficulty) pairs the recommender can pick from."""
        return [(t, d) for t in state.topics for d in DIFFICULTIES]


class RandomStrategy(Strategy):
    """Pick any arm uniformly at random. The baseline."""

    name = "random"

    def select(self, state: MasteryTracker) -> tuple[str, str, str]:
        topic = str(self._rng.choice(state.topics))
        difficulty = str(self._rng.choice(DIFFICULTIES))
        return topic, difficulty, f"Random pick: {difficulty} {topic}."


class WeakestTopicStrategy(Strategy):
    """Target the lowest-estimated topic; difficulty follows the estimate."""

    name = "weakest_topic"

    def select(self, state: MasteryTracker) -> tuple[str, str, str]:
        estimates = state.estimates()
        topic = min(state.topics, key=lambda t: estimates[t])
        est = estimates[topic]
        if est < 0.4:
            difficulty = "easy"
        elif est < 0.7:
            difficulty = "medium"
        else:
            difficulty = "hard"
        reason = (
            f"{topic.capitalize()} mastery is lowest ({est:.0%}), "
            f"so a {difficulty} {topic} question."
        )
        return topic, difficulty, reason


class BanditStrategy(Strategy):
    """Linear Thompson sampling over the 15 (topic, difficulty) arms.

    One shared Bayesian linear regression maps a context feature vector to the
    expected reward (mastery gain). Each step we Thompson-sample a weight vector,
    score every arm, and pick the highest. After the outcome we update the
    posterior with the observed reward on the selected arm's features.
    """

    name = "bandit"
    learns = True
    n_features = 6

    def __init__(
        self,
        prior_lambda: float = 1.0,
        exploration: float = 0.1,
        seed: int | None = None,
    ) -> None:
        super().__init__(seed)
        self.exploration = exploration
        # Bayesian linear regression sufficient statistics.
        self.A = prior_lambda * np.eye(self.n_features)  # precision matrix
        self.b = np.zeros(self.n_features)  # equals A @ theta_hat
        self._last_features: np.ndarray | None = None

    def features(self, state: MasteryTracker, topic: str, difficulty: str) -> np.ndarray:
        """Context vector for an arm: [1, est, est^2, d, d*est, uncertainty].

        Linear in difficulty d, so the learned policy is bimodal: easy to build up
        weak topics, hard to push toward mastery. (A d^2 term was tried to enable
        medium, but it diluted the policy toward random; see eval notes.)
        """
        est = state.estimate(topic)
        unc = state.uncertainty(topic)
        d = DIFFICULTY_LEVEL[difficulty]
        return np.array([1.0, est, est**2, d, d * est, unc])

    def _sample_theta(self) -> np.ndarray:
        """Thompson sample: draw weights from the posterior over rewards."""
        a_inv = np.linalg.inv(self.A)
        mean = a_inv @ self.b
        cov = (self.exploration**2) * a_inv
        return self._rng.multivariate_normal(mean, cov)

    def select(self, state: MasteryTracker) -> tuple[str, str, str]:
        theta = self._sample_theta()
        best_score = None
        best = None
        for topic, difficulty in self._arms(state):
            x = self.features(state, topic, difficulty)
            score = float(x @ theta)
            if best_score is None or score > best_score:
                best_score = score
                best = (topic, difficulty, x)

        topic, difficulty, x = best
        self._last_features = x  # remember context for the matching update()
        est = state.estimate(topic)
        reason = (
            f"Bandit expects the most mastery gain from a {difficulty} {topic} "
            f"question (current estimate {est:.0%})."
        )
        return topic, difficulty, reason

    def update(self, state: MasteryTracker, action, reward: float) -> None:
        """Bayesian linear-regression update on the last selected arm."""
        if self._last_features is None:
            raise RuntimeError("BanditStrategy.update called before select")
        x = self._last_features
        self.A += np.outer(x, x)
        self.b += reward * x
        self._last_features = None
