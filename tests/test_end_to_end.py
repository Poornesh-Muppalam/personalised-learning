"""End-to-end: each strategy can drive one learner to a terminating session."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.mastery import MasteryTracker
from engine.simulator import SimulatedLearner
from engine.strategies import BanditStrategy, RandomStrategy, WeakestTopicStrategy

ROOT = Path(__file__).resolve().parent.parent


def load_topics() -> list[str]:
    data = json.loads((ROOT / "data" / "questions.json").read_text())
    seen: list[str] = []
    for q in data:
        if q["topic"] not in seen:
            seen.append(q["topic"])
    return seen


def run_session(strategy, learner, tracker, max_questions: int = 150) -> int:
    for step in range(1, max_questions + 1):
        topic, difficulty, _ = strategy.select(tracker)
        before = tracker.estimate(topic)
        correct = learner.answer(topic, difficulty)
        tracker.update(topic, difficulty, correct)
        reward = tracker.estimate(topic) - before
        strategy.update(tracker, (topic, difficulty), reward)
        if learner.is_mastered():
            return step
    return max_questions


@pytest.mark.parametrize(
    "strategy_cls", [RandomStrategy, WeakestTopicStrategy, BanditStrategy]
)
def test_session_runs_and_moves_estimates(strategy_cls):
    topics = load_topics()
    learner = SimulatedLearner.random(topics, seed=1)
    tracker = MasteryTracker(topics)
    strategy = strategy_cls(seed=1)

    steps = run_session(strategy, learner, tracker)

    assert 1 <= steps <= 150
    # at least one topic's estimate moved off the 0.5 prior
    assert any(abs(tracker.estimate(t) - 0.5) > 1e-9 for t in topics)
