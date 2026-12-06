"""Run one simulated learner end-to-end with a chosen strategy (Phase 2 demo).

Usage:
    python scripts/run_one_learner.py [strategy] [seed]
    strategy in {random, weakest_topic, bandit}  (default: bandit)

This is the integration glue that Phase 3's evaluation will build on. The key
line is the reward: new estimated mastery minus old estimated mastery.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.mastery import MasteryTracker  # noqa: E402
from engine.simulator import SimulatedLearner  # noqa: E402
from engine.strategies import (  # noqa: E402
    BanditStrategy,
    RandomStrategy,
    WeakestTopicStrategy,
)

STRATEGIES = {
    "random": RandomStrategy,
    "weakest_topic": WeakestTopicStrategy,
    "bandit": BanditStrategy,
}


def load_topics() -> list[str]:
    """Topics are data, read from questions.json (first-seen order)."""
    data = json.loads((ROOT / "data" / "questions.json").read_text())
    seen: list[str] = []
    for q in data:
        if q["topic"] not in seen:
            seen.append(q["topic"])
    return seen


def run_session(strategy, learner, tracker, max_questions: int = 150):
    """Drive one learner until mastered or out of questions."""
    history = []
    for step in range(1, max_questions + 1):
        topic, difficulty, reason = strategy.select(tracker)
        before = tracker.estimate(topic)
        correct = learner.answer(topic, difficulty)
        tracker.update(topic, difficulty, correct)
        reward = tracker.estimate(topic) - before  # mastery gain, not correctness
        strategy.update(tracker, (topic, difficulty), reward)
        history.append((step, topic, difficulty, correct, reason))
        if learner.is_mastered():
            return step, history
    return max_questions, history


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "bandit"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    if name not in STRATEGIES:
        raise SystemExit(f"unknown strategy {name!r}; choose from {list(STRATEGIES)}")

    topics = load_topics()
    learner = SimulatedLearner.random(topics, seed=seed)
    tracker = MasteryTracker(topics)
    strategy = STRATEGIES[name](seed=seed)

    print(f"Strategy: {name}   seed: {seed}")
    print("Hidden true mastery:", {t: round(v, 2) for t, v in learner.true_mastery.items()})

    questions_used, history = run_session(strategy, learner, tracker)

    print("\nFirst 8 picks:")
    for step, topic, difficulty, correct, reason in history[:8]:
        mark = "OK " if correct else "x  "
        print(f"  {step:>3} {mark} {reason}")

    print(f"\nFinished after {questions_used} questions. Mastered: {learner.is_mastered()}")
    print("Final estimate:", {t: round(tracker.estimate(t), 2) for t in topics})
    print("Final true:    ", {t: round(v, 2) for t, v in learner.true_mastery.items()})


if __name__ == "__main__":
    main()
