"""Tests for the three strategies (engine/strategies.py)."""
from __future__ import annotations

import numpy as np
import pytest

from engine.constants import DIFFICULTIES
from engine.mastery import MasteryTracker
from engine.strategies import BanditStrategy, RandomStrategy, WeakestTopicStrategy

TOPICS = ["loops", "functions", "lists", "strings", "conditionals"]


def make_state() -> MasteryTracker:
    return MasteryTracker(TOPICS)


def assert_valid_action(action) -> None:
    topic, difficulty, reason = action
    assert topic in TOPICS
    assert difficulty in DIFFICULTIES
    assert isinstance(reason, str) and reason


def test_random_interface_and_reproducible():
    a1 = RandomStrategy(seed=1).select(make_state())
    a2 = RandomStrategy(seed=1).select(make_state())
    assert_valid_action(a1)
    assert a1[:2] == a2[:2]


def test_weakest_picks_weakest_topic():
    state = make_state()
    for _ in range(5):
        state.update("functions", "easy", False)  # drive functions down
    for t in TOPICS:
        if t != "functions":
            state.update(t, "hard", True)  # and the rest up
    topic, difficulty, reason = WeakestTopicStrategy().select(state)
    assert topic == "functions"
    assert_valid_action((topic, difficulty, reason))


def test_weakest_difficulty_follows_estimate():
    state = make_state()  # all estimates at the 0.5 prior -> medium
    _, difficulty, _ = WeakestTopicStrategy().select(state)
    assert difficulty == "medium"


def test_bandit_runs_updates_and_returns_reason():
    state = make_state()
    bandit = BanditStrategy(seed=0)
    action = bandit.select(state)
    assert_valid_action(action)
    a_before = bandit.A.copy()
    bandit.update(state, action[:2], reward=0.1)
    assert not np.allclose(bandit.A, a_before)  # posterior actually changed


def test_bandit_update_before_select_raises():
    bandit = BanditStrategy(seed=0)
    with pytest.raises(RuntimeError):
        bandit.update(make_state(), ("loops", "easy"), 0.1)


def test_bandit_reproducible_with_seed():
    a1 = BanditStrategy(seed=5).select(make_state())
    a2 = BanditStrategy(seed=5).select(make_state())
    assert a1[:2] == a2[:2]
