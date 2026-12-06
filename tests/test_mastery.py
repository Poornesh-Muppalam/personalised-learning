"""Tests for the Beta mastery tracker (engine/mastery.py)."""
from __future__ import annotations

import pytest

from engine.mastery import MasteryTracker

TOPICS = ["loops", "functions"]


def test_starts_uniform():
    """Beta(1, 1) has mean 0.5."""
    t = MasteryTracker(TOPICS)
    assert t.estimate("loops") == 0.5


def test_correct_hard_beats_correct_easy():
    """A correct HARD answer raises mastery more than a correct EASY one."""
    easy = MasteryTracker(TOPICS)
    easy.update("loops", "easy", True)
    hard = MasteryTracker(TOPICS)
    hard.update("loops", "hard", True)
    assert hard.estimate("loops") > easy.estimate("loops")


def test_wrong_easy_is_strong_negative():
    """A wrong EASY answer is stronger negative evidence than a wrong HARD one."""
    wrong_easy = MasteryTracker(TOPICS)
    wrong_easy.update("loops", "easy", False)
    wrong_hard = MasteryTracker(TOPICS)
    wrong_hard.update("loops", "hard", False)
    assert wrong_easy.estimate("loops") < wrong_hard.estimate("loops")


def test_update_increments_match_weights():
    t = MasteryTracker(TOPICS)
    t.update("loops", "medium", True)  # correct: alpha += 1.0
    assert t.alpha["loops"] == 2.0
    t.update("loops", "easy", False)  # wrong: beta += (2 - 0.5)
    assert t.beta["loops"] == 2.5


def test_uncertainty_shrinks_with_evidence():
    t = MasteryTracker(TOPICS)
    start = t.uncertainty("loops")
    for _ in range(10):
        t.update("loops", "medium", True)
    assert t.uncertainty("loops") < start


def test_percentile_band_ordered_and_bounded():
    t = MasteryTracker(TOPICS, seed=1)
    lo, hi = t.percentile_band("loops")
    assert 0.0 <= lo < hi <= 1.0


def test_estimates_covers_all_topics():
    t = MasteryTracker(TOPICS)
    assert set(t.estimates()) == set(TOPICS)


def test_empty_topics_raises():
    with pytest.raises(ValueError):
        MasteryTracker([])
