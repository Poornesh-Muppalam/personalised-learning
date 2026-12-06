"""Tests for the simulated learner (engine/simulator.py)."""
from __future__ import annotations

from engine.simulator import SimulatedLearner, sigmoid

TOPICS = ["loops", "functions", "lists"]


def test_sigmoid_monotone():
    assert sigmoid(-10) < sigmoid(0) < sigmoid(10)


def test_p_correct_is_clipped():
    weak = SimulatedLearner({"loops": 0.0})
    assert weak.p_correct("loops", "hard") >= 0.05
    strong = SimulatedLearner({"loops": 1.0})
    assert strong.p_correct("loops", "easy") <= 0.95


def test_harder_question_lowers_p_correct():
    learner = SimulatedLearner({"loops": 0.5})
    assert learner.p_correct("loops", "easy") > learner.p_correct("loops", "hard")


def test_learning_increases_true_mastery():
    learner = SimulatedLearner({"loops": 0.3})
    before = learner.true_mastery["loops"]
    learner.answer("loops", "medium")
    assert before < learner.true_mastery["loops"] <= 1.0


def test_reproducible_with_seed():
    a = SimulatedLearner({"loops": 0.5}, seed=7)
    b = SimulatedLearner({"loops": 0.5}, seed=7)
    seq_a = [a.answer("loops", "medium") for _ in range(20)]
    seq_b = [b.answer("loops", "medium") for _ in range(20)]
    assert seq_a == seq_b


def test_random_learner_in_range():
    learner = SimulatedLearner.random(TOPICS, seed=3)
    assert set(learner.true_mastery) == set(TOPICS)
    assert all(0.1 <= v <= 0.7 for v in learner.true_mastery.values())


def test_is_mastered():
    assert SimulatedLearner({"a": 0.9, "b": 0.85}).is_mastered()
    assert not SimulatedLearner({"a": 0.9, "b": 0.5}).is_mastered()
