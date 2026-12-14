"""Tests for the offline evaluation (eval/run_eval.py).

Kept small (few learners, short sessions) so the suite stays fast; the full
1,000-learner run happens via `python eval/run_eval.py`.
"""
from __future__ import annotations

import json

import numpy as np

from eval.run_eval import mean_ci, run_evaluation

TOPICS = ["loops", "functions", "lists", "strings", "conditionals"]
SMALL = dict(n_eval=20, warmup=5, max_questions=60, seed_base=123, topics=TOPICS)


def test_reproducible_with_same_seed():
    a = run_evaluation(**SMALL)
    b = run_evaluation(**SMALL)
    # Compare via JSON so NaN (unmastered strategies) compares equal as "NaN";
    # a plain dict == would fail because NaN != NaN even for identical runs.
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_structure_and_all_strategies_present():
    res = run_evaluation(**SMALL)
    assert set(res["strategies"]) == {
        "random",
        "weakest_topic",
        "bandit",
        "bandit_correctness",
    }
    for metrics in res["strategies"].values():
        assert 0.0 <= metrics["percent_mastered"] <= 100.0
        assert len(metrics["mean_curve"]) == SMALL["max_questions"]
        mix = metrics["difficulty_mix"]
        assert abs(sum(mix.values()) - 1.0) < 1e-9


def test_correctness_ablation_serves_more_easy():
    """The correctness-reward bandit should lean on easy questions far more
    than the mastery-gain bandit (the 'easy question trap')."""
    res = run_evaluation(**SMALL)
    easy_ablation = res["strategies"]["bandit_correctness"]["difficulty_mix"]["easy"]
    easy_real = res["strategies"]["bandit"]["difficulty_mix"]["easy"]
    assert easy_ablation > easy_real


def test_mean_ci_basic():
    mean, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert lo < mean < hi
    # single value -> zero-width interval, no crash
    assert mean_ci([5.0]) == (5.0, 5.0, 5.0)
    assert all(np.isnan(x) for x in mean_ci([]))
