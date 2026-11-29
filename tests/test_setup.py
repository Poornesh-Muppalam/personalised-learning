"""Sanity check that the test harness and core dependencies are wired up.

This is a Phase 0 placeholder; real engine tests arrive in Phase 2.
"""


def test_imports_available():
    """numpy should be importable from the project environment."""
    import numpy as np

    assert np.add(2, 3) == 5


def test_truth():
    """Trivial assertion so `pytest` reports green after setup."""
    assert True
