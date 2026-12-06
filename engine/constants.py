"""Fixed difficulty constants, defined once and shared across the engine.

Note: the SUBJECT and TOPIC names are data (loaded from data/questions.json),
never hardcoded in logic. Only the three difficulty levels are fixed schema,
so their numeric mappings live here.
"""
from __future__ import annotations

# The three difficulty levels, in increasing order.
DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")

# Weight used when updating the Beta mastery belief (see engine/mastery.py).
# A correct answer adds w to alpha; a wrong answer adds (2 - w) to beta.
# So a correct HARD answer and a wrong EASY answer are both strong evidence.
DIFFICULTY_WEIGHT: dict[str, float] = {"easy": 0.5, "medium": 1.0, "hard": 1.5}

# The skill threshold a learner must exceed to likely answer correctly.
# Used by the simulator's p_correct and as the bandit's difficulty feature.
DIFFICULTY_LEVEL: dict[str, float] = {"easy": 0.3, "medium": 0.5, "hard": 0.7}
