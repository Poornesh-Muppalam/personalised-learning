"""Schema and inventory checks for data/questions.json (Phase 1)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.json"

TOPICS = {"loops", "functions", "lists", "strings", "conditionals"}
DIFFICULTIES = {"easy", "medium", "hard"}
REQUIRED_FIELDS = {
    "id",
    "subject",
    "topic",
    "difficulty",
    "question",
    "options",
    "answer_index",
    "explanation",
}
PER_TOPIC_DIFFICULTY = {"easy": 4, "medium": 3, "hard": 3}


@pytest.fixture(scope="module")
def questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text())


def test_total_count(questions):
    assert len(questions) == 50


def test_unique_ids(questions):
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))


def test_single_subject(questions):
    assert {q["subject"] for q in questions} == {"Python fundamentals"}


def test_required_fields_present_and_nonempty(questions):
    for q in questions:
        assert REQUIRED_FIELDS <= set(q), f"{q.get('id')} missing fields"
        for field in ("id", "subject", "topic", "question", "explanation"):
            assert isinstance(q[field], str) and q[field].strip(), (
                f"{q['id']} has empty {field}"
            )


def test_topics_valid(questions):
    for q in questions:
        assert q["topic"] in TOPICS, q["id"]


def test_difficulties_valid(questions):
    for q in questions:
        assert q["difficulty"] in DIFFICULTIES, q["id"]


def test_ten_questions_per_topic(questions):
    counts = Counter(q["topic"] for q in questions)
    assert set(counts) == TOPICS
    assert all(c == 10 for c in counts.values()), dict(counts)


def test_difficulty_split_per_topic(questions):
    for topic in TOPICS:
        topic_qs = [q for q in questions if q["topic"] == topic]
        counts = Counter(q["difficulty"] for q in topic_qs)
        assert counts == Counter(PER_TOPIC_DIFFICULTY), f"{topic}: {dict(counts)}"


def test_options_are_four_unique_strings(questions):
    for q in questions:
        opts = q["options"]
        assert isinstance(opts, list) and len(opts) == 4, q["id"]
        assert all(isinstance(o, str) for o in opts), q["id"]
        assert len(set(opts)) == 4, f"{q['id']} has duplicate options"


def test_answer_index_in_range(questions):
    for q in questions:
        assert isinstance(q["answer_index"], int)
        assert 0 <= q["answer_index"] < 4, q["id"]


def test_code_field_type(questions):
    for q in questions:
        assert "code" in q, f"{q['id']} missing code key"
        assert q["code"] is None or isinstance(q["code"], str), q["id"]


def test_code_concept_split(questions):
    """Design target for Phase 1: 35 code-based, 15 conceptual questions."""
    code_count = sum(1 for q in questions if q["code"])
    concept_count = sum(1 for q in questions if not q["code"])
    assert code_count == 35, code_count
    assert concept_count == 15, concept_count
