"""Verify that each code-based question's correct option matches real Python output.

For every question that has a `code` field, we execute the snippet in an isolated
namespace, capture everything it prints, and check that the captured output equals
the text of the option at `answer_index`. Conceptual questions (code is null) have
no runnable output, so they are skipped.

Usage:
    python scripts/verify_answers.py

Exits with status 1 if any code question fails, 0 otherwise.
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.json"


def run_snippet(code: str) -> str:
    """Execute a snippet and return its stripped stdout.

    Re-raises any exception from the snippet so the caller can report it
    as a verification failure.
    """
    buffer = io.StringIO()
    namespace: dict = {"__name__": "__main__"}
    with redirect_stdout(buffer):
        exec(code, namespace)  # trusted, author-written snippets only
    return buffer.getvalue().strip()


def verify(questions: list[dict]) -> list[str]:
    """Check every code question; return a list of failure messages."""
    failures: list[str] = []
    checked = 0
    skipped = 0
    for q in questions:
        code = q.get("code")
        if not code:
            skipped += 1
            continue
        checked += 1
        expected = q["options"][q["answer_index"]].strip()
        try:
            actual = run_snippet(code)
        except Exception as exc:  # report any snippet error as a failure
            failures.append(f"{q['id']}: snippet raised {type(exc).__name__}: {exc}")
            print(f"FAIL {q['id']}: raised {type(exc).__name__}")
            continue
        if actual == expected:
            print(f"PASS {q['id']}")
        else:
            failures.append(
                f"{q['id']}: expected {expected!r} but code produced {actual!r}"
            )
            print(f"FAIL {q['id']}: expected {expected!r}, got {actual!r}")

    print(
        f"\nChecked {checked} code questions, skipped {skipped} conceptual, "
        f"{len(failures)} failure(s)."
    )
    return failures


def main() -> int:
    questions = json.loads(QUESTIONS_PATH.read_text())
    failures = verify(questions)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
