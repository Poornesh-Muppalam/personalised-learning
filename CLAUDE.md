# Adaptive Quiz Recommender

## What this project is
A small app that recommends the next Python quiz question based on how a learner is doing.
The main technical contribution is comparing 3 recommendation strategies:
1. Random selection
2. Rule based selection (weakest topic first)
3. Contextual bandit (Thompson sampling) that learns from outcomes

The full plan, design decisions, and phase by phase tasks are in docs/PROJECT_PLAN.md.
Always read docs/PROJECT_PLAN.md before starting a new phase.

## Scope rules
- One subject only: Python fundamentals.
- 5 topics: loops, functions, lists, strings, conditionals.
- 3 difficulty levels: easy, medium, hard.
- 50 questions total (10 per topic: 4 easy, 3 medium, 3 hard).
- Never hardcode the subject or topic names in logic. They are data fields.
- Do NOT build: lessons, videos, chatbots, AI tutors, auto question generation,
  login/auth, admin dashboards, deep RL. Do not add features unless I ask.

## Key design rules
- Build the engine and simulator in plain Python BEFORE any UI.
- Mastery per topic is tracked with a difficulty weighted Beta distribution (see plan).
- Bandit reward = information gain (the drop in the topic's Beta uncertainty),
  NOT raw correctness and NOT gain in estimated mastery.
  (Both of those collapse to serving only easy questions; information gain
  targets the learner's frontier. See docs/PROJECT_PLAN.md 2.4.)
- Strategies are evaluated on the simulator's hidden TRUE mastery, never on their own estimates.
- All randomness must accept a seed so results are reproducible.

## Stack
- Python 3.11, numpy, pytest
- FastAPI + SQLite (via the standard sqlite3 module or SQLModel)
- React + Vite + TypeScript, Recharts for charts
- matplotlib for evaluation charts

## Folder structure
data/questions.json
engine/mastery.py, engine/strategies.py, engine/simulator.py
eval/run_eval.py, eval/results/ (saved JSON + PNG charts)
api/ (FastAPI app)
web/ (React app)
tests/ (pytest)
docs/PROJECT_PLAN.md

## How to work with me
- Work on ONE phase at a time. Show me a short plan before writing code.
- Write pytest tests for every engine module. Run tests before saying a phase is done.
- Keep functions small and readable. Add short docstrings. I need to explain this code in interviews.
- At the end of each phase: run all tests, summarize what changed, and suggest a commit message.
