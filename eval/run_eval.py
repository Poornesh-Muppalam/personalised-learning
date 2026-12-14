"""Offline evaluation: compare strategies on 1,000 simulated learners.

Strategies are scored on each simulated learner's HIDDEN true mastery, never on
their own estimate. Every strategy faces the identical population (same learner
seeds), so the comparison is paired and the confidence intervals are tight.

We evaluate four configurations:
    random              - uniform baseline
    weakest_topic       - rule based
    bandit              - Thompson sampling, reward = INFORMATION GAIN (the drop
                          in the Beta uncertainty for the topic). This targets
                          questions at the learner's frontier, so difficulty
                          naturally climbs easy -> medium -> hard as they improve.
    bandit_correctness  - ABLATION: same bandit but reward = raw correctness,
                          which teaches it to serve mostly easy questions.

Usage:
    python eval/run_eval.py [--n 1000] [--warmup 200] [--quick] [--no-charts]

Writes eval/results/results.json plus three PNG charts, and prints a summary.
Deterministic for a fixed --seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.constants import DIFFICULTIES  # noqa: E402
from engine.mastery import MasteryTracker  # noqa: E402
from engine.simulator import SimulatedLearner  # noqa: E402
from engine.strategies import (  # noqa: E402
    BanditStrategy,
    RandomStrategy,
    WeakestTopicStrategy,
)

RESULTS_DIR = ROOT / "eval" / "results"
CHECKPOINTS = (10, 20, 50)

# (name, factory, reward_mode). The ablation reuses BanditStrategy with a
# different reward signal supplied by the session runner.
CONFIGS = [
    ("random", RandomStrategy, "info_gain"),  # reward unused (does not learn)
    ("weakest_topic", WeakestTopicStrategy, "info_gain"),  # reward unused
    ("bandit", BanditStrategy, "info_gain"),
    ("bandit_correctness", BanditStrategy, "correctness"),
]


def load_topics() -> list[str]:
    """Topics are data, read from questions.json (first-seen order)."""
    data = json.loads((ROOT / "data" / "questions.json").read_text())
    seen: list[str] = []
    for q in data:
        if q["topic"] not in seen:
            seen.append(q["topic"])
    return seen


def compute_reward(reward_mode, correct, before_est, before_var, tracker, topic):
    """The reward signal fed to a learning strategy after one answer.

    - info_gain:    drop in the topic's Beta variance (uncertainty resolved).
                    Largest when the outcome was genuinely in doubt, so it pulls
                    the bandit toward the learner's frontier, not toward easy.
    - correctness:  raw 1/0 (ABLATION; collapses to easy questions).
    - mastery_gain: change in estimated mastery (the original idea; also
                    collapses to easy for weak learners - kept for discussion).
    """
    if reward_mode == "correctness":
        return 1.0 if correct else 0.0
    if reward_mode == "info_gain":
        return before_var - tracker.variance(topic)
    return tracker.estimate(topic) - before_est  # mastery_gain


def run_session(strategy, learner, tracker, reward_mode, max_questions):
    """Drive one learner for the full session and record its trajectory.

    Returns the per-step mean true-mastery curve, the step mastery was first
    reached (or None), and how many questions of each difficulty were served.
    """
    curve = np.empty(max_questions)
    difficulty_counts = {d: 0 for d in DIFFICULTIES}
    first_mastery_step = None

    for step in range(max_questions):
        topic, difficulty, _ = strategy.select(tracker)
        difficulty_counts[difficulty] += 1

        before_est = tracker.estimate(topic)
        before_var = tracker.variance(topic)
        correct = learner.answer(topic, difficulty)
        tracker.update(topic, difficulty, correct)

        reward = compute_reward(
            reward_mode, correct, before_est, before_var, tracker, topic
        )
        strategy.update(tracker, (topic, difficulty), reward)

        curve[step] = float(np.mean(list(learner.true_mastery.values())))
        if first_mastery_step is None and learner.is_mastered():
            first_mastery_step = step + 1

    return {
        "curve": curve,
        "first_mastery_step": first_mastery_step,
        "difficulty_counts": difficulty_counts,
    }


def mean_ci(values) -> tuple[float, float, float]:
    """Mean with a 95% confidence interval (normal approximation)."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    half = 1.96 * arr.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return mean, mean - half, mean + half


def _aggregate(curves, first_steps, difficulty_counts, n_eval):
    """Turn per-learner records into reported metrics with CIs."""
    curve_arr = np.vstack(curves)  # shape (n_eval, max_questions)
    n_steps = curve_arr.shape[1]
    mastered_steps = [s for s in first_steps if s is not None]

    def at(q: int):
        mean, lo, hi = mean_ci(curve_arr[:, q - 1])
        return {"mean": mean, "ci": [lo, hi]}

    qm_mean, qm_lo, qm_hi = mean_ci(mastered_steps)
    total = sum(difficulty_counts.values())
    return {
        "percent_mastered": 100.0 * len(mastered_steps) / n_eval,
        "n_mastered": len(mastered_steps),
        "questions_to_mastery": {"mean": qm_mean, "ci": [qm_lo, qm_hi]},
        # only report checkpoints that fit within the session length
        "mastery_at": {str(q): at(q) for q in CHECKPOINTS if q <= n_steps},
        "mean_curve": [float(x) for x in curve_arr.mean(axis=0)],
        "difficulty_mix": {d: difficulty_counts[d] / total for d in DIFFICULTIES},
    }


def run_evaluation(
    n_eval: int = 1000,
    warmup: int = 200,
    max_questions: int = 150,
    seed_base: int = 1000,
    bandit_seed: int = 0,
    topics: list[str] | None = None,
) -> dict:
    """Run the full evaluation and return an aggregated results dict."""
    if topics is None:
        topics = load_topics()

    results = {
        "config": {
            "n_eval": n_eval,
            "warmup": warmup,
            "max_questions": max_questions,
            "seed_base": seed_base,
            "bandit_seed": bandit_seed,
            "mastery_threshold": 0.8,
            "checkpoints": list(CHECKPOINTS),
        },
        "strategies": {},
    }

    for name, factory, reward_mode in CONFIGS:
        strategy = factory(seed=bandit_seed)

        # Warm up learning strategies on a separate pool of learners.
        if getattr(strategy, "learns", False):
            for i in range(warmup):
                wl = SimulatedLearner.random(topics, seed=seed_base + 500_000 + i)
                run_session(strategy, wl, MasteryTracker(topics), reward_mode, max_questions)

        curves, first_steps = [], []
        difficulty_counts = {d: 0 for d in DIFFICULTIES}
        for i in range(n_eval):
            learner = SimulatedLearner.random(topics, seed=seed_base + i)
            rec = run_session(
                strategy, learner, MasteryTracker(topics), reward_mode, max_questions
            )
            curves.append(rec["curve"])
            first_steps.append(rec["first_mastery_step"])
            for d in DIFFICULTIES:
                difficulty_counts[d] += rec["difficulty_counts"][d]

        results["strategies"][name] = _aggregate(
            curves, first_steps, difficulty_counts, n_eval
        )

    return results


def _headline(results: dict) -> str | None:
    """Resume sentence: bandit's reduction in questions-to-mastery vs baselines."""
    strat = results["strategies"]
    bandit = strat.get("bandit", {}).get("questions_to_mastery", {}).get("mean")
    if bandit is None or np.isnan(bandit):
        return None
    lines = []
    for baseline in ("random", "weakest_topic"):
        base = strat[baseline]["questions_to_mastery"]["mean"]
        if not np.isnan(base) and base > 0:
            pct = 100.0 * (base - bandit) / base
            lines.append(f"{pct:.0f}% fewer than {baseline} ({base:.0f} -> {bandit:.0f})")
    return "Bandit reached mastery in " + "; ".join(lines) + "." if lines else None


def print_summary(results: dict) -> None:
    cfg = results["config"]
    print(
        f"\nEvaluation: {cfg['n_eval']} learners, warmup {cfg['warmup']}, "
        f"max {cfg['max_questions']} questions, seed {cfg['seed_base']}\n"
    )
    header = f"{'strategy':<20}{'%mastered':>11}{'Q-to-mastery (95% CI)':>26}{'mastery@50':>14}"
    print(header)
    print("-" * len(header))
    for name, m in results["strategies"].items():
        qm = m["questions_to_mastery"]
        qm_str = (
            f"{qm['mean']:.1f} [{qm['ci'][0]:.1f}, {qm['ci'][1]:.1f}]"
            if not np.isnan(qm["mean"])
            else "n/a"
        )
        at50 = m["mastery_at"]["50"]["mean"]
        print(f"{name:<20}{m['percent_mastered']:>10.1f}%{qm_str:>26}{at50:>14.3f}")

    print("\nDifficulty mix (easy / medium / hard):")
    for name, m in results["strategies"].items():
        mix = m["difficulty_mix"]
        print(f"  {name:<20} {mix['easy']:.0%} / {mix['medium']:.0%} / {mix['hard']:.0%}")

    headline = _headline(results)
    if headline:
        print(f"\n>> {headline}")


def save_charts(results: dict, outdir: Path) -> list[Path]:
    """Save the three PNG charts; returns the paths written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strat = results["strategies"]
    max_q = results["config"]["max_questions"]
    threshold = results["config"]["mastery_threshold"]
    names = list(strat)
    x = np.arange(1, max_q + 1)
    paths = []

    # 1. Mastery vs questions (one line per strategy).
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in names:
        ax.plot(x, strat[name]["mean_curve"], label=name)
    ax.axhline(threshold, color="gray", linestyle="--", linewidth=1, label="mastery threshold")
    ax.set_xlabel("questions answered")
    ax.set_ylabel("average true mastery")
    ax.set_title("Average true mastery vs questions answered")
    ax.legend()
    ax.grid(alpha=0.3)
    p = outdir / "mastery_vs_questions.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    # 2. Questions to mastery (bar + 95% CI), among learners who reached it.
    fig, ax = plt.subplots(figsize=(8, 5))
    means, errs, labels = [], [], []
    for name in names:
        qm = strat[name]["questions_to_mastery"]
        if np.isnan(qm["mean"]):
            continue
        means.append(qm["mean"])
        errs.append(qm["mean"] - qm["ci"][0])
        labels.append(f"{name}\n({strat[name]['percent_mastered']:.0f}% mastered)")
    ax.bar(range(len(means)), means, yerr=errs, capsize=6, color="#4c78a8")
    ax.set_xticks(range(len(means)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("questions to reach mastery")
    ax.set_title("Questions to reach mastery (lower is better, 95% CI)")
    ax.grid(axis="y", alpha=0.3)
    p = outdir / "questions_to_mastery.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    # 3. Difficulty mix (stacked) - the ablation's punchline.
    fig, ax = plt.subplots(figsize=(8, 5))
    bottoms = np.zeros(len(names))
    colors = {"easy": "#54a24b", "medium": "#eeca3b", "hard": "#e45756"}
    for d in DIFFICULTIES:
        vals = np.array([strat[n]["difficulty_mix"][d] for n in names])
        ax.bar(names, vals, bottom=bottoms, label=d, color=colors[d])
        bottoms += vals
    ax.set_ylabel("fraction of questions served")
    ax.set_title("Difficulty mix served by each strategy")
    ax.legend()
    p = outdir / "difficulty_mix.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline strategy evaluation.")
    parser.add_argument("--n", type=int, default=None, help="evaluation learners")
    parser.add_argument("--warmup", type=int, default=None, help="bandit warmup learners")
    parser.add_argument("--max-questions", type=int, default=150)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--quick", action="store_true", help="fast defaults (n=100, warmup=30)")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    # Explicit --n / --warmup always win; --quick only sets the unset defaults.
    n = args.n if args.n is not None else (100 if args.quick else 1000)
    warmup = args.warmup if args.warmup is not None else (30 if args.quick else 200)

    print(f"Running evaluation (n={n}, warmup={warmup})...")
    results = run_evaluation(
        n_eval=n,
        warmup=warmup,
        max_questions=args.max_questions,
        seed_base=args.seed,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_json.relative_to(ROOT)}")

    if not args.no_charts:
        for p in save_charts(results, RESULTS_DIR):
            print(f"Wrote {p.relative_to(ROOT)}")

    print_summary(results)


if __name__ == "__main__":
    main()
