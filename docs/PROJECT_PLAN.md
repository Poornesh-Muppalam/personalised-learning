# Project Plan: Adaptive Quiz Recommender

## 1. Goal
Recommend the next Python quiz question for a learner, and prove with numbers which
recommendation strategy helps learners reach mastery fastest.

Example: Learner A is weak at loops, Learner B is weak at functions.
The system should give A more loop practice and B more function practice,
and adapt as they answer more questions.

Target resume line:
"Built an adaptive quiz recommender comparing random, rule based, and contextual bandit
strategies; the bandit reached topic mastery in X% fewer questions across 1,000 simulated learners."

## 2. Design decisions (already agreed)

### 2.1 Questions
- 50 questions in data/questions.json.
- Fields: id, subject, topic, difficulty (easy|medium|hard), question, code (optional),
  options (list of 4), answer_index, explanation (one line).

### 2.2 Actions (what the recommender picks)
- An action is a (topic, difficulty) pair. 5 topics x 3 difficulties = 15 arms.
- After picking an arm, choose an unseen question from that bucket.
  In the live app avoid repeats; in the simulator questions may repeat.

### 2.3 Mastery estimate (what the system believes)
- Per topic, keep a Beta(alpha, beta) distribution, starting at Beta(1, 1).
- Difficulty weight w: easy = 0.5, medium = 1.0, hard = 1.5.
- Correct answer: alpha += w.  Wrong answer: beta += (2 - w).
  So a correct hard answer is strong evidence, a correct easy answer is weak evidence,
  and a wrong easy answer is strong evidence of a gap.
- Estimated mastery = alpha / (alpha + beta).
- Uncertainty band = 10th to 90th percentile of the Beta distribution (for the dashboard).

### 2.4 Reward (what the bandit learns from)
- reward = INFORMATION GAIN: the reduction in the topic's Beta variance
  (uncertainty) after the answer. It is largest when the outcome was genuinely in
  doubt, so it pulls the bandit toward questions at the learner's frontier, and
  difficulty naturally climbs as the learner improves.
- Do NOT use raw correctness (easy-question trap).
- Do NOT use gain in estimated mastery either: empirically it ALSO collapses to
  easy questions, because a weak learner's belief rises fastest from questions
  they can already answer. This was the original design; the evaluation showed
  even-coverage random beat it, which is why we switched to information gain.
- Ablation for the writeup: run a bandit with the correctness reward to show the
  easy-question trap explicitly.
- Note on features (2.6): the context is kept LINEAR in difficulty, which makes
  the learned policy bimodal (easy to build up weak topics, hard to push to
  mastery). A d^2 term lets it also pick medium, but that diluted the policy
  toward random and roughly halved the win, so we keep the linear features.

### 2.5 Simulated learner (for evaluation)
- Each simulated learner has a hidden TRUE mastery m per topic in [0, 1],
  drawn per learner (for example uniform between 0.1 and 0.7), so learners differ.
- Difficulty level d: easy = 0.3, medium = 0.5, hard = 0.7.
- Probability of a correct answer: p = sigmoid(8 * (m - d)), clipped to [0.05, 0.95].
- Learning after each question on a topic:
  m += lr * (1 - m) * exp(-((d - m - 0.1) ** 2) / 0.05), with lr around 0.15.
  This means a question slightly harder than the learner's level teaches the most.
- A learner is "mastered" when true mastery >= 0.8 in all 5 topics.
- Max 150 questions per simulated learner.

### 2.6 Strategies
1. Random: pick any arm uniformly.
2. Weakest topic: pick the topic with the lowest estimated mastery, difficulty
   chosen by that estimate (below 0.4 easy, below 0.7 medium, else hard).
3. Contextual bandit (linear Thompson sampling):
   - Context features for arm (topic t, difficulty d):
     [1, est_mastery_t, est_mastery_t ** 2, d, d * est_mastery_t, uncertainty_t]
   - One Bayesian linear regression shared across arms (simple, explainable).
   - Sample weights, score every arm, pick the highest.
   - Update with the observed reward after each answer.
   - The bandit can be warmed up on simulated learners before the live app uses it.

All strategies share one interface:
  select(learner_state) -> (topic, difficulty, reason_string)
  update(learner_state, action, reward) -> None

The reason_string explains the pick in plain words, for example
"Loops mastery is low (38%), so a medium loops question".

### 2.7 Evaluation metrics
- Average TRUE mastery after 10, 20, 50 questions.
- Average number of questions to reach mastery (and percent who reach it).
- Run 1,000 simulated learners per strategy with fixed seeds.
- Report means with 95% confidence intervals.

## 3. Phases

### Phase 0: Setup
- git init, create folder structure, Python virtual environment, requirements.txt,
  pytest config, .gitignore. Create the GitHub repo.

### Phase 1: Question bank
- Create data/questions.json with 50 questions (10 per topic: 4 easy, 3 medium, 3 hard).
- tests/test_questions.py checks schema, counts, unique ids, valid answer_index.
- scripts/verify_answers.py runs every code snippet and confirms the correct answer
  matches the real output. Fix any question that fails.
Done when: all tests pass and verify script reports 0 failures.

### Phase 2: Engine and simulator
- engine/mastery.py: Beta mastery tracker (section 2.3).
- engine/simulator.py: simulated learner (section 2.5).
- engine/strategies.py: the 3 strategies with the shared interface (section 2.6).
- Unit tests for each module, including:
  - a correct hard answer raises mastery more than a correct easy answer
  - weakest topic strategy picks the weakest topic
  - the bandit runs, updates, and returns a reason string
Done when: tests pass and one simulated learner can be run end to end in a script.

### Phase 3: Offline evaluation
- eval/run_eval.py runs 1,000 learners x 3 strategies (+ correctness reward ablation).
- Save results to eval/results/results.json.
- Save charts: mastery vs questions (one line per strategy), and
  questions to mastery (bar chart) as PNG in eval/results/.
- Print a short summary table.
Done when: results are reproducible with the same seed.

### Phase 4: FastAPI backend
- SQLite tables: learners, answers.
- Endpoints:
  POST /learners                     create learner {name, strategy}
  GET  /learners/{id}/next           next question + reason
  POST /learners/{id}/answers        submit {question_id, chosen_index};
                                     returns correct, explanation, updated mastery
  GET  /learners/{id}/mastery        mastery per topic with percentile band
  GET  /learners/{id}/history        answered questions with reasons
  GET  /eval/results                 serves eval/results/results.json
- pytest tests using FastAPI TestClient.
Done when: all endpoints tested and documented in the README.

### Phase 5: React quiz and dashboard
Part A, Quiz:
- Start screen (name + strategy), quiz screen (topic and difficulty badges, code block,
  4 options, submit, feedback with explanation, "Why this question?" panel),
  end screen after 10 questions.
- All API calls in web/src/api.ts. Loading and error states everywhere.
Part B, Dashboard:
- My mastery: bar per topic with uncertainty band, "Focus next" label on weakest topic.
- My history: table of answers + line chart of overall mastery.
- Strategy comparison: charts from /eval/results and a computed summary sentence.
- Vitest tests for key components.

### Phase 6: Writeup and polish
- README: problem, design, reward choice and the easy question trap, results charts,
  how to run, limitations (simulated learners are not real students).
- Short demo GIF, clean commit history, a blog or LinkedIn post.

## 4. Out of scope for version 1
Multiple subjects, lessons, videos, chatbot or AI tutor, auto question generation,
voice, deep RL, auth, instructor or admin dashboards.

## 5. Possible stretch goals (only after version 1 is done)
- Q learning agent that plans several questions ahead, compared with the bandit.
- Fit simulator parameters to a real dataset such as ASSISTments.
- A second subject, added as data only.
