# Follow-up #2 - target network (exploratory follow-up; plan written 2026-12-21 before any run)

Paper naming: this belongs to paper Study 2's question (why does DQN prefer a different opponent?).
It is an **exploratory follow-up**: it does not change H1-H3 or any frozen result. Machine B (AMD) only.

## 1. Question

Study 2 found that shrinking DQN-128's replay memory did not change the Evolved Champion - Mentor gap
(H3 not supported). The DQN has one other feature the Q-table and PPO do not have: a **target network**
(a slowly updated copy of the learner, refreshed every 1,000 learning steps, used to judge how good the
next situation is). Question: does turning the target network effectively off (refresh every step)
change the Evolved Champion - Mentor gap on the main measurement?

## 2. Design

- DQN-128 with normal memory (100,000), target refresh every 1,000 steps (normal) vs every 1 step
  (effectively no separate target network) x opponent Evolved Champion / Mentor = 4 groups.
- Seeds 90-149 (60 new seeds, never used in Study 1 or 2), 240 runs x 50,000 episodes.
- Everything else identical to Study 2 (train_study3.py unchanged; wrapper train_target.py only sets
  target_sync). All runs on machine B, 15 in parallel; launcher run_target.ps1 -Phase main.
- Both groups (normal and changed) run on machine B, so the comparison never crosses machines.

## 3. Pilot (rule fixed before the pilot runs)

- Refresh every 1,000 / 100 / 10 / 1 steps x pilot seeds 900-902, 10,000 episodes, opponent
  Randomizer (neither compared opponent). run_target.ps1 -Phase pilot; analyze_target.py --pilot.
- Score P = mean health lead vs the Original over checkpoints 5,000-10,000, averaged over 3 seeds.
- Rule: the changed setting is the SMALLEST refresh interval with P > 0 and P >= half of the
  1,000-step P (the DQN still clearly learns). If none qualifies, or the normal P is not > 0, stop and
  revise the design before any main run. Result and choice recorded in the deviations log.

## 4. Measures and analysis

- Main measurement (4 unseen fighters, 50k window), as in Study 2.
- D = gap(refresh 1,000) - gap(refresh chosen), Welch-James, 95% CI (analyze_target.py). Reported as
  exploratory with uncorrected p. Also: main effect of the refresh setting, stability (runs < -3 hearts),
  learning curves.

## 5. Checks before results are looked at

- On machine B, before the pilot: code files match the hashes in target_code_manifest.txt; a short
  equivalence test (refresh 1,000 via train_target.py vs train_study3.py, seed 90, 500 episodes) gives
  byte-identical files.
- After the main runs: 240/240 complete; every _target_info.json shows the intended refresh value;
  no failures/NaN. Then freeze (copy + SHA-256 manifest), then analyse.

## 6. Blinding

Progress checks only (episode counts) until all main runs finish and pass the checks.

## 7. Timing (estimate)

Pilot 12 runs x 10k episodes ~3 h. Main 240 runs x 50k = 12 million episodes at ~70k episodes/h
(15 in parallel) ~7 days.

## Deviations log

(none yet)
