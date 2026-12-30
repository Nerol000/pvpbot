# Study 3 (memory test) - analysis plan v1.1 (frozen; v1.0 2026-12-08 21:40, v1.1 same night)

Status: v1.0 frozen 2026-12-08 21:40 after the pilot (section 6). v1.1 (same night, before any
main run had finished): checkpoint / resume added to the trainer, see the Deviations log. Code
hashes in section 7; manifest `study3_v1.1_code_manifest.txt` (also holds this file's SHA-256;
the v1.0 manifest is kept). Every later change goes into the Deviations log at the end.
An earlier unfrozen draft (a "frozen vs evolving opponent" test) was replaced by this design on
2026-12-08, before any Study 3 code was run beyond smoke tests; no Study 3 data existed.

Origin (stated openly): Study 2 found that the best training opponent depends on the learner (H2):
Evolved Champion was best for DQN-128, Mentor for Q-table and PPO-128. Of the three learners only
DQN-128 keeps a replay memory of past transitions and keeps re-learning from it (Q-table and
PPO-128 learn from fresh experience only). Study 3 tests whether this memory is part of the reason,
with NEW runs (new seeds), so it does not reuse the data that suggested it. Every setting not
stated here is as defined in Study 2; Study 2's plan, code and frozen data are not changed.

---------------------------------------------------------------------------------------------------

## 1. Question and hypothesis

Question (plain words): DQN learns best from a strong, aggressive opponent, while the learners
without a memory of old fights learn best from Mentor. Is DQN's memory the reason?

**H3 (directional):** reducing DQN-128's replay memory reduces Evolved Champion's advantage over
Mentor on M2 (final test against the 4 unseen fighters).

Test (a single test, alpha 0.05, no correction): gap = mean M2 (Evolved Champion) - mean M2 (Mentor),
computed for normal memory (100,000) and for small memory (5,000); contrast D = gap(normal) -
gap(small), tested
with the Welch-James test (unequal variances, contrast [+1, -1, -1, +1] over the 4 groups, one
value per run). H3 is **supported** if p < 0.05 and D > 0; **contradicted** if p < 0.05 and D < 0;
otherwise **not supported** (no change shown). Reported with D in hearts, its 95% CI, and both
gaps with their 95% CIs.

## 2. Design

| Item | Setting |
|---|---|
| Learner | DQN-128 only, Study 2 settings, except the replay memory size |
| Groups | 3 x 2: memory {normal = 100,000 transitions (Study 2's size), 5,000, 2,000} x opponent {Evolved Champion, Mentor}, both opponents exactly as in Study 2. **H3 uses normal vs 5,000**; 2,000 is an exploratory trend point (E3-6). Sizes set after the pilot (section 6 and Deviations log) |
| Seeds | 60 per group, NEW main seeds 30-89 (never used in Study 2). Same seed = same learner initialisation and training random numbers in all 6 groups |
| Runs | 6 groups x 60 = 360, 50,000 episodes each |
| Machine | All runs on machine A (Intel Xeon 8370C, 16 threads), as Study 2's rule: every run of a learner on one machine (DQN results differ slightly between Intel and AMD CPUs, see the Study 2 plan) |
| Order | Seed by seed, cycling through the 6 groups, so the groups have equal numbers of finished runs at any time; up to 15 runs in parallel |
| Everything else | Identical to Study 2: random starts 4-12 blocks, checkpoint eval every 250 episodes on set A (vs the Original), snapshot windows at 10k / 25k / 50k, automatic final test on set C (Original + 4 unseen fighters), same eval sets and seeds |

## 3. Measures

Same definitions as Study 2 (hearts = health_diff x 10; unit of analysis = the run):

| ID | Measure | Use |
|---|---|---|
| **M2 (main)** | Final test, 50k snapshot window, health lead averaged over the 4 unseen fighters | H3 |
| M2w | Win rate on the same fights | reported next to M2 |
| M1 | Training average vs the Original (set A, 200 checkpoints) | secondary, uncorrected |
| Train lead | Learner's average health lead in its own training fights | exploratory |

## 4. Checks (integrity, before any result is looked at)

- **Smoke test and equivalence check (done 12/8, repeated for v1.1):** `train_study3.py --buffer
  100000` gives files byte-identical to `train_study2.py --learner dqn` for the same seed
  (metrics, train, behavior, learner behavior, genomes, best genome, final test), also while
  writing checkpoints, so the trainer changes nothing but the memory size.
- **Resume check (v1.1, done 12/8):** a run stopped at episode 350 and resumed from its episode-300
  checkpoint gives files byte-identical to the same run without interruption (Mentor and Evolved
  Champion, memory 5,000, including saved networks and the final test), also when the last CSV
  row was cut short.
- **Manipulation check:** every run's `_study3_info.json` shows the intended buffer capacity and
  never more transitions held than that.
- Run counts 360/360, no failures / NaN, one eval-set version, one code version (never prints
  scores by group).

## 5. Exploratory (descriptive or uncorrected p; never used to decide H3)

| ID | Analysis |
|---|---|
| E3-1 | The H3 contrast on M1, on M2 at the 10k / 25k windows, and per unseen fighter |
| E3-2 | Main effect of memory size on M2 (does small memory make DQN weaker overall?) |
| E3-3 | Simple effects: Evolved Champion vs Mentor within each memory size (Welch t) |
| E3-4 | Training difficulty (train lead) by group; learning curves by group |
| E3-5 | Reproducibility: normal-memory groups vs Study 2's DQN-128 Evolved Champion / Mentor (same code, different seeds), descriptive |
| E3-6 | Trend: the EC - ME gap at 100,000, 5,000 and 2,000 (does it keep shrinking as memory shrinks?); the H3-type contrast normal vs 2,000; learning stability (share of collapsed runs, spread of M2) by memory size |

## 6. Pilot: choosing the small memory size (rule fixed before the pilot runs)

- Candidates: 2,000, 5,000, 10,000 transitions, plus the normal 100,000 as reference.
- Runs: each candidate x pilot seeds 900, 901, 902 (pilot seeds are never analysed), 10,000
  episodes, opponent **Randomizer** (neither Evolved Champion nor Mentor, so the pilot shows
  nothing about the H3 comparison). 12 runs.
- Score P = mean health lead (hearts) vs the Original over the checkpoints from 5,000 to 10,000
  episodes (set A), averaged over the 3 seeds.
- Rule: the small size is the SMALLEST candidate with P > 0 and P at least half of the 100,000
  pilot's P (so DQN still clearly learns). If no candidate qualifies, or the 100,000 pilot's P is
  not > 0, stop: the design is revised and logged before any main run.
- Result recorded in the Deviations log, then the plan is frozen.

## 7. Code

New files only: `train_study3.py` (Study 2's DQN-128 training loop with the replay buffer
replaced right after the agent is built, plus a full checkpoint every 2,500 episodes and
automatic resume), `run_study3.ps1` (skips finished runs, resumes unfinished ones, refuses to
start a second launcher), `analyze_study3.py`. Output `runs/study3/pilot`, `runs/study3/main`.
Run logs no longer print checkpoint scores (keeps progress checks blind).

Frozen code: SHA-256 in `study3_v1.1_code_manifest.txt` (v1.0 hashes in
`study3_v1.0_code_manifest.txt`). Study 2's 50 code files checked against
`study2_v1.0_code_manifest.txt` at the freeze: all identical. Git commit of the enlistment at the
freeze: 6ff32bb3ad97 (RL folder files are local, not committed; the hashes are the record).
Machine A: Python 3.12.10, numpy 2.5.3, torch 2.14.0+cpu.

## 8. Timeline (estimate)

| Date | Step |
|---|---|
| 12/8 evening | Pilot (12 runs, 1.9 h, done 21:28) |
| 12/8 night | Sizes decided, plan frozen v1.0, main runs start |
| 12/8-12/18 | Main runs (360 x ~9.5 h, 15 in parallel, ~9.5 days) |
| ~12/19 | Integrity check, data freeze (copy + hashes), `analyze_study3.py` |

Rule for problems: a run that crashes is rerun with the same seed; a bug found before the freeze
is fixed and the affected group rerun, logged below. No run is dropped or added because of its
result.

## 9. Power (stated in advance)

Study 2's DQN-128 gap was about 1.6 hearts with a run-to-run SD of about 1 heart. With 60 runs per
group the chance to detect the contrast (two-sided, alpha 0.05) is about 100% if small memory
removes the whole gap, about 90% if it halves it (0.8 hearts), and about 60% if it shrinks it by a
third (0.5 hearts); with 30 per group these would be about 100%, 65% and 35%. Small-memory runs
may vary more, which would lower these. A "not supported" result is reported as "no change
shown", not as "no effect".

## 10. Limitations and alternative explanations (stated in advance)

- Small memory also makes DQN learn from fresher, more recent experience; the test cannot
  separate "less memory" from "fresher data".
- Other DQN-only features could explain Study 2's result: the target network, DQN's skill level
  (between Q-table and PPO-128) or its learning speed. H3 tests memory only.
- One learner type, one game (Study 2's simulator), opponents from one scripted-fighter family.

---------------------------------------------------------------------------------------------------

## Deviations log
(date - change - reason - affected results)

- 2026-12-08 21:28, pilot result (12/12 runs complete, manipulation check passed: every buffer
  held exactly its capacity, never more). P (hearts vs the Original, checkpoints 5,000-10,000,
  seeds 900 / 901 / 902): 100,000 +5.27 (+5.68 / +4.63 / +5.49); 10,000 +5.21 (+5.48 / +4.40 /
  +5.74); 5,000 +5.59 (+5.13 / +5.77 / +5.86); 2,000 +4.11 (+0.99 / +5.54 / +5.79). The pre-written
  rule (smallest candidate with P > 0 and P >= half of the 100,000 P) picks 2,000. Also seen
  (opponent Randomizer only, nothing about Evolved Champion vs Mentor): smaller memory learned
  faster in the first 2,000 episodes; with 2,000, seed 900 collapsed (P +0.99, unseen-fighter
  score -3.21 vs about -0.8 for the others).
- 2026-12-08, decision after reviewing the pilot (before any main run; the pilot used Randomizer
  and pilot seeds only, so it carries no information about H3): main study uses BOTH 5,000 and
  2,000 with normal 100,000 (6 groups, 360 runs). H3 is tested with 5,000 instead of the rule's
  2,000, because 2,000 showed a possible learning collapse (1 of 3 pilot seeds) that would make
  "memory changes the preferred opponent" hard to separate from "very small memory sometimes
  fails". 2,000 is kept as an exploratory trend point (E3-6). All runs on machine A. Affects: the
  H3 test size (deviation from the pre-written pilot rule, reported in the paper).
- 2026-12-08 21:42-21:50: main runs started, then stopped by choice after ~6 minutes because
  Windows had a pending restart and updates were not paused (risk of a forced restart during the
  ~9-day run). No run had finished; the partial output folder was deleted and all 360 runs are
  restarted from scratch with the same frozen code and settings after the machine restart. No
  score was used for this decision. Note: the integrity check at 21:47 printed the last log
  lines of the 15 running jobs, which include their first checkpoint scores (first few hundred
  episodes, near the untrained level); from now on progress checks only search logs for errors.
  Affects: none.
- 2026-12-08, wording clarification of section 2: "same seed = same learner initialisation and
  training random numbers in all groups" means the learner starts identically and its random
  number generators get the same seed; the random sequences diverge once the opponents act
  differently. Code unchanged. Affects: none.
- 2026-12-08 (v1.1, before the main runs were restarted; no main run had finished): checkpoint /
  resume added so a machine restart does not lose runs. `train_study3.py` now contains Study 2's
  DQN-128 training loop itself (the v1.0 wrapper called it), saves a full checkpoint every 2,500
  episodes and resumes from it; `run_study3.ps1` appends to run logs and refuses a second
  launcher. Checked: equivalence with `train_study2.py` and resume equal to an uninterrupted run,
  both byte-identical (section 4). The only output difference: run logs no longer print
  checkpoint scores. Design, measures and tests unchanged. Affects: none.
