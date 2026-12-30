# Study 2 Analysis Plan

Status: FROZEN v1.0, 2026-12-01 (frozen values in 6.3). Design unchanged from v0.10 (2026-11-30:
5 roles, 3 core learners, main measure M2, 4 core tests). The main runs started a few hours before
this freeze (see Deviations log); no main-run result was looked at before freezing. After freezing,
every change goes into the Deviations log at the end.

Study 2 is a standalone study. Its hypotheses come from published ideas about training opponents
(section 3), not from Study 1's results, and no Study 1 data enter any Study 2 test. Study 1 code and
data were used only for engineering checks: reproducing Study 1 with the new code (pre-flight) and
the run-to-run noise that set the size of the snapshot window (section 5). The 30 seeds per cell
were set before the redesign; their power for the new tests is in section 3 (simulation, no data).

---------------------------------------------------------------------------------------------------

## 1. Design

| Item | Setting |
|---|---|
| Roles (training opponents) | The 5 compared roles: Evolved Champion, Surpriser, Mentor, Pacer, Randomizer. Also Fixed Champion (Study 1's hand-tuned Champion) for every learner, exploratory only (E6) |
| Learners | Core: Q-table; DQN-128; PPO-128 (actor-critic, hidden 128, Tanh, lr 3e-4, gamma 0.99, rollout 2048, 10 epochs, minibatch 256, clip 0.2, entropy 0.01; greedy action at test). Exploratory: DQN-128c = same DQN-128 (network, settings) but its input is only the Q-table's 48 boxes (one-hot of distance 3 x direction 8 x charged 2) instead of 13 exact numbers (E1). See 6.1 |
| Seeds | 30 per cell (main seeds 0-29). Pilot seeds 900+ are never analyzed |
| Training length | 50,000 episodes; Q-table and DQN with Study 1's learner settings, PPO with the settings above |
| Starts | Random: 4-12 blocks apart, random facing for both fighters, in training and all evaluation (decided 11/29) |
| Checkpoint evaluation | Every 250 episodes, 50 fights vs the Original fighter (same schedule as Study 1) on fixed evaluation set A (same 50 starts and seed for every run) |
| Mentor's reward | Change in score on a SEPARATE fixed set B (50 other starts), so Mentor never trains on the fights used for measurement |
| Snapshots | Training budgets 10k, 25k, 50k episodes (decided 11/29). At each budget the learner is saved at the last 20 checkpoints up to it (e.g. 45,250, 45,500, ..., 50,000), the "snapshot window" (decided 11/30, see 5) |
| Final test | Each budget's 20 snapshots vs 5 fighters (Original + defensive, strafer, beginner, aggressive). Fixed start set C (200 starts) is split over the window: snapshot k plays starts 10k+1 to 10k+10, so each fighter still gets 200 fights per budget, all from different starts. Run automatically at the end of each training run |
| Tournament | Within each learner type: each learner vs 10 learners from every other role, 20 starts (set D) x 2 sides; fight k uses snapshot k of the 50k window of both learners (E4). Cross-learner tournament after the main runs, exploratory (E5) |

### Role definitions

| Role | Code | Reward that drives its genome choice | Starting population |
|---|---|---|---|
| Evolved Champion | new | Its own health difference at the end of each fight | Study 1's 6 anchors + hand-tuned Champion genome |
| Surpriser | `AdaptiveTeacher` (unchanged) | Learner's mean \|TD error\| per fight (PPO: the critic's \|r + gamma V(s') - V(s)\|) | Study 1's 6 anchors |
| Mentor | `ImprovementTeacher` (unchanged logic) | Change in learner's set-B score per 250-episode block | Study 1's 6 anchors |
| Pacer | new | Version A: -\|HD\|; version B: -\|HD\| - 1 if total damage < half a health bar. Picked by the 12/1 test (6.2) | Study 1's 6 anchors |
| Randomizer | new | None: new uniform random genome every fight | none |

The 6 anchors = Study 1's hand genomes: pressure, evasive, erratic, counter, feint, punish.
Only Evolved Champion starts with the Champion genome, because its idea is "train against the
strongest opponent"; the other evolving roles start from the same 6 anchors.

---------------------------------------------------------------------------------------------------

## 2. Measures

| ID | Measure | Unit |
|---|---|---|
| **M2 (main)** | Final generalization: the 50k snapshot window (last 20 checkpoints, 10 fights each per fighter), health lead averaged over the 4 unseen fighters (200 fights each; plain average, each fighter weighted equally) | hearts, one number per run |
| M2w | Win rate on the same fights, reported next to M2 | %, per run |
| M1 (secondary) | Training-average health lead: at the end of each test fight, learner's hearts minus the Original fighter's hearts (10 hearts = full health); averaged over the 50 fights on set A at each of the 200 checkpoints, then over the checkpoints. No smoothing | hearts, one number per run |
| M1w | Training-average win rate on the same fights | %, per run |
| M3 | Final health lead vs the Original fighter, 50k snapshot window (200 fights) | hearts, per run |
| M4 | M2 and M3 for the 10k / 25k snapshot windows | hearts, per run |
| G1, G2 | Exported best genome's `attack_prob` and `preferred_distance` (evolving roles only) | per run |
| T1 | Tournament score: health lead averaged over all learners of other roles | hearts, per learner |

Code note: CSV column `health_diff` = health lead / full health; hearts = `health_diff` x 10.
Unit of analysis is always the run (seed), never single fights or checkpoints.
Why 20 snapshots: a learner's score swings a lot from one checkpoint to the next. In Study 1's
data, the run-to-run SD of a final score was 6.8 hearts with 1 snapshot and 1.3 hearts with 20, so
M2 averages the last 20 snapshots, using the same 200 test fights per fighter (details in 5). This
is an engineering choice made the same way for every role and learner.
Why M2 is the main measure (decided 11/30, before any Study 2 role result was looked at): the
question is which training opponent produces the most effective bot, i.e. one that beats opponents
it never trained against, and M2 measures exactly that. It is also harder than M1, so there is less
risk of a ceiling (a PPO smoke test reached the +10 hearts maximum vs the Original by episode 500),
and it is fair to Mentor, whose reward uses the Original fighter (set B) and so slightly favors it on
M1 and M3. M1 is reported next to M2 in every table and chart.

---------------------------------------------------------------------------------------------------

## 3. Core hypotheses and tests (one family of 4 tests, Holm correction, alpha 0.05)

Background (references to be checked by the author): the 5 roles stand for 5 published ideas about
what a training opponent should do. Evolved Champion: train against the strongest opponent
(self-play; Silver et al. 2017, Bansal et al. 2018). Surpriser: focus on what the learner cannot
yet predict (Schaul et al. 2016, Pathak et al. 2017). Mentor: focus where the learner improves
fastest (Oudeyer et al. 2007, Matiisen et al. 2019). Pacer: keep fights balanced (Hunicke 2005,
Csikszentmihalyi 1990). Randomizer: maximum variety (Tobin et al. 2017).

H1: Because these ideas give the learner different training experiences, the choice of training
opponent changes how well the trained bot fights opponents it has never met (M2).
H2: Because a lookup-table learner (Q-table) and neural-network learners (DQN, PPO) learn in
different ways, the effect of the training opponent differs between learner types.
No direction or winning role is predicted.

| ID | Question | Learner | Test (M2, unit = run) |
|---|---|---|---|
| H1-Q | Do the 5 roles differ? | Q-table | Welch's ANOVA, 5 roles (df1 = 4) |
| H1-D | Do the 5 roles differ? | DQN-128 | same |
| H1-P | Do the 5 roles differ? | PPO-128 | same |
| H2 | Do role differences depend on the learner? | Q-table, DQN-128, PPO-128 | role x learner interaction, Welch-James test (Johansen 1980), df1 = 8 |

Holm: sort the 4 p-values; the smallest must be < 0.05/4 (0.0125), the next < 0.05/3 (0.0167),
then < 0.025, then < 0.05; stop at the first failure. Reported as Holm-adjusted p (same decision).
H1 is supported for a learner if its test passes; H2 if the interaction test passes.
Why these tests (chosen before data collection): spreads were expected to differ between learner
types, so only tests that do not assume equal spreads are used (Welch's ANOVA; for H2 its two-way
form, the Welch-James test). Checked by
`analyze_study2.py --selftest` on simulated data only: the Welch-James one-way result equals
Welch's ANOVA; with no real effect and very unequal spreads, false-alarm rate at 0.05 was 0.046
(H1) and 0.047 (H2).
H2 asks whether the role pattern changes with the learner. Whether the best role itself changes is
read from the rankings below (described, not a separate test).

### Ranking (follow-up; answers "which opponent trains the most effective bot")
Only for a learner whose H1 passes Holm: all 10 role pairs, two-sided Welch t-tests, Holm across
the 10 pairs within that learner (alpha 0.05). Each learner's 10 pairs are their own family; the
gate (H1 must pass first) keeps noise from being ranked. The paper states both.
Effect sizes: role means with 95% CI for every learner; for every pair, difference in hearts with
95% CI and Hedges' g.

### Secondary measure
Every core test and ranking table is also shown on M1 (and win rates M2w, M1w), in the same
tables and charts, with uncorrected p. Conclusions follow M2; if M1 disagrees, this is reported
and discussed.

### Power (simulation, no data; 30 seeds per cell, strictest Holm level 0.0125)
Effect size d = difference in units of the run-to-run SD within a cell.

| Pattern | Power at d = 0.6 / 0.8 / 1.0 / 1.2 | 80% power at about |
|---|---|---|
| H1: one role differs from the other four | 0.39 / 0.71 / 0.93 / 0.99 | d = 0.9 |
| H2: one role differs in one learner only (hardest pattern) | 0.16 / 0.36 / 0.65 / 0.84 | d = 1.15 |

The run-to-run SD of M2 is not known before the main runs (pilot scores are not looked at).
The study is powered only for large effects (80% power at about d = 0.9 for H1 and d = 1.15 for
H2). A non-significant result does not show that roles are equal; CIs show which effect sizes
remain possible. H2's numbers are a worst case: if H1 tests pass first, Holm tests H2 at 0.025 or
0.05 (one-cell pattern, d = 1.0: 0.71 / 0.80), and broader patterns are easier to detect (each
learner has a different best role, d = 0.6: 0.82 at 0.0125).
Smaller effects may be missed; null results are reported as such, with CIs. Reruns or extra seeds
after seeing results are not allowed (see 7).

### PPO deadline (time rule, decided now)
If PPO-128 is not complete and checked by 12/20 12:00: H1-P is dropped, Holm runs over 3 tests
(0.0167, 0.025, 0.05) and H2 uses Q-table and DQN-128 only (df1 = 4). This depends only on time,
never on results. `analyze_study2.py --core qtable,dqn128` is used only in that case.

---------------------------------------------------------------------------------------------------

## 4. Exploratory questions (reported with uncorrected p and marked as exploratory)

| ID | Question | Data |
|---|---|---|
| E1 | View vs learning method: DQN-128c's role pattern (Welch's ANOVA), and role x learner tests vs Q-table and vs DQN-128. DQN-128c runs on machine B, the others on A | M2 |
| E2 | Shorter training: H1-type tests at the 10k and 25k snapshot windows | M4 |
| E3 | Per fighter: role means and H1-type test for each unseen fighter and for the Original | M2 per fighter, M3 |
| E4 | Within-learner tournament: H1-type test on T1 | T1 |
| E5 | Cross-learner tournament ("overall best bot"); design fixed before it runs; descriptive | after main runs |
| E6 | Fixed vs Evolved Champion, every learner: is the evolved one a stronger fighter but a worse teacher? | M2, M1, learner's training-fight lead |
| E7 | Genomes: do the evolving roles (Evolved Champion, Surpriser, Mentor, Pacer) evolve different genomes, and does that depend on the learner? | G1, G2 |
| E8 | Surprise as mechanism: does a run's average training TD error predict its M2, within each learner? | avg_td, M2 |
| E9 | Difficulty curve: is M2 best at medium training difficulty (inverted U)? | training-fight lead, M2 |
| E10 | Stability: late-training checkpoint jitter by role | metrics CSV |
| E11 | Leakage control: does a run's closest training genome to a test fighter predict its score vs that fighter? | genome log, M2 per fighter |
| E12 | Learning curves: S(t) = S_inf - (S_inf - S_0) exp(-t / tau) fitted per run to the 200 set-A checkpoints; S_inf and tau compared by role within each learner. M2 cell means split into learner, role and role x learner parts (hearts) | metrics, M2 |
| E13 | Ceiling check: share of runs above 9 hearts per cell | M2, M1 |
| E14 | Optional view-resolution sweep (section 9) | extra runs |
| E15 | Sensitivity: the 4 core tests repeated with ordinary ANOVA (assumes equal spreads) | M2 |
| E16 | Scale check for H2: if one learner is near the +10-heart ceiling, its role differences shrink, which alone can create an interaction. H2 repeated on M2 standardized within each learner (minus the learner's mean, divided by its pooled within-role SD), Welch-James | M2 |

Any E-result that is strong can be discussed, but the paper must call it exploratory.

---------------------------------------------------------------------------------------------------

## 5. Timeline and checks

Compute estimate (12 runs in parallel per machine): Q-table 180 runs ~3.5 h; DQN-128 180 runs
~7 days; PPO-128 and DQN-128c 180 runs each (times measured in pilot 4). Machine A: Q-table, then
DQN-128 (5 compared roles for all seeds first, Fixed Champion last). Machine B: PPO-128, then
DQN-128c. Core learners must be complete by 12/14 (PPO-128 by 12/20, see 3); DQN-128c
(exploratory) may run into the reserve period.
No role result of any learner is looked at until all core learners are complete and frozen (or the
12/20 PPO rule applies).

| Date | Step | Check (what may be looked at) |
|---|---|---|
| 11/29-11/30 | Write Study 2 code (new files only); Pacer test (6.2); smoke tests (6.1); PPO-128 added; capacity sweep stopped 11/30 | **Check 0:** 500-episode smoke test of every role x learner; files written; set A identical across runs (hash) |
| 11/30-12/1 | Pilots (seed 900, every cell): Q-table 50k episodes, DQN-128, DQN-128c and PPO-128 10k episodes. Pre-flight script: Study 1 code reproduction, same-seed repeat, behavior checks | **Check 2 (go/no-go):** run times, no crashes/NaN, Pacer not passive, genome log OK, auto final test OK, pre-flight rules pass. Role results NOT examined |
| 12/1 | Machine B: same files, repeat checks. Fix bugs found by the pilot (then redo pilot) | **Check 1:** plan frozen as v1.0 (date, code hashes, git hash) BEFORE the first main run |
| 12/1 | Start main runs on A and B | |
| ~12/2 | Q-table complete | **Check 3:** integrity only |
| PPO-128 complete (B) | | **Check 4:** integrity only |
| ~12/8 | DQN-128 complete (A) | **Check 5:** integrity only |
| all core learners complete (or 12/20 rule) | Within-learner tournaments (~1-2 h); data freeze (copy + hashes) | **Check 6:** data freeze; then run `analyze_study2.py` (core + exploratory) |
| DQN-128c complete (B) | Added to the exploratory results (E1) | integrity |
| after Check 6 | Cross-learner tournament (E5); optional section 9 if time allows | |
| to 12/31 | Reserve slot: fix-and-rerun only for a found bug (7) | |
| by 1/15 | Paper results final | |

Two machines (decided 11/30, before the main runs), split by LEARNER. Machine A (Intel Xeon
8370C, 16 threads): Q-table + DQN-128 (`run_study2.ps1 -Learners qtable,dqn128`). Machine B (AMD
EPYC 7763, 16 threads): PPO-128, then DQN-128c (`-Learners ppo128,dqn128c`). Every run of a learner
(all roles, all seeds) stays on one machine, so machine differences cannot favor any role within a
learner. H2 and E1 compare role patterns across machines; a machine difference acts like a
different random seed and shifts a whole learner, not single roles. This is stated in the paper.
Both: Python 3.12.10, numpy 2.5.3, torch 2.14.0+cpu. Cross-machine check (11/30; Mentor, seed 901,
1,000 episodes): Q-table metrics identical (same SHA-256); DQN-128c metrics differ (expected:
Intel vs AMD floating-point math in torch). Each run records host, CPU and package versions in
`_run_info.json`.
Machine B after the 11/30 bug fix: file hashes identical to machine A; pre-flight code checks
pass; DQN-128c Mentor s901 1,000 ep repeated on B gives the same metrics hash as B's first run
(E1147057...6898), so B repeats its own results.

Integrity checks are done by a script that prints only: completed runs per cell, minutes per run,
missing/NaN values, Pacer fight length and damage, eval-set hash. It never prints role averages.

Pre-flight (`study2_preflight.py`, Check 2; rules fixed 11/30 before the checks ran). All must
PASS before the first main run:
- Code: random starts cover distance 4-12 and all 8 directions/facings; eval sets A-D
  reproducible and distinct; DQN-128c input = one-hot of the Q-table box; Evolved Champion and
  Pacer rewards as defined; Evolved Champion starts with the Champion genome (pop 13); Randomizer
  draws a new genome each fight covering >= 90% of every range.
- Pilot (only PASS/FAIL printed, no role scores): pilot ran the current code; one eval-set
  version; settings as planned; snapshots and final-test rows complete; every learner learns, in
  4 checks fixed 11/30 (margins vs an untrained learner, which scores -10 hearts): (a) mean of the
  last 10% of checkpoints >= untrained + 3 hearts; (b) last 10% >= mean of the first 4
  checkpoints + 1 heart; (c) final test vs the Original (last snapshot window) >= untrained + 3
  hearts; (d) final test vs the 4 unseen fighters >= untrained + 1 heart. Only failing run tags
  and, per learner type, the smallest gain are printed (no role named);
  genome logs (Fixed Champion never changes; Mentor one genome per block that changes across
  blocks; Evolved Champion, Surpriser, Pacer switch within blocks and change; Randomizer new
  genome every fight); Mentor's set-B score recorded at every checkpoint; Surpriser's TD signal
  non-zero; Pacer not passive.
- Same seed twice gives identical files (Q-table Mentor s901 1,000 ep, metrics hash must also
  equal the 11/30 hash 9D28BB71; DQN-128 Evolved Champion s901 300 ep).
- `--final-eval-only` on copied snapshots reproduces the pilot's final test file exactly
  (one Q-table and one DQN-128c run).
- Study 1 code reproduction (an engineering check that the new code still runs Study 1's setup;
  not a Study 2 result), Fixed Champion with `--fixed-start`. Window = Study 1 mean +/- 3 x SD x
  sqrt(1/n + 1/15), from Study 1's 15 per-seed values. Q-table seeds 0-4 x 50k, mean M1 over all
  checkpoints: Study 1 -2.24 hearts (SD 0.93), window -3.69 to -0.80. DQN-128 seeds 0-1 x 10k,
  mean M1 over 40 checkpoints: Study 1 first 40 checkpoints +5.74 (SD 0.85), window +3.82 to +7.65.
- `tournament.py` and `analyze_study2.py` run on the pilot folder; >= 20 GB free disk.
Correction 11/30 (before any extra run): the first draft of the genome rule assumed Mentor and
Fixed Champion switch less than once per block; the trainer counts each block's first genome as a
switch and Mentor holds one genome per block by design (Study 1), so the rule was corrected to the
form above. No code was changed.
Bug found by pre-flight 11/30: `--fixed-start` crashed in `starts_hash` (start = None), so all 7
reproduction runs failed at start. Fixed in `study2_common.py` (fixed starts hash as
"fixed<N>"); random-start hashes are unchanged (sets A/B identical to the pilot's). The fix
changes the code hash of `study2_common.py`, so the pilot no longer matches the current code.
Decision 11/30: pilot redone with the fixed code (same seed 900, same settings) in
`runs_study2_pilot2`; Check 2 uses only this pilot. The first pilot (`runs_study2_pilot`) is kept
unchanged and not used. Pilot 2 shared the machine with the 7 reproduction runs (23 processes on
16 threads), so its run times are slower than main-run times; pilot 1 times are used for planning.
Decision 11/30, snapshot window (before any pilot-2 score was looked at): the stronger learning
checks, tried on pilot 1, failed (c)/(d) for 2 of 16 runs although their training curves passed.
Cause: the learner's checkpoint score swings a lot (Study 1 Q-table: mean change 7.1 hearts per
checkpoint, 30% of changes > 10 hearts; the current code's reproduction runs give the same
numbers), so a single 50k snapshot is close to a random draw from that swing. To see this, the
final-test rows of those 2 pilot-1 runs were looked at (one seed, never analyzed). On Study 1 data
(45 runs), the run-to-run wobble of a final score is 6.8 hearts (SD) for 1 snapshot, 3.2 for 5,
2.1 for 10 and 1.3 for 20. Chosen: 20 snapshots per budget, the 200 set-C starts split 10 per
snapshot (same number of test fights as before). Applies to M2, M3, M4 and the tournament, all
roles and learners alike. M1 is unchanged. Training is unchanged (saving does not use random
numbers); this is verified by comparing the new pilot's `_metrics.csv` files with pilot 2's.
Checked 11/30: Q-table Mentor s901 1,000 ep with the new code still gives metrics hash 9D28BB71.
Pilot redone again as `runs_study2_pilot3` (seed 900, same settings); pre-flight in
`runs_study2_preflight3`. The 7 Study 1 reproduction runs (pre-flight 2: Q-table -2.38 hearts,
DQN-128 +4.57, both inside their windows) only use training metrics, so they are copied, not rerun.
Run folders moved 11/30 to `runs/study2/<name>` (pilot, pilot2, pilot3, preflight2, preflight3,
pacer, ...); contents unchanged.
Pilot 4 (11/30, `runs/study2/pilot4`, pre-flight in `runs/study2/preflight4`): after PPO-128 was
added to the shared code, pilot redone with seed 900 for every cell, now including PPO-128 (10k)
and Fixed Champion for every learner. The Q-table repeat hash (9D28BB71) and the DQN-128c hash are
unchanged by the PPO code, so the 7 reproduction runs are again copied, not rerun.

---------------------------------------------------------------------------------------------------

## 6. Decisions fixed before the main runs (filled in on 12/1)

### 6.1 Learners
Chosen (11/30): core learners Q-table, DQN-128 and PPO-128. PPO-128 was added as a second
neural-network learner that learns in a different way (on-policy actor-critic instead of
value-based learning from a replay memory), so H2 is not only "table vs one network".
DQN-128c is exploratory (E1), run on machine B after PPO-128. Background: capacity sweep (4 seeds
per size at 50k episodes, 11/30, Study 1 setup): even DQN-8 (319 weights, fewer than the Q-table's
720 values) scored far above the Q-table, so network size alone looks unlikely to explain the
Q-table/DQN difference; DQN-128c tests the next candidate (what the learner sees). Its smoke test
passed.
Capacity sweep (Study 1 follow-up, exploratory): stopped 11/30 ~11:00 to free CPU cores (seeds 0-3
complete for every size and arm; seed 4 cut at 22k-42k, DQN-8 seed 5 at 9k-23k). Reported with the
4 complete seeds per size, plus all runs cut at a common episode count (22k); seeds per size stated.

### 6.2 Pacer version
Quick test: Q-table, 3 seeds (900-902), 10k episodes, versions A and B.
Measured over the second half of training (Pacer has adapted by then), averaged over the 3 seeds:
passive = more than 20% of training fights reach the time limit, or mean total damage per fight
below half a health bar. Pick the non-passive version with the smaller mean |HD|. If both are
passive, use B with penalty 2. The learner's score is not used for this choice.
Tools: `run_study2.ps1 -Learners qtable -Roles pacer -Seeds 900,901,902 -Episodes 10000
-PacerVariant A|B -OutDir runs/study2/pacer/A|B`, then `study2_check.py --dir ... --pacer`.
Result (11/29, second half): A passive in 3/3 seeds (timeouts 75-89%, damage 0.20-0.40 bars);
B ok in 3/3 (timeouts 6-14%, damage 1.31-1.43 bars, mean |HD| 0.53-0.57).
Chosen: B, penalty 1.0

### 6.3 Frozen values
- Frozen on: 2026-12-01 (plan v1.0)
- Eval seeds (sets A/B/C/D): 1001 / 2002 / 3003 / 4004 (`study2_common.SET_SEEDS`); eval-set hashes
  recorded in every run's `_run_info.json`: A `cb8a99d48b5f`, B `11cffe76c820`, C `f52ae5cb7d90`
- Start range: 4-12 blocks, random direction and facing (`study2_common.START_LO, START_HI`)
- Code hashes: SHA-256 of all 50 code files in `study2_v1.0_code_manifest.txt` (manifest SHA-256
  `0E740FD1C832D92B88813499E7986A9D54B70B2AA4D3521E851D52184411C00C`). Same files on machines A and B
  (B checked with `verify_machineB.ps1` on 12/1). Key files: `train_study2.py` `93428E41BED2`,
  `study2_common.py` `EC4BD2FE6938`, `analyze_study2.py` `82D8C91FAF8E`, `tournament.py`
  `CE5B51817591`, `run_study2.ps1` `CF78D6DEE39C`. Every main run stores its code hash in
  `_run_info.json` (`code_sha256`); the first main runs match the frozen code.
- Git: HEAD `6ff32bb3ad9746520c1a230125bafdfd7ea7980a`; the Study 2 files are not committed yet,
  so the file hashes above are the record.

---------------------------------------------------------------------------------------------------

## 7. Backup plans (triggers decided now, based only on practical problems)

| Trigger | Action |
|---|---|
| Bug found before main runs | Fix, redo pilot |
| Bug found during main runs | Fix, rerun ALL runs of affected cells (not selected seeds); log in Deviations |
| Q-table or DQN-128 projected to finish after 12/14 12:00 | Core analysis uses the seeds complete in every core cell at 12/14 12:00, minimum 20 per cell. Remaining runs continue and are reported as a sensitivity check |
| DQN-128 below 20 complete seeds on 12/14 | Move the rest to machine B or cloud; core analysis waits until 12/20 |
| PPO-128 not complete and checked by 12/20 12:00 | PPO deadline rule (section 3): 3 tests, H2 with Q-table and DQN-128 |
| Pacer passive in pilot 4 for any learner (pre-flight) | Decided before the freeze: Pacer dropped from all tests (4 roles, df1 = 3, 6 ranking pairs); logged |
| DQN-128c not finished by 12/20 | Report it with the seeds complete in every role at 12/20 (minimum 10), marked as such |
| Q-table and DQN-128 not complete and checked by 12/20, or a bug invalidates them | Study 2 reported as incomplete; the paper rests on Study 1 |
| Core results null | Report as is, with CIs. Still a valid JEI paper |
| Results mixed | Report each test with its Holm-adjusted p |

Not allowed (would invalidate the plan): rerunning or adding seeds because results are not
significant; changing the main measure (M2), the core tests, the core learners (except by the PPO
deadline rule), role definitions or seeds after Check 2; dropping outlier runs without a
pre-stated technical reason (crash, NaN, incomplete file).

---------------------------------------------------------------------------------------------------

## 8. Output files per run (for later exploratory work)

`<tag>_metrics.csv` (same columns as Study 1), `_behavior.csv` (opponent behavior),
`_learner_behavior.csv` (learner behavior during checks), `_genomes.csv` (per 250-episode block:
genome switches, mean genome, min/mean distance to each unseen fighter), `_train.csv` (training-fight
stats per block), `_genome.json` (best genome), snapshots (20 per budget, 60 per run),
`_final_eval.csv` (budget x snapshot x 5 fighters, with fights per row), `_run_info.json` (args,
git hash, timings, snapshot windows).
Tournament: `tournament_<learner>.csv`; cross-learner tournament file added after the main runs.

---------------------------------------------------------------------------------------------------

## 9. Optional extension: view-resolution sweep (only if time allows; exploratory, E14)

Not part of the core plan. Started only after Check 6 (data freeze), on spare CPU, and only
if all main runs are complete and checked. Nothing in sections 1-7 depends on it. If it is not
done, the paper mentions it as future work.

Question: does the best training opponent depend on how finely the learner sees the game?

| Item | Setting |
|---|---|
| Learners | Q-tables with 24, 48 (= current), 96, 192, 384 boxes: (distance steps x direction steps x charged 2) = 3x4, 3x8, 6x8, 6x16, 12x16 |
| Roles | The 5 compared roles |
| Seeds | 15 per cell (seeds 0-14), 50,000 episodes, same eval sets as the main study |
| Size | 5 x 5 x 15 = 375 Q-table runs (the 48-box cell can reuse the main Q-table runs, seeds 0-14, so 300 new) |
| Measure | M2 role means per box count (hearts) |
| Model (fixed before these runs start) | Role x box-count interaction (Welch-James, as H2); role means with 95% CI per box count; best role per box count. Descriptive, exploratory |
| Extra point | DQN-128c (48 boxes, DQN learner) shown on the same plot, not in the test |
| Check | Also shown at 10k and 25k snapshots (finer tables learn more slowly) |

Before coding: check whether any opponent's reward uses the learner's box index (Surpriser uses the
learner's TD error, which depends on the boxes; that is intended). New code goes in new files only.

---------------------------------------------------------------------------------------------------

## Deviations log
(date - change - reason - affected results)

- 2026-11-30 (before freeze, before any Study 2 role result was looked at): redesign. Study 2
  made standalone with literature-based hypotheses; 5 roles compared; PPO-128 added as third core
  learner, DQN-128c moved to exploratory; main measure changed from M1 to M2 (unseen fighters);
  9 directional tests replaced by 4 tests (H1-Q, H1-D, H1-P, H2) plus gated rankings.
  Reason: the research question is which training opponent produces the most effective bot.
  Affects: all core results (none existed yet).
- 2026-12-01 (pre-flight of pilot 4, before freeze, before any Study 2 role result was looked
  at): 4 PPO-128 pilot runs failed the rule "training curve: last 10% >= first 1,000 episodes +
  1 heart". The cause is a ceiling, not a failure to learn: pooled over all 6 PPO runs (no role
  looked at), the first 1,000 episodes already average +9.1 hearts of the +10 maximum (last 10%:
  +9.4). PPO-128 passes the other 3 learning rules (smallest gain over the untrained learner:
  curve +18.6, held-out +18.2, unseen +13.5 hearts). All other pre-flight checks passed. Accepted:
  main runs started (machine B: PPO-128, DQN-128c; machine A: Q-table, DQN-128). Main runs started
  before the v1.0 freeze; the freeze is done before any main-run data are looked at.
  Affects: none of the tests.
- 2026-12-01: plan frozen as v1.0 (6.3), a few hours after the main runs started (Check 1 in
  section 5 said before). No main-run file other than run counts and error logs was opened. The
  design and every analysis rule are the same as in v0.10. Affects: none of the tests.
- 2026-12-01 (after freeze v1.0): early look at Q-table results. After Check 3 (Q-table 180/180,
  integrity passed), the student asked to see the Q-table results before DQN-128 and PPO-128 were
  complete. Section 5 said no role result is looked at until all core learners are complete.
  The Q-table report (means, 95% CIs, H1-Q, ranking) was run on a copy of the Q-table files only;
  no DQN-128, PPO-128 or DQN-128c result was opened. No analysis rule, measure or test changed.
  From now on, every rerun / bug / machine / deadline decision follows section 7 exactly, with no
  judgment calls. The final H1-Q p-value is the one from the full analysis at Check 6 (Holm over
  all core tests). Affects: blinding of the remaining DQN-128 and PPO-128 decisions (reported).
- 2026-12-02 (after freeze v1.0): early look at PPO-128 results. After Check 4 (PPO-128 180/180,
  integrity passed on machine B, then copied to machine A with every file hash-checked), the
  student asked to see the PPO-128 results before DQN-128 was complete. Same procedure as the
  Q-table look: report (means, 95% CIs, H1-P, ranking) run on a copy of the PPO-128 files only;
  no DQN-128 or DQN-128c result was opened. No analysis rule, measure or test changed. PPO-128 is
  complete, so the PPO deadline rule no longer applies. The final H1-P p-value is the one from the
  full analysis at Check 6. Affects: blinding of the remaining DQN-128 decisions (reported).
- 2026-12-07 (after freeze v1.0): early look at DQN-128 results. After Check 5 (DQN-128 180/180,
  study2_check.py: no problems, 1 eval-set and 1 code version), the student asked to see the
  DQN-128 results in the same form as the Q-table and PPO-128 looks. Same procedure: report run on
  a hash-checked copy of the DQN-128 files only (runs/study2/peek_dqn128, no .pt files). All
  three core learners are complete, so no remaining run, rerun or deadline decision depends on it.
  No analysis rule, measure or test changed. The final H1-D p-value is the one from the full
  analysis at Check 6. Affects: none of the tests (reported). Same day, before the freeze: a
  descriptive preview figure (plot_study2_h1.py: training curves + M2 by role for the 3 core
  learners, same numbers as the three early looks) was drawn out of curiosity; not part of the
  planned analysis, no rule changed.
- 2026-12-07/08: Check 6. Within-learner tournaments (tournament.py, 8,550 pairs x 2 sides per
  learner, all rows present): Q-table 19:11-19:24, DQN-128 19:24-21:39, PPO-128 21:39-22:51 on
  12/7 (longer than the ~1-2 h estimate; no rule affected). Data freeze 12/8: runs/study2/main
  copied to runs/study2/freeze_v1 (37,085 files, 2.68 GB, every file SHA-256 identical to the
  source); manifest runs/study2/freeze_v1_manifest.txt, manifest SHA-256
  821f64c0a52255bbbc4733864b7f05e415ea7ab5dd62acd548bc4b4db8cdaf27. analyze_study2.py run on the
  frozen copy. DQN-128c (exploratory, E1) was still running on machine B at the freeze; it is
  added later as planned and does not enter any core test. Affects: none of the tests.
- 2026-12-08, E5 design fixed before it runs (cross-learner tournament, exploratory,
  descriptive only, no tests). Bots: the 540 core runs in runs/study2/freeze_v1 (Q-table,
  DQN-128, PPO-128 x all 6 roles incl. Fixed Champion x seeds 0-29), each = its final 50k
  snapshot window, as in E4. Pairing: bot i = k-th seed of its (learner, role); against every
  role R of every OTHER learner type it meets R's seeds at positions k .. k+9 (wrapping); each
  unordered pair played once. Fights: 20 starts from set D x 2 sides, fight k uses snapshot k of
  both bots (same env, starts and scoring as tournament.py). Score T2 = a bot's mean health lead
  (hearts) over all its cross-learner fights. Reported: learner x role table of T2 (mean, 95% CI),
  learner-vs-learner head-to-head matrix, best (learner, role) cell = "overall best bot", top 10
  single bots. Script tournament_cross.py; output runs/study2/e5_cross/. DQN-128c is not included
  (still running); it may be added later as a separate, labelled run.

