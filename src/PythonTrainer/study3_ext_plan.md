# Study 3 follow-up #1 - longer training (exploratory follow-up; plan written 2026-12-20 before any run)

Paper naming: this extends paper Study 2 (memory test, project files 'study3'). It is an
**exploratory follow-up**. It does not change H3 or its frozen 50k verdict (runs/study3/freeze_v1,
"not supported", D = +0.044, p = 0.86).

## 1. Question

Does the H3 comparison (the Evolved Champion - Mentor gap on the main measurement at memory 100,000
vs 5,000) come out differently after 100,000 training episodes instead of 50,000?

Reason (from the frozen data, exploratory): at memory 100,000 the gap was still shrinking during
training (10k / 25k / 50k: 1.99 / 1.75 / 1.03) because Mentor-trained runs kept improving, while at
5,000 the gap was flat (~1.0).

## 2. Design

- DQN-128, memory 100,000 and 5,000 x opponent Evolved Champion / Mentor = 4 groups.
- Seeds 30-89 (all 60 Study 3 main seeds, same precision as Study 3), 240 runs, 100,000 episodes each.
- Everything else identical to Study 3 (train_study3.py unchanged; only --episodes 100000 and
  --snapshots 10000,25000,50000,75000,100000). Machine A (Intel), 15 in parallel,
  launcher run_study3_ext.ps1, output runs/study3_ext/main.
- Memory 2,000 not included (decided 12/20, before any run): H3 uses only 100,000 vs 5,000; the time goes to 60 seeds instead.

## 3. Measures and analysis

- Main measurement at the 100k window (M2 at budget 100000); also the 50k and 75k windows.
- Same contrast as H3: D100k = gap(100,000) - gap(5,000) at the 100k window, Welch-James, 95% CI
  (analyze_study3.contrast). Reported as exploratory with its uncorrected p; no new hypothesis.
- Descriptive: the gap at 10k / 25k / 50k / 75k / 100k for each memory size; learning curves.

## 4. Integrity checks (before results are looked at)

- Equivalence (done 12/20): seed 30, memory 5,000, Mentor, --episodes 100000 --stop-after 2500 gave
  metrics, train, genomes and behavior files byte-identical to the frozen Study 3 run for all 2,500
  episodes. So each new run should reproduce its frozen run for the first 50,000 episodes.
- After all runs: 240/240 complete; manipulation check (buffer size) passes; and each run's
  50k-window main measurement equals its frozen Study 3 value (expected exactly).
- Then freeze to runs/study3_ext/freeze_v1 with a SHA-256 manifest, then analyse.

## 5. Blinding

Progress checks only (episode counts) until all 240 runs finish and pass the checks.

## 6. Timing

Study 3 runs averaged 10.9 h per 50,000 episodes; 100,000 episodes ~21.7 h per run; 240 runs at 15
in parallel = 24 million episodes (Study 3: 18 million in 264.8 h) -> ~15 days (expected finish ~1/4).

## Deviations log

(none yet)
