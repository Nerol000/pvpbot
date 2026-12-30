"""Follow-up #2 (target_plan.md): train_study3.py with a different target-network refresh interval.

    python train_target.py --target-sync 1 --buffer 100000 --role mentor --seed 90 --out-dir runs/target/ts1

Every argument except --target-sync is passed unchanged to train_study3.py (which is NOT modified). The
wrapper only changes DQNAgent's target_sync (normal 1000 = the target network is refreshed every 1,000
learning steps; 1 = refreshed every step, i.e. effectively no separate target network). With
--target-sync 1000 the run is identical to train_study3.py. Writes <tag>_target_info.json (the value used,
this file's hash) next to the run's other files.
"""

import argparse
import hashlib
import json
import os
import sys

import dqn

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--target-sync", type=int, required=True)
ts, rest = ap.parse_known_args()
if ts.target_sync < 1:
    sys.exit("--target-sync must be >= 1")

_Agent = dqn.DQNAgent
used = []


class TargetSyncAgent(_Agent):
    def __init__(self, *a, **kw):
        kw["target_sync"] = ts.target_sync
        super().__init__(*a, **kw)
        used.append(self.target_sync)


dqn.DQNAgent = TargetSyncAgent          # train_study2.DQNLearner imports DQNAgent at construction time

import train_study3  # noqa: E402

sys.argv = [sys.argv[0]] + rest
run = argparse.ArgumentParser(add_help=False)
for k in ("--buffer", "--seed", "--episodes"):
    run.add_argument(k, type=int, default=50000 if k == "--episodes" else None)
run.add_argument("--role")
run.add_argument("--out-dir", default=os.path.join("runs", "study3", "main"))
r, _ = run.parse_known_args(rest)
tag = f"dqn128_b{r.buffer}_{r.role}_s{r.seed}_ep{r.episodes}"
train_study3.main()

with open(os.path.abspath(__file__), "rb") as f:
    own = hashlib.sha256(f.read()).hexdigest()
done = os.path.exists(os.path.join(r.out_dir, tag + "_final_eval.csv"))
with open(os.path.join(r.out_dir, tag + "_target_info.json"), "w", encoding="utf-8") as f:
    json.dump({"tag": tag, "target_sync": ts.target_sync, "agents_built_with": used, "finished": done,
               "train_target_sha256": own}, f, indent=2)
