"""Final-policy robustness check: re-test every saved learner against several fixed evaluators.

The paper scores learners against one scripted evaluator (the w-tap rusher in env.step_eval). If
that evaluator happens to fight like one of the training opponents, the ranking could reflect
style similarity rather than learner quality. This script loads each run's FINAL saved policy
(no training, greedy, frozen) and plays it against four evaluator styles:

    wtap      : the paper's evaluator (env.step_eval) -- sprints straight in, full-charge hits,
                1-tick w-tap sprint reset
    defensive : keeps ~4 blocks away, backs off when closed on, retreats out of reach to recharge,
                only swings at full charge
    strafer   : circle-strafes at ~3 blocks with long strafe runs and frequent jumps, full-charge
                hits
    beginner  : sloppy aim, hesitant (frequent pauses), swings early at partial charge
    aggressive: rushes to point-blank range, never backs off, swings whenever it can (no waiting
                for full charge)

The evaluator settings below are FIXED before looking at any learner results and must not be
tuned afterwards. Every learner sees the same evaluator seed and environment seed, so all arms
face identical randomness.

    python robustness_eval.py --sanity
    python robustness_eval.py --qtable-dir <dir> --dqn-dir <dir> --out <dir>
"""

import argparse
import csv
import math
import os
import random
import time
from multiprocessing import Pool

from environment import DuelEnv, MAX_HEALTH, NUM_ACTIONS, OBS_DIM
from core.opponents import ParameterizedFSM
from h1_average_score import mean, std, ttest

EVAL_SEED = 12345
OPPONENTS = ["champion", "teacher", "improve"]
OPP_LABEL = {"champion": "Champion", "teacher": "TD-Max", "improve": "Improvement"}
EVALUATORS = ["wtap", "defensive", "strafer", "beginner", "aggressive"]
PAIRS = [("teacher", "champion"), ("improve", "champion"), ("improve", "teacher")]


def make_evaluator(name):
    """Returns None for the paper's built-in w-tap evaluator, else a fixed ParameterizedFSM."""
    if name == "wtap":
        return None
    if name == "defensive":
        return ParameterizedFSM(name="defensive", seed=EVAL_SEED,
                                preferred_distance=4.0, band=0.5, attack_prob=0.8,
                                retreat_prob=0.7, strafe_prob=0.1, strafe_ticks=4,
                                jump_prob=0.02, wait_for_charge=True, stap_ticks=3, bait=True)
    if name == "strafer":
        return ParameterizedFSM(name="strafer", seed=EVAL_SEED,
                                preferred_distance=3.0, band=0.75, attack_prob=0.9,
                                retreat_prob=0.1, strafe_prob=0.6, strafe_ticks=10,
                                jump_prob=0.05, wait_for_charge=True, stap_ticks=1)
    if name == "beginner":
        return ParameterizedFSM(name="beginner", seed=EVAL_SEED,
                                preferred_distance=2.5, band=0.75, attack_prob=0.15,
                                retreat_prob=0.2, strafe_prob=0.1, strafe_ticks=4,
                                jump_prob=0.05, pause_prob=0.1, pause_ticks=10,
                                aim_tol=0.5, wait_for_charge=False)
    if name == "aggressive":
        return ParameterizedFSM(name="aggressive", seed=EVAL_SEED,
                                preferred_distance=1.5, band=0.5, attack_prob=1.0,
                                retreat_prob=0.0, strafe_prob=0.0, strafe_ticks=4,
                                jump_prob=0.02, wait_for_charge=False, stap_ticks=0)
    raise ValueError(name)


def play(policy, evaluator_name, episodes):
    """policy(env) -> action for bot1. Returns health_diff / win_rate / avg_steps."""
    env = DuelEnv(max_steps=1200, seed=EVAL_SEED, time_penalty=0.0, reward_mode="discrete")
    foe = make_evaluator(evaluator_name)
    wins = 0
    hdiff = 0.0
    steps = 0
    for _ in range(episodes):
        env.reset()
        if foe is not None:
            foe.reset()
        done = False
        while not done:
            a = policy(env)
            if foe is None:
                _, _, done, _ = env.step_eval(a)
            else:
                _, _, done, _ = env.step_against(a, foe)
            steps += 1
        if env.bot2.health <= 0 < env.bot1.health:
            wins += 1
        hdiff += (max(0.0, env.bot1.health) - max(0.0, env.bot2.health)) / MAX_HEALTH
    return {"health_diff": hdiff / episodes, "win_rate": wins / episodes,
            "avg_steps": steps / episodes}


def qtable_policy(path):
    from core.tabular import TabularQLearner
    learner = TabularQLearner(DuelEnv.NUM_STATES, NUM_ACTIONS)
    learner.load(path)
    table = learner.table
    return lambda env: table.best_action(env.state_index(env.bot1, env.bot2))


def dqn_policy(path):
    import torch
    from dqn import DQNAgent
    torch.set_num_threads(1)
    agent = DQNAgent(OBS_DIM, NUM_ACTIONS, device=torch.device("cpu"))
    agent.load(path)
    return lambda env: agent.act(env._observe(env.bot1, env.bot2), greedy=True)


def run_job(job):
    learner, opp, seed, path, episodes, evaluators = job
    policy = qtable_policy(path) if learner == "qtable" else dqn_policy(path)
    rows = []
    for ev in evaluators:
        m = play(policy, ev, episodes)
        rows.append({"learner": learner, "opponent": opp, "seed": seed, "evaluator": ev, **m})
    return rows


def sanity(episodes):
    """Check the evaluators are not degenerate, using NON-learner baselines only (no results)."""
    rng = random.Random(0)
    fsm = ParameterizedFSM.teacher(seed=1)
    baselines = {
        "random actions": lambda env: rng.randrange(NUM_ACTIONS),
        "teacher FSM preset": lambda env: fsm.act(env, env.bot1, env.bot2),
    }
    for name, policy in baselines.items():
        for ev in EVALUATORS:
            m = play(policy, ev, episodes)
            print(f"{name:20s} vs {ev:10s}  hdiff={m['health_diff']:+.3f}  "
                  f"win={m['win_rate']:.2f}  avg_steps={m['avg_steps']:.0f}")


def summarize(rows, out_dir):
    lines = []
    for learner in ("qtable", "dqn"):
        lines.append(f"\n=== {learner.upper()} (final policy, health_diff, mean +- SE) ===")
        for ev in EVALUATORS:
            vals = {o: [r["health_diff"] for r in rows
                        if r["learner"] == learner and r["opponent"] == o and r["evaluator"] == ev]
                    for o in OPPONENTS}
            wr = {o: mean([r["win_rate"] for r in rows
                           if r["learner"] == learner and r["opponent"] == o and r["evaluator"] == ev])
                  for o in OPPONENTS}
            parts = [f"{OPP_LABEL[o]} {mean(v):+.3f}+-{std(v) / math.sqrt(len(v)):.3f} (win {wr[o]:.2f})"
                     for o, v in vals.items()]
            lines.append(f"{ev:10s} n={len(vals['champion'])}: " + " | ".join(parts))
            for a, b in PAIRS:
                t, df, p = ttest(vals[a], vals[b])
                lines.append(f"    {OPP_LABEL[a]} vs {OPP_LABEL[b]}: "
                             f"delta={mean(vals[a]) - mean(vals[b]):+.3f}  t={t:.2f}  df={df:.1f}  p={p:.4g}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "robustness_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtable-dir", help="folder with <opponent>_s<seed>_ep<episodes>.csv")
    ap.add_argument("--dqn-dir", help="folder with <dqn-prefix><opponent>_s<seed>_ep<episodes>.pt")
    ap.add_argument("--dqn-prefix", default="dqn_mt_")
    ap.add_argument("--train-episodes", type=int, default=50000)
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=200, help="games per learner per evaluator")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="robustness")
    ap.add_argument("--sanity", action="store_true",
                    help="only check the evaluators against non-learner baselines")
    ap.add_argument("--evaluators", nargs="+", choices=EVALUATORS, default=EVALUATORS)
    args = ap.parse_args()
    EVALUATORS[:] = args.evaluators

    if args.sanity:
        sanity(args.episodes)
        return
    if not args.qtable_dir or not args.dqn_dir:
        ap.error("--qtable-dir and --dqn-dir are required")

    jobs = []
    for opp in OPPONENTS:
        for s in range(args.seeds):
            stem = f"{opp}_s{s}_ep{args.train_episodes}"
            jobs.append(("qtable", opp, s, os.path.join(args.qtable_dir, stem + ".csv"),
                         args.episodes, args.evaluators))
            jobs.append(("dqn", opp, s, os.path.join(args.dqn_dir, args.dqn_prefix + stem + ".pt"),
                         args.episodes, args.evaluators))
    missing = [j[3] for j in jobs if not os.path.exists(j[3])]
    if missing:
        raise SystemExit("missing checkpoints:\n" + "\n".join(missing))

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows.extend(r)
            print(f"[{i}/{len(jobs)}] {r[0]['learner']} {r[0]['opponent']} s{r[0]['seed']} "
                  f"done ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["learner"], r["opponent"], r["seed"], EVALUATORS.index(r["evaluator"])))
    with open(os.path.join(args.out, "robustness_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows, args.out)


if __name__ == "__main__":
    main()
