"""Study 2 trainer: one learner (Q-table, DQN or PPO) trained against one role, then tested.

    python train_study2.py --learner qtable --role mentor --seed 0
    python train_study2.py --learner dqn --hidden 16 --role pacer --seed 3 --pacer-variant B
    python train_study2.py --learner ppo --hidden 128 --role surpriser --seed 0

Same learner settings as Study 1 (train_tabular.py defaults; train_dqn.py --match-tabular).
Differences from Study 1, all fixed in study2_analysis_plan.md:
  - random start positions (4-12 blocks apart, random facing) in training and evaluation
  - checkpoint evaluation uses fixed set A in its own env, so every run sees the same fights
  - Mentor's reward uses a separate fixed set B
  - frozen snapshots at the last --snapshot-window checkpoints before each budget in
    --snapshots; at the end each window is tested vs all 5 fighters on fixed set C, the
    --final-episodes starts split evenly over the window's snapshots (oldest snapshot first)
Outputs in --out-dir (tag = <learner>_<role>_s<seed>_ep<episodes>):
  _metrics.csv            checkpoint evaluation (Study 1 columns + timeout_rate, mentor_b_hd)
  _train.csv              training-fight stats per block (vs the role)
  _behavior.csv           role's behavior per block
  _learner_behavior.csv   learner's behavior during checkpoint evaluation
  _genomes.csv            genomes the role used per block + distance to each unseen fighter
  _genome.json            best genome at the end (evolving roles)
  _ep<N>.csv / .pt        snapshots
  _final_eval.csv         budget x snapshot x fighter results (written last = run complete)
  _run_info.json          arguments, git hash, code hashes, eval-set hashes, timing
"""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from collections import deque

import numpy as np

from environment import DuelEnv, MAX_HEALTH, NUM_ACTIONS
import study2_common as sc

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_FILES = ["train_study2.py", "study2_common.py", "core/study2_opponents.py",
              "core/opponents.py", "core/tabular.py", "environment.py", "dqn.py",
              "robustness_eval.py", "train_dqn.py", "train_tabular.py"]
# extra files hashed only for runs of that learner (so changing them does not change the others' hashes)
LEARNER_FILES = {"ppo": ["ppo/ppo_agent.py", "ppo/ppo_learner.py"]}


# ------------------------------------------------------------------ learners
class QTableLearner:
    ext = "csv"

    def __init__(self, seed):
        from core.tabular import TabularQLearner
        self.q = TabularQLearner(DuelEnv.NUM_STATES, NUM_ACTIONS, seed=seed)

    def begin(self, env):
        pass

    def act(self, env):
        self._s = env.state_index(env.bot1, env.bot2)
        self._a = self.q.act(self._s)
        return self._a

    def learn(self, env, r, done):
        s2 = env.state_index(env.bot1, env.bot2)
        return self.q.observe(self._s, self._a, r, s2, float(done))

    def end_episode(self):
        self.q.decay_epsilon()

    def policy(self):
        return lambda env, me, opp: self.q.act(env.state_index(me, opp), greedy=True)

    def save(self, path):
        self.q.save(path, deploy_safe=True)   # same as Study 1's saved tables


class DQNLearner:
    ext = "pt"

    def __init__(self, seed, hidden, threads, coarse=False, train_every=4):
        import torch
        from dqn import DQNAgent
        from train_dqn import td_error
        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        self._td_error = td_error
        self.obs = sc.obs_fn(coarse)
        self.agent = DQNAgent(sc.obs_dim(coarse), NUM_ACTIONS, lr=1e-3, eps_decay=0.9995,
                              hidden=hidden, device=torch.device("cpu"))
        self.train_every = train_every
        self.tick = 0

    def begin(self, env):
        self._obs = self.obs(env, env.bot1, env.bot2)

    def act(self, env):
        self._a = self.agent.act(self._obs)
        return self._a

    def learn(self, env, r, done):
        obs2 = self.obs(env, env.bot1, env.bot2)
        d = float(done)
        self.agent.remember(self._obs, self._a, r, obs2, d)
        td = self._td_error(self.agent, self._obs, self._a, r, obs2, d)
        self.tick += 1
        if self.tick % self.train_every == 0:
            self.agent.learn()
        self._obs = obs2
        return td

    def end_episode(self):
        self.agent.decay_epsilon()

    def policy(self):
        obs = self.obs
        return lambda env, me, opp: self.agent.act(obs(env, me, opp), greedy=True)

    def save(self, path):
        self.agent.save(path)


# ------------------------------------------------------------------ helpers
def git_info():
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--", "."))}


def _pkg_version(name):
    from importlib.metadata import version, PackageNotFoundError
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def code_hashes(learner=None):
    out = {}
    for rel in CODE_FILES + LEARNER_FILES.get(learner, []):
        with open(os.path.join(HERE, rel), "rb") as f:
            out[rel] = hashlib.sha256(f.read()).hexdigest()[:12]
    return out


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def append_row(path, values):
    with open(path, "a", encoding="utf-8") as f:
        f.write(",".join(values) + "\n")


def fmt(v):
    return f"{v:.6f}" if isinstance(v, float) else str(v)


def snapshot_windows(budgets, window, eval_every):
    """{budget: [checkpoint episodes]}: the last `window` checkpoints up to each budget."""
    return {b: [b - k * eval_every for k in range(window - 1, -1, -1)] for b in budgets}


def final_eval(args, tag, windows, set_c):
    rows = ["budget,snapshot_ep,fighter,n_fights,health_diff,win_rate,dmg_ratio,avg_steps,"
            "timeout_rate"]
    for budget, eps in windows.items():
        per = len(set_c) // len(eps)
        for k, n in enumerate(eps):
            path = os.path.join(args.out_dir,
                                f"{tag}_ep{n}.{'csv' if args.learner == 'qtable' else 'pt'}")
            policy = sc.load_policy(path, args.learner, args.hidden, args.input == "coarse")
            starts = set_c[k * per:(k + 1) * per]
            for fighter in sc.FIGHTERS:
                m = sc.run_fights(policy, fighter, starts, sc.SET_SEEDS["C"])
                rows.append(f"{budget},{n},{fighter},{per},{m['health_diff']:.6f},"
                            f"{m['win_rate']:.6f},{m['dmg_ratio']:.6f},{m['avg_steps']:.3f},"
                            f"{m['timeout_rate']:.6f}")
        print(f"  [final {budget}] {len(eps)} snapshots x {per} fights x {len(sc.FIGHTERS)} fighters")
    out = os.path.join(args.out_dir, f"{tag}_final_eval.csv")
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    os.replace(out + ".tmp", out)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", choices=["qtable", "dqn", "ppo"], required=True)
    ap.add_argument("--hidden", type=int, default=128, help="DQN/PPO neurons per hidden layer")
    ap.add_argument("--input", choices=["full", "coarse"], default="full",
                    help="DQN/PPO input: full = 13 exact numbers; coarse = one-hot of the Q-table's "
                         "48 boxes (learner name gets a 'c', e.g. dqn128c)")
    ap.add_argument("--role", choices=sc.ROLES, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=50000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-episodes", type=int, default=50, help="fights in sets A and B")
    ap.add_argument("--final-episodes", type=int, default=200, help="fights in set C")
    ap.add_argument("--snapshots", default="10000,25000,50000",
                    help="training budgets at which the learner is finally tested (the last "
                         "episode is always added)")
    ap.add_argument("--snapshot-window", type=int, default=20,
                    help="checkpoints saved and tested per budget (the last N up to it); "
                         "--final-episodes is split evenly over them")
    ap.add_argument("--fixed-start", action="store_true",
                    help="Study 1's fixed start positions instead of random starts")
    ap.add_argument("--start-lo", type=float, default=sc.START_LO)
    ap.add_argument("--start-hi", type=float, default=sc.START_HI)
    ap.add_argument("--pacer-variant", choices=["A", "B"], default="B")
    ap.add_argument("--pacer-penalty", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1, help="torch threads (DQN/PPO)")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--out-dir", default=os.path.join("runs", "study2", "main"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--final-eval-only", action="store_true",
                    help="skip training; (re)run the final test on this run's saved snapshots")
    args = ap.parse_args()

    if args.learner == "qtable" and args.input != "full":
        ap.error("--input coarse is for --learner dqn/ppo (the Q-table always uses the 48 boxes)")
    lname = sc.learner_name(args.learner, args.hidden, args.input == "coarse")
    tag = args.tag or f"{lname}_{args.role}_s{args.seed}_ep{args.episodes}"
    os.makedirs(args.out_dir, exist_ok=True)
    p = lambda suffix: os.path.join(args.out_dir, f"{tag}{suffix}")

    budgets = sorted({int(x) for x in args.snapshots.split(",") if x.strip()
                      and int(x) <= args.episodes} | {args.episodes})
    windows = snapshot_windows(budgets, args.snapshot_window, args.eval_every)
    snapshots = sorted({n for eps in windows.values() for n in eps})
    if args.snapshot_window < 1 or args.final_episodes % args.snapshot_window:
        ap.error("--final-episodes must be a multiple of --snapshot-window")
    if min(snapshots) < 1 or (args.snapshot_window > 1 and any(b % args.eval_every for b in budgets)):
        ap.error("each budget must be a checkpoint with --snapshot-window checkpoints before it")
    if len(snapshots) != sum(len(e) for e in windows.values()):
        ap.error("snapshot windows overlap")
    lo, hi = args.start_lo, args.start_hi
    if args.fixed_start:
        set_a, set_b = [None] * args.eval_episodes, [None] * args.eval_episodes
        set_c = [None] * args.final_episodes
    else:
        set_a = sc.make_starts("A", args.eval_episodes, lo, hi)
        set_b = sc.make_starts("B", args.eval_episodes, lo, hi)
        set_c = sc.make_starts("C", args.final_episodes, lo, hi)

    if args.final_eval_only:
        final_eval(args, tag, windows, set_c)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.learner == "qtable":
        learner = QTableLearner(args.seed)
    elif args.learner == "ppo":
        from ppo.ppo_learner import PPOLearner
        learner = PPOLearner(args.seed, args.hidden, args.threads, args.input == "coarse")
    else:
        learner = DQNLearner(args.seed, args.hidden, args.threads, args.input == "coarse")
    env = DuelEnv(seed=args.seed, **sc.ENV_KWARGS)
    start_rng = random.Random(args.seed + 3_000_003)
    opp = sc.make_role(args.role, args.seed, args.pacer_variant, args.pacer_penalty)
    surprise_fb = getattr(opp, "feedback", None)
    fight_fb = getattr(opp, "episode_result", None)
    improve_fb = getattr(opp, "improvement_feedback", None)

    info = {"tag": tag, "args": vars(args), "learner": lname, "snapshots": snapshots,
            "windows": {str(b): eps for b, eps in windows.items()},
            "git": git_info(), "code_sha256": code_hashes(args.learner),
            "eval_sets": {"A": sc.starts_hash(set_a), "B": sc.starts_hash(set_b),
                          "C": sc.starts_hash(set_c), "seeds": sc.SET_SEEDS},
            "python": platform.python_version(), "host": platform.node(),
            "packages": {k: _pkg_version(k) for k in ("numpy", "torch")},
            "cpu": platform.processor(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": None}
    write_json(p("_run_info.json"), info)

    # ---- output files
    nk, bk, fk = sc.NUMERIC_GENOME_KEYS, list(sc.AdaptiveTeacher.BOOL_PARAMS), sc.UNSEEN_FIGHTERS
    headers = {
        "_metrics.csv": "episode,avg_td,health_diff,hdiff_ema,hdiff_best,win_rate,dmg_ratio,"
                        "avg_steps,timeout_rate,mentor_b_hd",
        "_train.csv": "episode,health_diff,abs_health_diff,win_rate,timeout_rate,"
                      "total_damage,avg_steps,avg_td",
        "_behavior.csv": "episode," + ",".join(sc.BEHAVIOR_KEYS),
        "_learner_behavior.csv": "episode," + ",".join(sc.BEHAVIOR_KEYS),
        "_genomes.csv": "episode,switches," + ",".join(f"mean_{k}" for k in nk + bk) + ","
                        + ",".join(f"min_dist_{f}" for f in fk) + ","
                        + ",".join(f"mean_dist_{f}" for f in fk),
    }
    for suffix, header in headers.items():
        with open(p(suffix), "w", encoding="utf-8") as f:
            f.write(header + "\n")

    def new_block():
        return {"n": 0, "hd": 0.0, "abs": 0.0, "win": 0, "to": 0, "dmg": 0.0, "steps": 0,
                "beh": {k: 0.0 for k in sc.BEHAVIOR_KEYS}, "beh_n": 0, "switches": 0,
                "g": {k: 0.0 for k in nk + bk}, "dmin": {f: 1e9 for f in fk},
                "dsum": {f: 0.0 for f in fk}}

    blk = new_block()
    prev_genome = None
    recent_td = deque(maxlen=5000)
    policy = learner.policy()
    prev_b = (sc.run_fights(policy, "wtap", set_b, sc.SET_SEEDS["B"])["health_diff"]
              if improve_fb is not None else None)
    hdiff_ema, hdiff_best = None, -1e9
    t0 = time.time()
    print(f"[run] {tag}  pacer={args.pacer_variant if args.role == 'pacer' else '-'}  "
          f"starts={'fixed' if args.fixed_start else f'{lo}-{hi}'}  snapshots={snapshots}")

    for ep in range(args.episodes):
        env.reset()
        if not args.fixed_start:
            sc.place(env, sc.sample_start(start_rng, lo, hi))
        opp.reset()
        g = sc.current_genome(opp)
        if g is not prev_genome:
            blk["switches"] += 1
            prev_genome = g
            dists = {f: sc.genome_distance(g, sc.FIGHTER_GENOMES[f]) for f in fk}
        for k in nk + bk:
            blk["g"][k] += float(g[k])
        for f in fk:
            blk["dmin"][f] = min(blk["dmin"][f], dists[f])
            blk["dsum"][f] += dists[f]

        learner.begin(env)
        done = False
        dmg = 0.0
        steps = 0
        while not done:
            a = learner.act(env)
            _, r, done, step_info = env.step_against(a, opp)
            td = learner.learn(env, r, done)
            recent_td.append(td)
            if surprise_fb is not None:
                surprise_fb(td)
            dmg += step_info["dmg_dealt"] + step_info["dmg_taken"]
            steps += 1
        learner.end_episode()

        h1, h2 = env.bot1.health, env.bot2.health
        hd = (max(0.0, h1) - max(0.0, h2)) / MAX_HEALTH
        timed_out = h1 > 0 and h2 > 0
        if fight_fb is not None:
            fight_fb(hd, dmg, timed_out)

        blk["n"] += 1
        blk["hd"] += hd
        blk["abs"] += abs(hd)
        blk["win"] += int(h2 <= 0 < h1)
        blk["to"] += int(timed_out)
        blk["dmg"] += dmg / MAX_HEALTH
        blk["steps"] += steps
        bs = opp.behavior_summary()
        for k in sc.BEHAVIOR_KEYS:
            if k in bs:
                blk["beh"][k] += float(bs[k])
        blk["beh_n"] += 1

        if (ep + 1) % args.log_every == 0:
            print(f"ep {ep+1:6d}  avg_td={np.mean(recent_td):7.3f}  "
                  f"{(ep + 1) / (time.time() - t0):.1f} ep/s")

        if (ep + 1) in snapshots:
            learner.save(p(f"_ep{ep + 1}.{learner.ext}"))

        if (ep + 1) % args.eval_every == 0:
            m = sc.run_fights(policy, "wtap", set_a, sc.SET_SEEDS["A"], track_behavior=True)
            hd_a = m["health_diff"]
            b_hd = ""
            if improve_fb is not None:
                b = sc.run_fights(policy, "wtap", set_b, sc.SET_SEEDS["B"])["health_diff"]
                improve_fb(b - prev_b)
                prev_b, b_hd = b, f"{b:.6f}"
            hdiff_ema = hd_a if hdiff_ema is None else 0.3 * hd_a + 0.7 * hdiff_ema
            hdiff_best = max(hdiff_best, hd_a)
            avg_td = float(np.mean(recent_td)) if recent_td else 0.0
            e = str(ep + 1)
            append_row(p("_metrics.csv"), [e, fmt(avg_td), fmt(hd_a), fmt(hdiff_ema),
                                           fmt(hdiff_best), fmt(m["win_rate"]),
                                           fmt(m["dmg_ratio"]), f"{m['avg_steps']:.3f}",
                                           fmt(m["timeout_rate"]), b_hd])
            append_row(p("_learner_behavior.csv"),
                       [e] + [fmt(m["behavior"][k]) for k in sc.BEHAVIOR_KEYS])
            n = blk["n"]
            append_row(p("_train.csv"), [e, fmt(blk["hd"] / n), fmt(blk["abs"] / n),
                                         fmt(blk["win"] / n), fmt(blk["to"] / n),
                                         fmt(blk["dmg"] / n), f"{blk['steps'] / n:.3f}",
                                         fmt(avg_td)])
            append_row(p("_behavior.csv"),
                       [e] + [fmt(blk["beh"][k] / max(blk["beh_n"], 1)) for k in sc.BEHAVIOR_KEYS])
            append_row(p("_genomes.csv"),
                       [e, str(blk["switches"])] + [fmt(blk["g"][k] / n) for k in nk + bk]
                       + [fmt(blk["dmin"][f]) for f in fk]
                       + [fmt(blk["dsum"][f] / n) for f in fk])
            print(f"  [eval A] hdiff={hd_a:+.3f}  ema={hdiff_ema:+.3f}  win={m['win_rate']:.0%}  "
                  f"| train: hd={blk['hd'] / n:+.3f} timeouts={blk['to'] / n:.0%} "
                  f"dmg={blk['dmg'] / n:.2f}")
            blk = new_block()
            prev_genome = None   # count the first genome of each block as a switch

    export = getattr(opp, "export_genome", None)
    if export is not None:
        export(p("_genome.json"))
    train_min = (time.time() - t0) / 60.0
    final_eval(args, tag, windows, set_c)
    info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                train_minutes=round(train_min, 2),
                total_minutes=round((time.time() - t0) / 60.0, 2))
    write_json(p("_run_info.json"), info)
    print(f"Done {tag}: train {train_min:.1f} min, total {info['total_minutes']:.1f} min")


if __name__ == "__main__":
    main()
