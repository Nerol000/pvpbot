"""Study 3 (memory test) trainer: Study 2's DQN-128 training with one change -- the size of DQN's
replay memory -- plus checkpoint / resume so a machine restart does not lose a run.

    python train_study3.py --buffer 100000 --role evolved_champion --seed 30
    python train_study3.py --buffer 5000 --role mentor --seed 31 --episodes 10000 --out-dir runs/study3/pilot

The training loop is train_study2.main() for --learner dqn --hidden 128 (same order of every step
and random number), with the replay buffer replaced right after the agent is built (no random
numbers used) and a full checkpoint every --ckpt-every episodes (learner incl. memory and
optimizer, env, opponent, start RNG, global random / numpy / torch RNG states, running values).
If <tag>_resume.pkl exists, the run continues from it after cutting the CSV outputs back to the
checkpoint, so a resumed run writes the same files as an uninterrupted one. Checks (plan section
4): --buffer 100000 gives files byte-identical to train_study2.py; a killed and resumed run gives
files byte-identical to an uninterrupted one. Study 2 files are not changed.
Tag: dqn128_b<buffer>_<role>_s<seed>_ep<episodes>. Extra output: <tag>_study3_info.json (buffer
size, largest number of transitions held -- manipulation check -- resumes, this file's hash).
"""

import argparse
import hashlib
import json
import os
import pickle
import platform
import random
import time
from argparse import Namespace
from collections import deque

import numpy as np
import torch

import study2_common as sc
import train_study2 as t2
from dqn import ReplayBuffer
from environment import DuelEnv, MAX_HEALTH

HERE = os.path.dirname(os.path.abspath(__file__))
ROLES = ["evolved_champion", "mentor", "randomizer"]   # randomizer: pilot only (plan section 6)
CSVS = ["_metrics.csv", "_train.csv", "_behavior.csv", "_learner_behavior.csv", "_genomes.csv"]


def own_hash():
    with open(os.path.join(HERE, "train_study3.py"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def save_ckpt(path, state):
    with open(path + ".tmp", "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)


def cut_csv(path, last_ep):
    """Keep the header and the complete rows with episode <= last_ep (rows written after the
    checkpoint, and a row cut short by a crash, are dropped)."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    ncol = len(lines[0].split(","))
    keep = lines[:1] + [l for l in lines[1:] if l and len(l.split(",")) == ncol
                        and int(l.split(",")[0]) <= last_ep]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(keep) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", type=int, required=True, help="replay memory size (transitions)")
    ap.add_argument("--role", choices=ROLES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=50000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--final-episodes", type=int, default=200)
    ap.add_argument("--snapshots", default="10000,25000,50000")
    ap.add_argument("--snapshot-window", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=2500, help="checkpoint interval (episodes)")
    ap.add_argument("--stop-after", type=int, default=0, help="test only: exit after N episodes")
    ap.add_argument("--out-dir", default=os.path.join("runs", "study3", "main"))
    args = ap.parse_args()
    if args.buffer < 128:
        ap.error("--buffer must be at least the batch size (128)")
    if args.ckpt_every % args.eval_every:
        ap.error("--ckpt-every must be a multiple of --eval-every")

    tag = f"dqn128_b{args.buffer}_{args.role}_s{args.seed}_ep{args.episodes}"
    os.makedirs(args.out_dir, exist_ok=True)
    p = lambda suffix: os.path.join(args.out_dir, f"{tag}{suffix}")
    lo, hi = sc.START_LO, sc.START_HI

    budgets = sorted({int(x) for x in args.snapshots.split(",") if x.strip()
                      and int(x) <= args.episodes} | {args.episodes})
    windows = t2.snapshot_windows(budgets, args.snapshot_window, args.eval_every)
    snapshots = sorted({n for eps in windows.values() for n in eps})
    if args.final_episodes % args.snapshot_window or min(snapshots) < 1 or \
            any(b % args.eval_every for b in budgets) or \
            len(snapshots) != sum(len(e) for e in windows.values()):
        ap.error("invalid snapshot settings (same rules as train_study2.py)")
    set_a = sc.make_starts("A", args.eval_episodes, lo, hi)
    set_b = sc.make_starts("B", args.eval_episodes, lo, hi)
    set_c = sc.make_starts("C", args.final_episodes, lo, hi)
    fe_args = Namespace(out_dir=args.out_dir, learner="dqn", hidden=128, input="full")
    nk, bk, fk = sc.NUMERIC_GENOME_KEYS, list(sc.AdaptiveTeacher.BOOL_PARAMS), sc.UNSEEN_FIGHTERS
    ckpt = p("_resume.pkl")

    if os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            st = pickle.load(f)
        torch.set_num_threads(args.threads)
        learner, env, opp, start_rng = st["learner"], st["env"], st["opp"], st["start_rng"]
        recent_td, prev_b = st["recent_td"], st["prev_b"]
        hdiff_ema, hdiff_best, max_len = st["hdiff_ema"], st["hdiff_best"], st["max_len"]
        start_ep, train_s = st["ep"], st["train_seconds"]
        random.setstate(st["rng"][0])
        np.random.set_state(st["rng"][1])
        torch.set_rng_state(st["rng"][2])
        for suffix in CSVS:
            cut_csv(p(suffix), start_ep)
        with open(p("_run_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        info.setdefault("resumed", []).append({"at_episode": start_ep,
                                               "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        t2.write_json(p("_run_info.json"), info)
        policy = learner.policy()
        print(f"[resume] {tag} from episode {start_ep}")
    else:
        random.seed(args.seed)
        np.random.seed(args.seed)
        learner = t2.DQNLearner(args.seed, 128, args.threads, False)
        learner.agent.replay = ReplayBuffer(args.buffer)
        env = DuelEnv(seed=args.seed, **sc.ENV_KWARGS)
        start_rng = random.Random(args.seed + 3_000_003)
        opp = sc.make_role(args.role, args.seed)
        a_dict = {**vars(args), "learner": "dqn", "hidden": 128, "input": "full", "tag": tag,
                  "start_lo": lo, "start_hi": hi, "fixed_start": False}
        info = {"tag": tag, "args": a_dict, "learner": "dqn128", "snapshots": snapshots,
                "windows": {str(b): eps for b, eps in windows.items()},
                "git": t2.git_info(), "code_sha256": {**t2.code_hashes("dqn"),
                                                      "train_study3.py": own_hash()},
                "eval_sets": {"A": sc.starts_hash(set_a), "B": sc.starts_hash(set_b),
                              "C": sc.starts_hash(set_c), "seeds": sc.SET_SEEDS},
                "python": platform.python_version(), "host": platform.node(),
                "packages": {k: t2._pkg_version(k) for k in ("numpy", "torch")},
                "cpu": platform.processor(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": None}
        t2.write_json(p("_run_info.json"), info)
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
        recent_td = deque(maxlen=5000)
        policy = learner.policy()
        improve = getattr(opp, "improvement_feedback", None)
        prev_b = (sc.run_fights(policy, "wtap", set_b, sc.SET_SEEDS["B"])["health_diff"]
                  if improve is not None else None)
        hdiff_ema, hdiff_best, max_len, start_ep, train_s = None, -1e9, 0, 0, 0.0

    surprise_fb = getattr(opp, "feedback", None)
    fight_fb = getattr(opp, "episode_result", None)
    improve_fb = getattr(opp, "improvement_feedback", None)

    def new_block():
        return {"n": 0, "hd": 0.0, "abs": 0.0, "win": 0, "to": 0, "dmg": 0.0, "steps": 0,
                "beh": {k: 0.0 for k in sc.BEHAVIOR_KEYS}, "beh_n": 0, "switches": 0,
                "g": {k: 0.0 for k in nk + bk}, "dmin": {f: 1e9 for f in fk},
                "dsum": {f: 0.0 for f in fk}}

    blk = new_block()
    prev_genome = None
    t0 = time.time()
    print(f"[run] {tag}  buffer={args.buffer}  starts={lo}-{hi}  snapshots={snapshots}  "
          f"start_ep={start_ep}")

    for ep in range(start_ep, args.episodes):
        env.reset()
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
        max_len = max(max_len, len(learner.agent.replay))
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
                  f"{(ep + 1 - start_ep) / (time.time() - t0):.1f} ep/s")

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
            e, fmt = str(ep + 1), t2.fmt
            t2.append_row(p("_metrics.csv"), [e, fmt(avg_td), fmt(hd_a), fmt(hdiff_ema),
                                              fmt(hdiff_best), fmt(m["win_rate"]),
                                              fmt(m["dmg_ratio"]), f"{m['avg_steps']:.3f}",
                                              fmt(m["timeout_rate"]), b_hd])
            t2.append_row(p("_learner_behavior.csv"),
                          [e] + [fmt(m["behavior"][k]) for k in sc.BEHAVIOR_KEYS])
            n = blk["n"]
            t2.append_row(p("_train.csv"), [e, fmt(blk["hd"] / n), fmt(blk["abs"] / n),
                                            fmt(blk["win"] / n), fmt(blk["to"] / n),
                                            fmt(blk["dmg"] / n), f"{blk['steps'] / n:.3f}",
                                            fmt(avg_td)])
            t2.append_row(p("_behavior.csv"),
                          [e] + [fmt(blk["beh"][k] / max(blk["beh_n"], 1)) for k in sc.BEHAVIOR_KEYS])
            t2.append_row(p("_genomes.csv"),
                          [e, str(blk["switches"])] + [fmt(blk["g"][k] / n) for k in nk + bk]
                          + [fmt(blk["dmin"][f]) for f in fk]
                          + [fmt(blk["dsum"][f] / n) for f in fk])
            print(f"  [eval A] done ep {ep + 1}")
            blk = new_block()
            prev_genome = None   # count the first genome of each block as a switch

            if (ep + 1) % args.ckpt_every == 0 and ep + 1 < args.episodes:
                save_ckpt(ckpt, {"ep": ep + 1, "learner": learner, "env": env, "opp": opp,
                                 "start_rng": start_rng, "recent_td": recent_td, "prev_b": prev_b,
                                 "hdiff_ema": hdiff_ema, "hdiff_best": hdiff_best,
                                 "max_len": max_len,
                                 "train_seconds": train_s + time.time() - t0,
                                 "rng": (random.getstate(), np.random.get_state(),
                                         torch.get_rng_state())})
        if args.stop_after and ep + 1 >= args.stop_after:
            print(f"[test] stopping after episode {ep + 1}")
            return

    export = getattr(opp, "export_genome", None)
    if export is not None:
        export(p("_genome.json"))
    train_min = (train_s + time.time() - t0) / 60.0
    t_eval = time.time()
    t2.final_eval(fe_args, tag, windows, set_c)
    info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), train_minutes=round(train_min, 2),
                total_minutes=round(train_min + (time.time() - t_eval) / 60.0, 2))
    t2.write_json(p("_run_info.json"), info)
    with open(p("_study3_info.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "buffer": args.buffer,
                   "buffer_capacity": learner.agent.replay.buf.maxlen,
                   "max_transitions_held": max_len, "resumes": len(info.get("resumed", [])),
                   "train_study3_sha256": own_hash()}, f, indent=2)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"Done {tag}: train {train_min:.1f} min, total {info['total_minutes']:.1f} min")


if __name__ == "__main__":
    main()
