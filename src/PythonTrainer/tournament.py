"""Study 2 tournament (plan section 1, measure T1). Within one learner type, each frozen learner
fights 10 learners from every other role: 20 starts from set D x 2 sides. A learner is its
snapshot window at the final budget (the last 20 checkpoints): fight k of a pair uses snapshot k
of both learners (oldest first; wraps if --starts > window).

Pairing (fixed before the main runs): learner i = the k-th seed of its role (seeds sorted);
against role R it meets R's seeds at positions k, k+1, ..., k+9 (wrapping). Each unordered pair is
played once (both sides), so a pair chosen by both learners is not played twice.

Output: tournament_<learner>.csv, one row per pair and side, scores from learner i's view:
    tag_i, role_i, seed_i, tag_j, role_j, seed_j, side (1 = i is bot1), health_diff, win, loss, timeout
health_diff is the mean end-of-fight health lead over the 20 starts (fraction; x10 = hearts).
Restartable: pairs already in the file are skipped.

    python tournament.py --dir runs/study2/main --learner qtable --parallel 12
"""

import argparse
import csv
import functools
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import study2_common as sc

TAG_RE = re.compile(r"^(qtable|dqn\d+c?|ppo\d+c?)_(.+)_s(\d+)_ep(\d+)$")
FIELDS = ["tag_i", "role_i", "seed_i", "tag_j", "role_j", "seed_j", "side",
          "health_diff", "win", "loss", "timeout"]


def parse_learner(lname):
    if lname == "qtable":
        return "qtable", 128, False
    m = re.match(r"^(dqn|ppo)(\d+)(c?)$", lname)
    if not m:
        raise ValueError(lname)
    return m.group(1), int(m.group(2)), m.group(3) == "c"


def find_learners(run_dir, lname, budget, seeds):
    ext = "csv" if lname == "qtable" else "pt"
    out = {}
    for path in glob.glob(os.path.join(run_dir, f"{lname}_*_final_eval.csv")):
        tag = os.path.basename(path)[:-len("_final_eval.csv")]
        m = TAG_RE.match(tag)
        if not m or m.group(1) != lname or int(m.group(3)) not in seeds:
            continue
        with open(os.path.join(run_dir, tag + "_run_info.json"), encoding="utf-8") as f:
            windows = json.load(f)["windows"]
        eps = windows.get(str(budget or int(m.group(4))))
        if not eps:
            continue
        snaps = [os.path.join(run_dir, f"{tag}_ep{n}.{ext}") for n in eps]
        if all(os.path.exists(s) for s in snaps):
            out[tag] = {"role": m.group(2), "seed": int(m.group(3)), "paths": snaps}
    return out


def make_pairs(learners, n_opp):
    by_role = {}
    for tag, x in learners.items():
        by_role.setdefault(x["role"], []).append((x["seed"], tag))
    for r in by_role:
        by_role[r].sort()
    pairs = set()
    for role, lst in by_role.items():
        for k, (_, ti) in enumerate(lst):
            for other, olst in by_role.items():
                if other == role:
                    continue
                for d in range(min(n_opp, len(olst))):
                    tj = olst[(k + d) % len(olst)][1]
                    pairs.add(tuple(sorted((ti, tj))))
    return sorted(pairs)


class _PolicyOpponent:
    """Drives bot2 with a frozen learner policy (same interface as core.opponents.Opponent)."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        pass

    def act(self, env, me, opp):
        return self.policy(env, me, opp)


_CFG = {}


def _init(cfg):
    import torch
    torch.set_num_threads(1)
    _CFG.update(cfg)


@functools.lru_cache(maxsize=256)
def _policy(path):
    return sc.load_policy(path, _CFG["learner"], _CFG["hidden"], _CFG["coarse"])


def _play(fights):
    """fights = [(p1, p2, start)]: p1 drives bot1, p2 drives bot2. Returns bot1's mean health
    lead, wins, losses, timeouts."""
    from environment import DuelEnv, MAX_HEALTH
    env = DuelEnv(seed=sc.SET_SEEDS["D"], **sc.ENV_KWARGS)
    hd = 0.0
    w = l = to = 0
    for p1, p2, st in fights:
        foe = _PolicyOpponent(p2)
        env.reset()
        sc.place(env, st)
        done = False
        while not done:
            _, _, done, _ = env.step_against(p1(env, env.bot1, env.bot2), foe)
        h1, h2 = max(0.0, env.bot1.health), max(0.0, env.bot2.health)
        hd += (h1 - h2) / MAX_HEALTH
        w += int(h2 <= 0 < h1)
        l += int(h1 <= 0 < h2)
        to += int(h1 > 0 and h2 > 0)
    n = len(fights)
    return hd / n, w / n, l / n, to / n


def _job(pair):
    ti, tj, pi, pj = pair
    starts = sc.make_starts("D", _CFG["starts"])
    a = [_policy(pi[k % len(pi)]) for k in range(len(starts))]
    b = [_policy(pj[k % len(pj)]) for k in range(len(starts))]
    hd1, w1, l1, t1 = _play(list(zip(a, b, starts)))     # side 1: i is bot1
    hd2, w2, l2, t2 = _play(list(zip(b, a, starts)))     # side 2: j is bot1 -> flip to i's view
    return ti, tj, [(1, hd1, w1, l1, t1), (2, -hd2, l2, w2, t2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/study2/main")
    ap.add_argument("--learner", required=True, help="qtable, dqn128 or dqn128c")
    ap.add_argument("--budget", type=int, default=None,
                    help="snapshot window to use (default: each run's final budget)")
    ap.add_argument("--opponents", type=int, default=10, help="learners per other role")
    ap.add_argument("--starts", type=int, default=20, help="starts from set D (x2 sides)")
    ap.add_argument("--seeds", default="0-29", help="e.g. 0-29 or 900")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    lo, _, hi = args.seeds.partition("-")
    seeds = set(range(int(lo), int(hi or lo) + 1))
    learner, hidden, coarse = parse_learner(args.learner)
    learners = find_learners(args.dir, args.learner, args.budget, seeds)
    pairs = make_pairs(learners, args.opponents)
    out = args.out or os.path.join(args.dir, f"tournament_{args.learner}.csv")

    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {(r["tag_i"], r["tag_j"]) for r in csv.DictReader(f)}
    else:
        with open(out, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(FIELDS)
    todo = [(ti, tj, tuple(learners[ti]["paths"]), tuple(learners[tj]["paths"]))
            for ti, tj in pairs if (ti, tj) not in done]
    roles = sorted({x["role"] for x in learners.values()})
    print(f"[tournament] {args.learner}: {len(learners)} learners, roles {roles}, "
          f"{len(pairs)} pairs ({len(todo)} to play), {args.starts} starts x 2 sides -> {out}",
          flush=True)
    if not todo:
        return

    cfg = {"learner": learner, "hidden": hidden, "coarse": coarse, "starts": args.starts}
    with ProcessPoolExecutor(args.parallel, initializer=_init, initargs=(cfg,)) as ex, \
            open(out, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for n, (ti, tj, rows) in enumerate(ex.map(_job, todo, chunksize=4), 1):
            xi, xj = learners[ti], learners[tj]
            for side, hd, win, loss, to in rows:
                w.writerow([ti, xi["role"], xi["seed"], tj, xj["role"], xj["seed"], side,
                            f"{hd:.6f}", f"{win:.6f}", f"{loss:.6f}", f"{to:.6f}"])
            f.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} pairs", flush=True)


if __name__ == "__main__":
    main()
