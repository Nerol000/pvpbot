"""Study 2 E5: cross-learner tournament (exploratory, descriptive; design fixed in the plan's
Deviations log, 2026-12-08). Same fights as tournament.py (E4), but every bot meets bots of the
OTHER learner types: bot i = the k-th seed of its (learner, role); against every role R of every
other learner it meets R's seeds at positions k .. k+9 (wrapping). Each unordered pair is played
once: 20 starts from set D x 2 sides, fight k uses snapshot k of both bots' final 50k window.

    python tournament_cross.py --dir runs/study2/freeze_v1 --parallel 15          # play
    python tournament_cross.py --summary                                          # report

Output (--out-dir, default runs/study2/e5_cross): tournament_cross.csv (one row per pair and
side, scores from bot i's view, columns as tournament.py) and, with --summary,
e5_cross_report.txt: T2 (a bot's mean health lead in hearts over its cross-learner fights) by
learner x role with 95% CIs, the learner-vs-learner matrix, the best cell and the top 10 bots.
Restartable: pairs already in the file are skipped.
"""

import argparse
import csv
import functools
import io
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout

import numpy as np

import study2_common as sc
from tournament import FIELDS, TAG_RE, _play, find_learners, parse_learner

LEARNERS = ["qtable", "dqn128", "ppo128"]
ROLE_ORDER = ["evolved_champion", "surpriser", "mentor", "pacer", "randomizer", "fixed_champion"]
SHORT = {"evolved_champion": "EC", "surpriser": "SU", "mentor": "ME", "pacer": "PA",
         "randomizer": "RA", "fixed_champion": "FC"}
_STARTS = {}


def make_pairs(bots, n_opp):
    groups = defaultdict(list)
    for tag, x in bots.items():
        groups[(x["learner"], x["role"])].append((x["seed"], tag))
    for g in groups.values():
        g.sort()
    pairs = set()
    for (l, _), lst in groups.items():
        for k, (_, ti) in enumerate(lst):
            for (l2, _), olst in groups.items():
                if l2 == l:
                    continue
                for d in range(min(n_opp, len(olst))):
                    pairs.add(tuple(sorted((ti, olst[(k + d) % len(olst)][1]))))
    return sorted(pairs)


def _init(starts):
    import torch
    torch.set_num_threads(1)
    _STARTS["n"] = starts


@functools.lru_cache(maxsize=512)
def _policy(path):
    tag = os.path.basename(path).rsplit("_ep", 1)[0]
    learner, hidden, coarse = parse_learner(TAG_RE.match(tag).group(1))
    return sc.load_policy(path, learner, hidden, coarse)


def _job(pair):
    ti, tj, pi, pj = pair
    starts = sc.make_starts("D", _STARTS["n"])
    a = [_policy(pi[k % len(pi)]) for k in range(len(starts))]
    b = [_policy(pj[k % len(pj)]) for k in range(len(starts))]
    hd1, w1, l1, t1 = _play(list(zip(a, b, starts)))
    hd2, w2, l2, t2 = _play(list(zip(b, a, starts)))
    return ti, tj, [(1, hd1, w1, l1, t1), (2, -hd2, l2, w2, t2)]


def play(args):
    lo, _, hi = args.seeds.partition("-")
    seeds = set(range(int(lo), int(hi or lo) + 1))
    bots = {}
    for l in LEARNERS:
        for tag, x in find_learners(args.dir, l, None, seeds).items():
            bots[tag] = {**x, "learner": l}
    pairs = make_pairs(bots, args.opponents)
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "tournament_cross.csv")
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {(r["tag_i"], r["tag_j"]) for r in csv.DictReader(f)}
    else:
        with open(out, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(FIELDS)
    todo = [(ti, tj, tuple(bots[ti]["paths"]), tuple(bots[tj]["paths"]))
            for ti, tj in pairs if (ti, tj) not in done]
    count = defaultdict(int)
    for x in bots.values():
        count[x["learner"]] += 1
    print(f"[cross] bots {dict(count)}, {len(pairs)} pairs ({len(todo)} to play), "
          f"{args.starts} starts x 2 sides -> {out}", flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(args.parallel, initializer=_init, initargs=(args.starts,)) as ex, \
            open(out, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for n, (ti, tj, rows) in enumerate(ex.map(_job, todo, chunksize=4), 1):
            xi, xj = bots[ti], bots[tj]
            for side, hd, win, loss, to in rows:
                w.writerow([ti, xi["role"], xi["seed"], tj, xj["role"], xj["seed"], side,
                            f"{hd:.6f}", f"{win:.6f}", f"{loss:.6f}", f"{to:.6f}"])
            f.flush()
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} pairs", flush=True)


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    from analyze_study2 import t_crit
    return float(x.mean()), t_crit(len(x) - 1) * float(x.std(ddof=1)) / np.sqrt(len(x))


def summary(args):
    path = os.path.join(args.out_dir, "tournament_cross.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    per_bot = defaultdict(list)                       # tag -> hearts per (pair, side)
    vs = defaultdict(list)                            # (tag, other learner) -> hearts
    for r in rows:
        hd = 10.0 * float(r["health_diff"])
        li, lj = TAG_RE.match(r["tag_i"]).group(1), TAG_RE.match(r["tag_j"]).group(1)
        per_bot[r["tag_i"]].append(hd)
        per_bot[r["tag_j"]].append(-hd)
        vs[(r["tag_i"], lj)].append(hd)
        vs[(r["tag_j"], li)].append(-hd)
    t2 = {t: float(np.mean(v)) for t, v in per_bot.items()}
    info = {t: TAG_RE.match(t).groups() for t in t2}   # learner, role, seed, eps

    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"E5 cross-learner tournament (exploratory, descriptive): {len(rows) // 2} pairs, "
              f"{len(t2)} bots; T2 = mean health lead (hearts) over a bot's cross-learner fights")
        print("\nT2 by learner x role (mean +/- 95% CI half-width, n = seeds)")
        cells = {}
        for l in LEARNERS:
            parts = []
            for r in ROLE_ORDER:
                v = [t2[t] for t in t2 if info[t][0] == l and info[t][1] == r]
                if v:
                    m, h = ci(v)
                    cells[(l, r)] = (m, h, len(v))
                    parts.append(f"{SHORT[r]} {m:+6.2f} +/-{h:.2f}")
            m, h = ci([t2[t] for t in t2 if info[t][0] == l])
            print(f"  {l:8s} all {m:+6.2f} +/-{h:.2f} | " + "  ".join(parts))
        print("\nHead-to-head: row learner's mean health lead (hearts) vs the column learner "
              "(mean over the row learner's bots +/- 95% CI)")
        print("  " + " " * 9 + "".join(f"{c:>18s}" for c in LEARNERS))
        for l in LEARNERS:
            out = []
            for c in LEARNERS:
                if c == l:
                    out.append(f"{'-':>18s}")
                    continue
                v = [float(np.mean(vs[(t, c)])) for t in t2 if info[t][0] == l and (t, c) in vs]
                m, h = ci(v)
                out.append(f"{m:+11.2f} +/-{h:4.2f}")
            print(f"  {l:9s}" + "".join(out))
        print("\nHead-to-head by role: row (learner, role) vs each other learner (hearts)")
        for l in LEARNERS:
            for r in ROLE_ORDER:
                out = []
                for c in LEARNERS:
                    if c == l:
                        continue
                    v = [float(np.mean(vs[(t, c)])) for t in t2
                         if info[t][0] == l and info[t][1] == r and (t, c) in vs]
                    if v:
                        m, h = ci(v)
                        out.append(f"vs {c} {m:+6.2f} +/-{h:.2f}")
                if out:
                    print(f"  {l:8s} {SHORT[r]}  " + "   ".join(out))
        best = max(cells, key=lambda k: cells[k][0])
        m, h, n = cells[best]
        print(f"\nBest cell (overall best bot type): {best[0]} {best[1]}  T2 {m:+.2f} +/-{h:.2f} "
              f"(n {n})")
        print("\nTop 10 single bots by T2")
        for t in sorted(t2, key=t2.get, reverse=True)[:10]:
            print(f"  {t2[t]:+6.2f}  {t}")
    text = buf.getvalue()
    print(text)
    rep = os.path.join(args.out_dir, "e5_cross_report.txt")
    with open(rep, "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(args.out_dir, "e5_cross_t2.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "learner", "role", "seed", "T2_hearts", "n_fight_sets"])
        for t in sorted(t2):
            w.writerow([t, info[t][0], info[t][1], info[t][2], f"{t2[t]:.6f}", len(per_bot[t])])
    print(f"Wrote {rep}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/study2/freeze_v1")
    ap.add_argument("--out-dir", default="runs/study2/e5_cross")
    ap.add_argument("--opponents", type=int, default=10, help="bots per role of each other learner")
    ap.add_argument("--starts", type=int, default=20, help="starts from set D (x2 sides)")
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--parallel", type=int, default=15)
    ap.add_argument("--summary", action="store_true", help="only write the report from the csv")
    args = ap.parse_args()
    if args.summary:
        summary(args)
    else:
        play(args)


if __name__ == "__main__":
    main()
