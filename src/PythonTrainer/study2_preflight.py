"""Study 2 pre-flight: go/no-go checks before the main runs (plan section 5, Check 2).

Every pass rule below was fixed BEFORE the checks were run. The script prints PASS / FAIL /
PENDING per check. It never prints learner scores by role for the pilot runs; the only scores it
prints are the Study 1 reproduction runs (Fixed Champion, fixed starts), which are not Study 2 data.

    python study2_preflight.py                       # all checks (launches the extra runs)
    python study2_preflight.py --skip-runs           # only the checks that need no new runs

Extra runs (written to --work, skipped when already finished):
    determinism   Q-table Mentor seed 901 1,000 ep twice; DQN-128 and PPO-128 Evolved Champion
                  seed 901 300 ep twice
    final-eval    --final-eval-only on copies of one Q-table, one DQN-128c (and one PPO) pilot run
    repro         Q-table Fixed Champion --fixed-start seeds 0-4 x 50k; DQN-128 seeds 0-1 x 10k
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import study2_common as sc                                   # noqa: E402
from study2_check import TAG_RE, read_csv, has_nan          # noqa: E402

TRAIN = os.path.join(HERE, "train_study2.py")
EVOLVING_ROLES = ["evolved_champion", "surpriser", "mentor", "pacer"]

# ---- Study 1 reproduction windows (fixed 11/30 before any reproduction run).
# M1 = mean checkpoint health difference (fraction of a health bar; x10 = hearts).
# Study 1 per-seed M1, Fixed Champion, 15 seeds:
#   Q-table, all 200 checkpoints (50k):  mean -0.2241, SD 0.0933  (runs/2026-09-13_23-36-31)
#   DQN-128, first 40 checkpoints (10k): mean +0.5736, SD 0.0848  (runs/study1/dqn_e250)
# Window = Study 1 mean +/- 3 * SD * sqrt(1/n + 1/15), n = reproduction seeds.
REPRO = {
    "qtable": {"seeds": [0, 1, 2, 3, 4], "episodes": 50000, "window": (-0.369, -0.080)},
    "dqn128": {"seeds": [0, 1], "episodes": 10000, "window": (0.382, 0.765)},
}
QTABLE_DET_HASH = "9d28bb71"          # Q-table Mentor s901 1,000 ep, machines A and B (11/30)
MIN_FREE_GB = 20

results = []


def report(name, status, detail=""):
    results.append((name, status, detail))
    print(f"  {status:7s} {name}" + (f"  -- {detail}" if detail else ""), flush=True)


def check(name, ok, detail=""):
    report(name, "PASS" if ok else "FAIL", detail)


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_train(argv, log):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        return subprocess.run([sys.executable, TRAIN] + argv, cwd=HERE, stdout=f,
                              stderr=subprocess.STDOUT).returncode


# ------------------------------------------------------------------ 1. code-level checks
def static_checks():
    print("\n[1] Code-level checks")
    from core.opponents import ParameterizedFSM, AdaptiveTeacher
    from core.study2_opponents import EvolvedChampion, Pacer, Randomizer
    from environment import DuelEnv, NUM_ACTIONS

    # start positions: distance in [lo, hi] reaching both ends; all directions/facings used
    rng = random.Random(12345)
    starts = [sc.sample_start(rng) for _ in range(2000)]
    d = [s[0] for s in starts]
    sectors = lambda vals: [sum(1 for v in vals if int(v // 45) % 8 == k) for k in range(8)]
    ang = sectors([math.degrees(s[1]) for s in starts])
    y1 = sectors([s[2] % 360 for s in starts])
    y2 = sectors([s[3] % 360 for s in starts])
    ok = (min(d) >= sc.START_LO and max(d) <= sc.START_HI and min(d) < sc.START_LO + 0.5
          and max(d) > sc.START_HI - 0.5 and min(ang + y1 + y2) >= 0.08 * 2000)
    check("random starts cover distance 4-12 and all 8 directions/facings", ok)

    # evaluation sets: same every time, different from each other
    h1 = {k: sc.starts_hash(sc.make_starts(k, 50)) for k in "ABCD"}
    h2 = {k: sc.starts_hash(sc.make_starts(k, 50)) for k in "ABCD"}
    check("eval sets A-D are reproducible and distinct", h1 == h2 and len(set(h1.values())) == 4)

    # coarse input = one-hot of the Q-table's box
    env = DuelEnv(seed=7, **sc.ENV_KWARGS)
    r = random.Random(7)
    bad = boxes = 0
    seen = set()
    for _ in range(300):
        env.reset()
        sc.place(env, sc.sample_start(r, 0.5, 12.0))
        for _ in range(r.randrange(0, 40)):
            _, _, done, _ = env.step_eval(r.randrange(NUM_ACTIONS))
            if done:
                break
        v = sc.coarse_obs(env, env.bot1, env.bot2)
        s = env.state_index(env.bot1, env.bot2)
        seen.add(s)
        bad += int(abs(float(v.sum()) - 1.0) > 1e-6 or int(v.argmax()) != s)
        boxes += 1
    check("coarse input is the one-hot of the Q-table box", bad == 0 and len(v) == DuelEnv.NUM_STATES,
          f"{boxes} states, {len(seen)} distinct boxes")

    # role rewards
    ec, pa = EvolvedChampion(seed=0), Pacer(seed=0, variant="B", penalty=1.0)
    ok = (ec.fight_reward(0.3, 15.0, False) == -0.3 and pa.fight_reward(0.2, 15.0, False) == -0.2
          and pa.fight_reward(0.0, 5.0, True) == -1.0 and pa.fight_reward(-0.4, 9.9, False) == -1.4)
    check("Evolved Champion / Pacer rewards follow the plan", ok)

    # Champion genome is in Evolved Champion's starting population, not in Surpriser's
    champ = ParameterizedFSM.champion().params
    same = lambda g: all(g[k] == champ[k] for k in list(AdaptiveTeacher.PARAM_SPACE)
                         + list(AdaptiveTeacher.BOOL_PARAMS))
    check("Evolved Champion starts with the Champion genome (pop 13)",
          any(same(g) for g in ec._genome.values()) and len(ec._genome) == 13
          and not any(same(g) for g in AdaptiveTeacher(seed=0)._genome.values()))

    # Randomizer: new genome every fight, covers the whole search space
    rz = Randomizer(seed=0)
    gs = []
    for _ in range(1000):
        rz.reset()
        gs.append(rz.current_genome())
    cover = []
    for k, spec in AdaptiveTeacher.PARAM_SPACE.items():
        vals = [g[k] for g in gs]
        cover.append((max(vals) - min(vals)) / (spec[1] - spec[0]))
    bools = all({bool(g[k]) for g in gs} == {True, False} for k in AdaptiveTeacher.BOOL_PARAMS)
    distinct = all(gs[i] != gs[i + 1] for i in range(len(gs) - 1))
    check("Randomizer: new genome each fight, >= 90% of every range, both yes/no values",
          min(cover) >= 0.9 and bools and distinct, f"min range coverage {min(cover):.0%}")


# ------------------------------------------------------------------ 2. pilot checks
def untrained_scores(lnames=("qtable", "dqn128", "dqn128c")):
    """Greedy policy of a fresh learner (seed 900): set A vs Original (as in _metrics.csv) and
    set C vs every fighter (as in _final_eval.csv)."""
    import re
    from train_study2 import QTableLearner, DQNLearner

    def make(lname):
        if lname == "qtable":
            return QTableLearner(900)
        kind, hidden, coarse = re.match(r"^(dqn|ppo)(\d+)(c?)$", lname).groups()
        if kind == "ppo":
            from ppo.ppo_learner import PPOLearner
            return PPOLearner(900, int(hidden), 1, coarse == "c")
        return DQNLearner(900, int(hidden), 1, coarse == "c")

    set_a = sc.make_starts("A", 50)
    set_c = sc.make_starts("C", 200)
    out = {}
    for lname in lnames:
        pol = make(lname).policy()
        out[lname] = {"A": sc.run_fights(pol, "wtap", set_a, sc.SET_SEEDS["A"])["health_diff"]}
        for fighter in sc.FIGHTERS:
            out[lname][fighter] = sc.run_fights(pol, fighter, set_c, sc.SET_SEEDS["C"])["health_diff"]
    return out


# Learning margins (fraction of a health bar; fixed 11/30 before looking at pilot2 scores).
LEARN_VS_UNTRAINED = 0.3      # 3 hearts
LEARN_VS_EARLY = 0.1          # 1 heart
LEARN_UNSEEN = 0.1            # 1 heart


def pilot_checks(pilot):
    print(f"\n[2] Pilot checks ({pilot})")
    from train_study2 import code_hashes
    infos = {}
    for path in glob.glob(os.path.join(pilot, "*_run_info.json")):
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        if TAG_RE.match(info["tag"]):
            infos[info["tag"]] = info
    done = {t: i for t, i in infos.items()
            if os.path.exists(os.path.join(pilot, t + "_final_eval.csv"))}
    have = {TAG_RE.match(t).group(1, 2) for t in done}
    # extra learners found in the pilot (e.g. ppo128) are expected for every role
    extra = {TAG_RE.match(t).group(1) for t in infos} - {"qtable", "dqn128", "dqn128c"}
    expected = {(l, r) for l in ("qtable", "dqn128", "dqn128c", *extra) for r in sc.ROLES}
    missing = sorted(expected - have)
    if missing:
        report("all pilot runs finished", "PENDING",
               "waiting for " + ", ".join(f"{l}/{r}" for l, r in missing))
    else:
        check("all pilot runs finished", True, f"{len(done)} runs")
    if not done:
        return

    check("pilot ran the current code", all(i["code_sha256"] == code_hashes(i["args"]["learner"])
                                            for i in done.values()))
    check("one eval-set version", len({json.dumps(i["eval_sets"], sort_keys=True)
                                       for i in done.values()}) == 1)
    a = [i["args"] for i in done.values()]
    check("pilot settings match the plan", all(
        x["eval_every"] == 250 and x["eval_episodes"] == 50 and x["final_episodes"] == 200
        and x["start_lo"] == 4.0 and x["start_hi"] == 12.0 and not x["fixed_start"]
        and x["pacer_variant"] == "B" and x["pacer_penalty"] == 1.0 and x["threads"] == 1
        and x.get("snapshot_window") == 20
        for x in a))

    files_bad, rows_bad = [], []
    for t, i in done.items():
        base = os.path.join(pilot, t)
        ext = "csv" if i["args"]["learner"] == "qtable" else "pt"
        for n in i["snapshots"]:
            if not os.path.exists(f"{base}_ep{n}.{ext}"):
                files_bad.append(f"{t} ep{n}")
        m = read_csv(base + "_metrics.csv")
        fe = read_csv(base + "_final_eval.csv")
        if (len(m) != i["args"]["episodes"] // i["args"]["eval_every"] or has_nan(m)
                or len(fe) != 5 * len(i["snapshots"]) or has_nan(fe)
                or {r["fighter"] for r in fe} != set(sc.FIGHTERS)
                or any(not -1 <= float(r["health_diff"]) <= 1 for r in m + fe)):
            rows_bad.append(t)
    check("snapshots saved", not files_bad, ", ".join(files_bad[:4]))
    check("metrics / final-eval rows complete and in range", not rows_bad, ", ".join(rows_bad[:4]))

    # learner learns (every run). Role-level scores are not printed; only run tags that fail
    # and, per learner, the smallest gain over the untrained learner (no role named).
    base = untrained_scores(sorted({TAG_RE.match(t).group(1) for t in done}))
    print("    untrained learners, set A vs Original (hearts): "
          + ", ".join(f"{k} {10 * v['A']:+.1f}" for k, v in base.items()))
    fails = {"curve": [], "early": [], "held-out": [], "unseen": []}
    gains = {}
    for t, i in done.items():
        lname = TAG_RE.match(t).group(1)
        b = base[lname]
        hd = [float(r["health_diff"]) for r in read_csv(os.path.join(pilot, t + "_metrics.csv"))]
        last = statistics.mean(hd[-max(1, len(hd) // 10):])
        rows = read_csv(os.path.join(pilot, t + "_final_eval.csv"))
        last_b = max(int(r["budget"]) for r in rows)
        fe = {}
        for r in rows:
            if int(r["budget"]) == last_b:
                fe.setdefault(r["fighter"], []).append(float(r["health_diff"]))
        fe = {f: statistics.mean(v) for f, v in fe.items()}     # equal fights per snapshot
        orig_gain = fe["wtap"] - b["wtap"]
        unseen_gain = (statistics.mean(fe[f] for f in sc.UNSEEN_FIGHTERS)
                       - statistics.mean(b[f] for f in sc.UNSEEN_FIGHTERS))
        if last - b["A"] < LEARN_VS_UNTRAINED:
            fails["curve"].append(t)
        if last - statistics.mean(hd[:4]) < LEARN_VS_EARLY:
            fails["early"].append(t)
        if orig_gain < LEARN_VS_UNTRAINED:
            fails["held-out"].append(t)
        if unseen_gain < LEARN_UNSEEN:
            fails["unseen"].append(t)
        g = gains.setdefault(lname, {"curve": [], "held-out": [], "unseen": []})
        g["curve"].append(last - b["A"])
        g["held-out"].append(orig_gain)
        g["unseen"].append(unseen_gain)
    for lname, g in sorted(gains.items()):
        print(f"    {lname}: smallest gain over untrained (hearts): "
              + ", ".join(f"{k} {10 * min(v):+.1f}" for k, v in g.items()))
    for key, label in [
            ("curve", f"training curve: last 10% >= untrained + {10 * LEARN_VS_UNTRAINED:.0f} hearts"),
            ("early", f"training curve: last 10% >= first 1,000 ep + {10 * LEARN_VS_EARLY:.0f} heart"),
            ("held-out", f"final test (set C) vs Original >= untrained + {10 * LEARN_VS_UNTRAINED:.0f} hearts"),
            ("unseen", f"final test vs 4 unseen fighters >= untrained + {10 * LEARN_UNSEEN:.0f} heart")]:
        f = fails[key]
        check("every learner learns: " + label, not f,
              f"{len(f)} run(s): " + ", ".join(f) if f else f"{len(done)} runs")

    # roles behave as designed
    num_keys = list(sc.AdaptiveTeacher.PARAM_SPACE.items())
    for t, i in sorted(done.items()):
        role = i["args"]["role"]
        g = read_csv(os.path.join(pilot, t + "_genomes.csv"))
        per_block = i["args"]["eval_every"]
        sw = [int(r["switches"]) for r in g]
        spread = max((max(float(r[f"mean_{k}"]) for r in g) - min(float(r[f"mean_{k}"]) for r in g))
                     / (s[1] - s[0]) for k, s in num_keys)
        # "switches" counts the first genome of each block too, so the minimum is 1 per block
        if role == "mentor":       # one genome per block by design (reward only at checkpoints)
            check(f"{t}: one genome per block, changes across blocks",
                  all(s == 1 for s in sw) and spread > 0.01)
        elif role in EVOLVING_ROLES:
            check(f"{t}: genome switches and evolves", sum(sw) > len(sw) and spread > 0.01)
        elif role == "randomizer":
            check(f"{t}: new genome every fight", all(s == per_block for s in sw))
        elif role == "fixed_champion":
            check(f"{t}: genome never changes", all(s == 1 for s in sw) and spread == 0)
        m = read_csv(os.path.join(pilot, t + "_metrics.csv"))
        if role == "mentor":
            vals = [r["mentor_b_hd"] for r in m]
            ok = all(v not in ("", None) and math.isfinite(float(v)) for v in vals)
            check(f"{t}: Mentor score on set B recorded every checkpoint",
                  ok and len({float(v) for v in vals}) > 1)
        if role == "surpriser":
            td = [float(r["avg_td"]) for r in m]
            check(f"{t}: TD error signal non-zero and changing", min(td) > 0 and len(set(td)) > 1)
        if role == "pacer":
            late = read_csv(os.path.join(pilot, t + "_train.csv"))
            late = late[len(late) // 2:]
            to = statistics.mean(float(r["timeout_rate"]) for r in late)
            dmg = statistics.mean(float(r["total_damage"]) for r in late)
            check(f"{t}: Pacer not passive (timeouts <= 20%, damage >= 0.5)", to <= 0.2 and dmg >= 0.5)


# ------------------------------------------------------------------ 3. checks needing runs
def run_checks(pilot, work, parallel):
    print(f"\n[3] Checks with extra runs ({work})")
    jobs = []      # (argv, log)

    det = [("qtable_det", ["--learner", "qtable", "--role", "mentor", "--seed", "901",
                           "--episodes", "1000", "--snapshot-window", "4"]),
           ("dqn_det", ["--learner", "dqn", "--hidden", "128", "--role", "evolved_champion",
                        "--seed", "901", "--episodes", "300", "--eval-every", "100",
                        "--eval-episodes", "10", "--final-episodes", "10", "--snapshots", "300",
                        "--snapshot-window", "1", "--log-every", "100"]),
           ("ppo_det", ["--learner", "ppo", "--hidden", "128", "--role", "evolved_champion",
                        "--seed", "901", "--episodes", "300", "--eval-every", "100",
                        "--eval-episodes", "10", "--final-episodes", "10", "--snapshots", "300",
                        "--snapshot-window", "1", "--log-every", "100"])]
    for name, argv in det:
        for rep in ("a", "b"):
            out = os.path.join(work, name, rep)
            if not glob.glob(os.path.join(out, "*_final_eval.csv")):
                jobs.append((argv + ["--out-dir", out], os.path.join(work, "logs", f"{name}_{rep}.log")))

    fe_src = {}
    fe_learners = ["qtable", "dqn128c"] + sorted(
        {TAG_RE.match(os.path.basename(p)[:-len("_run_info.json")]).group(1)
         for p in glob.glob(os.path.join(pilot, "ppo*_run_info.json"))})
    for lname in fe_learners:
        cands = sorted(glob.glob(os.path.join(pilot, f"{lname}_mentor_s*_final_eval.csv")))
        if not cands:
            continue
        tag = os.path.basename(cands[0])[:-len("_final_eval.csv")]
        with open(os.path.join(pilot, tag + "_run_info.json"), encoding="utf-8") as f:
            x = json.load(f)["args"]
        out = os.path.join(work, "final_eval_only", tag)
        fe_src[lname] = (tag, out)
        if os.path.exists(os.path.join(out, tag + "_final_eval.csv")):
            continue
        os.makedirs(out, exist_ok=True)
        for p in glob.glob(os.path.join(pilot, tag + "_ep*.*")):
            shutil.copy2(p, out)
        argv = ["--learner", x["learner"], "--hidden", str(x["hidden"]), "--input", x["input"],
                "--role", x["role"], "--seed", str(x["seed"]), "--episodes", str(x["episodes"]),
                "--final-episodes", str(x["final_episodes"]), "--snapshots", x["snapshots"],
                "--snapshot-window", str(x["snapshot_window"]), "--eval-every", str(x["eval_every"]),
                "--start-lo", str(x["start_lo"]), "--start-hi", str(x["start_hi"]),
                "--out-dir", out, "--final-eval-only"]
        jobs.append((argv, os.path.join(work, "logs", f"fe_{tag}.log")))

    repro_dir = os.path.join(work, "repro")
    for lname, spec in REPRO.items():
        for s in spec["seeds"]:
            tag = f"{lname}_fixed_champion_s{s}_ep{spec['episodes']}"
            if os.path.exists(os.path.join(repro_dir, tag + "_final_eval.csv")):
                continue
            argv = (["--learner", "qtable"] if lname == "qtable" else ["--learner", "dqn", "--hidden", "128"])
            argv += ["--role", "fixed_champion", "--seed", str(s), "--episodes", str(spec["episodes"]),
                     "--fixed-start", "--out-dir", repro_dir]
            jobs.append((argv, os.path.join(work, "logs", tag + ".log")))

    # longest jobs first: DQN 10k, then Q-table 50k, then the short ones
    cost = lambda argv: (int(argv[argv.index("--episodes") + 1]) * (5 if "dqn" in argv else 1)
                         if "--final-eval-only" not in argv else 0)
    jobs.sort(key=lambda j: -cost(j[0]))
    if jobs:
        print(f"    running {len(jobs)} job(s), {parallel} at a time (logs in {work}\\logs) ...", flush=True)
        with ThreadPoolExecutor(parallel) as ex:
            codes = list(ex.map(lambda j: run_train(*j), jobs))
        if any(codes):
            report("extra runs finished without errors", "FAIL",
                   ", ".join(os.path.basename(j[1]) for j, c in zip(jobs, codes) if c))

    # determinism
    for name, _ in det:
        hashes = []
        for rep in ("a", "b"):
            files = sorted(glob.glob(os.path.join(work, name, rep, "*.csv")))
            hashes.append({os.path.basename(f): file_hash(f) for f in files})
        ok = bool(hashes[0]) and hashes[0] == hashes[1]
        detail = f"{len(hashes[0])} files identical" if ok else "outputs differ"
        if name == "qtable_det" and ok:
            mh = [h for f, h in hashes[0].items() if f.endswith("_metrics.csv")][0]
            ok = mh.startswith(QTABLE_DET_HASH)
            detail += f"; metrics {mh[:8]} vs 11/30 {QTABLE_DET_HASH}"
        check(f"same seed twice gives identical results ({name})", ok, detail)

    # --final-eval-only reproduces the pilot's final test
    for lname in fe_learners:
        if lname not in fe_src:
            report(f"--final-eval-only reproduces the final test ({lname})", "PENDING", "no pilot run yet")
            continue
        tag, out = fe_src[lname]
        new = os.path.join(out, tag + "_final_eval.csv")
        check(f"--final-eval-only reproduces the final test ({lname})",
              os.path.exists(new) and file_hash(new) == file_hash(os.path.join(pilot, tag + "_final_eval.csv")))

    # Study 1 reproduction (Fixed Champion, fixed starts)
    for lname, spec in REPRO.items():
        m1 = []
        for s in spec["seeds"]:
            path = os.path.join(repro_dir, f"{lname}_fixed_champion_s{s}_ep{spec['episodes']}_metrics.csv")
            rows = read_csv(path) if os.path.exists(path) else []
            if len(rows) == spec["episodes"] // 250:
                m1.append(statistics.mean(float(r["health_diff"]) for r in rows))
        lo, hi = spec["window"]
        name = f"Study 1 reproduction, {lname} Fixed Champion ({len(spec['seeds'])} seeds)"
        if len(m1) < len(spec["seeds"]):
            report(name, "FAIL", f"only {len(m1)} finished runs")
            continue
        mean = statistics.mean(m1)
        check(name, lo <= mean <= hi, f"M1 {10 * mean:+.2f} hearts, window "
              f"[{10 * lo:+.2f}, {10 * hi:+.2f}]; per seed " + ", ".join(f"{10 * v:+.2f}" for v in m1))


# ------------------------------------------------------------------ 4. other
def other_checks():
    print("\n[4] Analysis scripts and machine")
    for script in ("tournament.py", "analyze_study2.py"):
        if os.path.exists(os.path.join(HERE, script)):
            report(f"{script} runs on pilot data", "PENDING", "run it by hand on the pilot folder")
        else:
            report(f"{script} written and tested on pilot data", "PENDING", "not written yet")
    free = shutil.disk_usage(HERE).free / 1e9
    check(f"free disk >= {MIN_FREE_GB} GB", free >= MIN_FREE_GB, f"{free:.0f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default=os.path.join(HERE, "runs", "study2", "pilot4"))
    ap.add_argument("--work", default=os.path.join(HERE, "runs", "study2", "preflight4"))
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--skip-runs", action="store_true")
    args = ap.parse_args()

    static_checks()
    pilot_checks(args.pilot)
    if not args.skip_runs:
        run_checks(args.pilot, args.work, args.parallel)
    other_checks()

    n = {s: sum(1 for r in results if r[1] == s) for s in ("PASS", "FAIL", "PENDING")}
    print(f"\n{n['PASS']} PASS, {n['FAIL']} FAIL, {n['PENDING']} PENDING")
    for name, status, detail in results:
        if status != "PASS":
            print(f"  {status}: {name}" + (f" -- {detail}" if detail else ""))
    print("GO for main runs" if n["FAIL"] == 0 and n["PENDING"] == 0 else
          "NO-GO yet" if n["FAIL"] else "No failures; finish the PENDING items")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
