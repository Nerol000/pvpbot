"""Study 2 integrity check. Prints run counts, timing, missing/NaN values, eval-set and code
consistency -- never learner scores by role (so it is safe to run while the study is going).

    python study2_check.py --dir runs/study2/main
    python study2_check.py --dir runs/study2/pacer/A --pacer     # Pacer passivity rule (plan 6.2)
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics
import time
from collections import defaultdict

TAG_RE = re.compile(r"^(qtable|dqn\d+c?|ppo\d+c?)_(.+)_s(\d+)_ep(\d+)$")
LEARNER_ONLY = ("ppo/",)   # files hashed only for that learner's runs (train_study2.LEARNER_FILES)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def has_nan(rows):
    for r in rows:
        for v in r.values():
            if v not in ("", None):
                try:
                    if not math.isfinite(float(v)):
                        return True
                except ValueError:
                    pass
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/study2/main")
    ap.add_argument("--pacer", action="store_true", help="report the Pacer passivity rule")
    args = ap.parse_args()

    infos = {}
    for path in glob.glob(os.path.join(args.dir, "*_run_info.json")):
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        infos[info["tag"]] = info
    if not infos:
        print(f"No runs in {args.dir}")
        return

    cells = defaultdict(lambda: {"done": 0, "running": [], "failed": [], "minutes": []})
    problems = []
    eval_sets, code_sets = defaultdict(list), defaultdict(list)
    own_code = defaultdict(set)
    now = time.time()
    for tag, info in sorted(infos.items()):
        m = TAG_RE.match(tag)
        if not m:
            continue
        learner, role, seed, episodes = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        cell = cells[(learner, role)]
        base = os.path.join(args.dir, tag)
        eval_sets[json.dumps(info["eval_sets"], sort_keys=True)].append(tag)
        code = info["code_sha256"]
        shared = {k: v for k, v in code.items() if not k.startswith(LEARNER_ONLY)}
        own = {k: v for k, v in code.items() if k.startswith(LEARNER_ONLY)}
        code_sets[json.dumps(shared, sort_keys=True)].append(tag)
        own_code[info["args"]["learner"]].add(json.dumps(own, sort_keys=True))
        metrics = read_csv(base + "_metrics.csv") if os.path.exists(base + "_metrics.csv") else []
        if has_nan(metrics):
            problems.append(f"{tag}: NaN/inf in metrics")
        expected_rows = episodes // info["args"]["eval_every"]
        if os.path.exists(base + "_final_eval.csv"):
            fe = read_csv(base + "_final_eval.csv")
            if has_nan(fe):
                problems.append(f"{tag}: NaN/inf in final eval")
            if len(fe) != 5 * len(info["snapshots"]):
                problems.append(f"{tag}: final eval has {len(fe)} rows")
            if len(metrics) != expected_rows:
                problems.append(f"{tag}: {len(metrics)}/{expected_rows} checkpoint rows")
            cell["done"] += 1
            cell["minutes"].append(info.get("total_minutes") or 0.0)
            continue
        log = os.path.join(args.dir, "logs", tag + ".log")
        failed = False
        if os.path.exists(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                failed = "Traceback" in f.read()
        started = time.mktime(time.strptime(info["started"], "%Y-%m-%d %H:%M:%S"))
        elapsed = (now - started) / 60.0
        frac = len(metrics) / expected_rows if expected_rows else 0.0
        (cell["failed"] if failed else cell["running"]).append((seed, frac, elapsed))

    print(f"{'learner':8s} {'role':17s} {'done':>4s} {'run':>4s} {'fail':>4s} "
          f"{'med min/run':>11s}  running (seed: progress, projected total min)")
    for (learner, role), c in sorted(cells.items()):
        med = f"{statistics.median(c['minutes']):.1f}" if c["minutes"] else "-"
        run = ", ".join(f"s{s}:{f:.0%}" + (f"/{e / f:.0f}" if f > 0 else "")
                        for s, f, e in sorted(c["running"])[:6])
        print(f"{learner:8s} {role:17s} {c['done']:4d} {len(c['running']):4d} "
              f"{len(c['failed']):4d} {med:>11s}  {run}")
        for s, _, _ in c["failed"]:
            problems.append(f"{learner}_{role}_s{s}: FAILED (see logs)")
    for kind, versions in sorted(own_code.items()):
        if len(versions) > 1:
            problems.append(f"{kind}: {len(versions)} versions of its own code files (ppo/)")

    print(f"\nEval-set versions: {len(eval_sets)}   code versions: {len(code_sets)}"
          + ("   <-- runs used different settings/code!" if len(eval_sets) > 1 or len(code_sets) > 1 else ""))
    print("\n".join(problems) if problems else "No problems found.")

    if args.pacer:
        print("\nPacer passivity (second half of training; passive = timeouts > 20% "
              "or total damage < 0.5 health bars):")
        for tag in sorted(infos):
            m = TAG_RE.match(tag)
            if not m or m.group(2) != "pacer" or not os.path.exists(
                    os.path.join(args.dir, tag + "_train.csv")):
                continue
            rows = read_csv(os.path.join(args.dir, tag + "_train.csv"))
            late = rows[len(rows) // 2:]
            if not late:
                continue
            to = statistics.mean(float(r["timeout_rate"]) for r in late)
            dmg = statistics.mean(float(r["total_damage"]) for r in late)
            ahd = statistics.mean(float(r["abs_health_diff"]) for r in late)
            passive = to > 0.2 or dmg < 0.5
            print(f"  {tag:40s} variant={infos[tag]['args']['pacer_variant']}  timeouts={to:.0%}  "
                  f"damage={dmg:.2f}  mean|HD|={ahd:.3f}  {'PASSIVE' if passive else 'ok'}")


if __name__ == "__main__":
    main()
