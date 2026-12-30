"""Train the ranged specialist: bow + crossbow + 6 arrows + diamond armor vs the axe kit.

Only the ranged phase of a fight (demo_kit_env.RangedDuelEnv): start 8-30 blocks apart, the
episode ends when the opponent is within 4 blocks (melee takes over), the learner is out of ammo,
or someone dies. Branching DQN (item: bow/crossbow, move, jump, click: start/stop using), same 71
inputs as the axe-kit bot, trained from scratch.

Shields: the opponents carry one. ArrowShieldOpponent raises it when the learner draws a bow or
holds a loaded crossbow; a blocked arrow deals 0 damage, is gone (6 arrows total) and costs
BLOCKED_ARROW_COST. The inputs show opp_blocking / opp_using, so the bot can learn to hold the
draw (or the loaded crossbow) until the shield drops instead of shooting into it.

    python train_ranged.py --seed 1                          # train (runs/demo/ranged/ranged_s1*.pt)
    python train_ranged.py --eval runs/demo/ranged/ranged_s1_best.pt --games 50
    python train_ranged.py --scripted naive --games 50       # baseline: shoots at full draw
    python train_ranged.py --scripted patient --games 50     # baseline: waits for the shield to drop
"""

import argparse
import os
import random
import time
from collections import Counter, deque

import numpy as np
import torch

import kits as K
from branch_dqn import BranchDQNAgent
from demo_env import MixedOpponent
from demo_kit_env import (RangedDuelEnv, ArrowShieldOpponent, KiterOpponent, DEMO_KIT_OBS_DIM,
                          BLOCKED_ARROW_COST, UNUSED_ARROW_COST, branch_sizes, branch_noop, hold_explore, _opt)
from environment import DMG_TAKEN_W
from kit_env import HOLD_BOW, HOLD_CROSSBOW, USE_START, USE_STOP
from train_dqn import PassiveOpponent

KIT = "ranged"
EVAL_SEED = 12345
EVAL_SETS = {
    "rush": lambda s: ArrowShieldOpponent(seed=s, mode="rush"),
    "turtle": lambda s: ArrowShieldOpponent(seed=s, mode="turtle"),
    "plain": lambda s: ArrowShieldOpponent(seed=s, mode="plain"),
    "kiter": lambda s: KiterOpponent(seed=s),
    "still": lambda s: PassiveOpponent(seed=s, mode="still", react=8),
}
STAT_KEYS = ("shots", "hits", "blocked", "dealt", "taken")


def make_train_opponent(seed, weights):
    return MixedOpponent([ArrowShieldOpponent(seed=seed + 1),     # rush / turtle / plain
                          KiterOpponent(seed=seed + 2),
                          PassiveOpponent(seed=seed + 3)], weights, seed=seed)


class ScriptedShooter:
    """Baseline policies (they read the env directly). naive: shoot at full draw / at once with a
    loaded crossbow. patient: the same, but hold the shot while the opponent's shield is up."""

    def __init__(self, patient):
        self.patient = patient
        self.item_b, self.i_bow = _opt(KIT, "item", HOLD_BOW)
        self.i_xbow = _opt(KIT, "item", HOLD_CROSSBOW)[1]
        self.click_b, self.c_start = _opt(KIT, "click", USE_START)
        self.c_stop = _opt(KIT, "click", USE_STOP)[1]

    def __call__(self, obs, env):
        me, op = env.bot1, env.bot2
        out = [0] * len(branch_sizes(KIT))
        shield = op.use_item() == K.SHIELD and op.shield_cd == 0
        wait = self.patient and shield
        want = K.CROSSBOW if (me.xbow_loaded or me.arrows == 0) else K.BOW
        using = me.use_item() if me.use_hand else None
        if using == K.BOW:
            out[self.click_b] = self.c_stop if me.use_ticks >= K.BOW_FULL_DRAW and not wait else 0
        elif using == K.CROSSBOW:
            out[self.click_b] = self.c_stop if me.use_ticks >= K.CROSSBOW_LOAD_TICKS else 0
        elif me.main_item() != want:
            out[self.item_b] = self.i_xbow if want == K.CROSSBOW else self.i_bow
            out[self.click_b] = self.c_stop if me.use_held else 0
        elif me.use_held:
            out[self.click_b] = self.c_stop                  # just fired: let go
        elif not (want == K.CROSSBOW and me.xbow_loaded and wait):
            out[self.click_b] = self.c_start
        return tuple(out)


def run_games(env, policy, opp, games):
    tot = {k: 0.0 for k in STAT_KEYS}
    ends = Counter()
    for _ in range(games):
        obs, _ = env.reset()
        opp.reset()
        done = False
        while not done:
            obs, _, done, _ = env.step_against(policy(obs, env), opp)
        for k in STAT_KEYS:
            tot[k] += env.stats[k]
        ends[env.stats["end"]] += 1
    m = {k: v / games for k, v in tot.items()}
    m["net"] = m["dealt"] - DMG_TAKEN_W * m["taken"]
    m["ends"] = ends
    return m


def evaluate(policy, games, args):
    """Fixed-seed games vs every EVAL_SETS opponent (fresh env + opponent each time)."""
    out = {}
    for i, (name, mk) in enumerate(EVAL_SETS.items()):
        env = make_env(args, EVAL_SEED + i)
        out[name] = run_games(env, policy, mk(EVAL_SEED + i), games)
    return out


def print_eval(res, prefix="  "):
    for name, m in res.items():
        shots = max(m["shots"], 1e-9)
        ends = " ".join(f"{k}={v}" for k, v in sorted(m["ends"].items()))
        print(f"{prefix}{name:7s} net={m['net']:+6.2f}  dealt={m['dealt']:5.2f}  "
              f"taken={m['taken']:5.2f}  shots={m['shots']:4.1f}  hit={m['hits'] / shots:4.0%}  "
              f"blocked={m['blocked'] / shots:4.0%}  [{ends}]")
    print(f"{prefix}score={np.mean([m['net'] for m in res.values()]):+.3f}")


def make_env(args, seed):
    return RangedDuelEnv(seed=seed, xbow_preload=args.xbow_preload, blocked_cost=args.blocked_cost,
                         unused_cost=args.unused_cost)


def make_agent(args):
    return BranchDQNAgent(DEMO_KIT_OBS_DIM, branch_sizes(KIT), explore_noop=branch_noop(KIT),
                          lr=args.lr, eps_decay=args.eps_decay,
                          hold_explore=None if args.no_hold_explore else hold_explore(KIT))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=10, help="games per eval opponent")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--train-every", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps-decay", type=float, default=0.9993, help="per-episode epsilon decay")
    ap.add_argument("--xbow-preload", type=float, default=0.5)
    ap.add_argument("--blocked-cost", type=float, default=BLOCKED_ARROW_COST)
    ap.add_argument("--unused-cost", type=float, default=UNUSED_ARROW_COST,
                    help="cost per arrow left when the phase ends at NEAR or on time")
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights")
    ap.add_argument("--init-eps", type=float, default=0.3)
    ap.add_argument("--init-warmup", type=int, default=20000,
                    help="with --init: ticks stored before the first update")
    ap.add_argument("--opp-weights", type=float, nargs=3, default=[0.65, 0.2, 0.15],
                    metavar=("SHIELD", "KITER", "PASSIVE"),
                    help="training opponent mix: ArrowShieldOpponent (rush/turtle/plain), "
                         "KiterOpponent, PassiveOpponent")
    ap.add_argument("--no-hold-explore", action="store_true")
    ap.add_argument("--out-dir", default="runs/demo/ranged")
    ap.add_argument("--tag", default=None, help="filename stem (default ranged_s<seed>)")
    ap.add_argument("--eval", default=None, metavar="CKPT", help="evaluate a checkpoint and exit")
    ap.add_argument("--scripted", choices=("naive", "patient"), default=None,
                    help="evaluate a scripted baseline and exit")
    ap.add_argument("--games", type=int, default=30, help="games per opponent for --eval/--scripted")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    if args.scripted:
        print(f"scripted {args.scripted}, {args.games} games per opponent")
        print_eval(evaluate(ScriptedShooter(args.scripted == "patient"), args.games, args))
        return
    agent = make_agent(args)
    greedy = lambda obs, env: agent.act(obs, greedy=True)    # noqa: E731
    if args.eval:
        agent.load(args.eval)
        print(f"{args.eval}, {args.games} games per opponent")
        print_eval(evaluate(greedy, args.games, args))
        return

    warmup = 0
    if args.init:
        agent.load(args.init)
        agent.eps = args.init_eps
        warmup = args.init_warmup
    tag = args.tag or f"ranged_s{args.seed}" + ("_ft" if args.init else "")
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, f"{tag}.pt")
    ckpt_best = os.path.join(args.out_dir, f"{tag}_best.pt")
    metrics_path = os.path.join(args.out_dir, f"{tag}_metrics.csv")
    cols = [f"{n}_{k}" for n in EVAL_SETS for k in ("net",) + STAT_KEYS]
    with open(metrics_path, "w", encoding="utf-8") as mf:
        mf.write("episode,avg_td,eps," + ",".join(cols) + ",score,score_ema\n")
    print(f"[run] tag={tag} seed={args.seed} episodes={args.episodes} "
          f"sizes={branch_sizes(KIT)} opp_weights={args.opp_weights} "
          f"blocked_cost={args.blocked_cost} unused_cost={args.unused_cost} "
          f"hold_explore={not args.no_hold_explore} init={args.init}")

    env = make_env(args, args.seed)
    foe = make_train_opponent(args.seed + 1_000_003, args.opp_weights)
    recent_td = deque(maxlen=5000)
    train_stats = {k: 0.0 for k in STAT_KEYS}
    train_n = 0
    best, score_ema, tick = -1e9, None, 0
    t0 = time.time()

    for ep in range(args.episodes):
        obs, _ = env.reset()
        foe.reset()
        agent.end_hold()
        done = False
        while not done:
            a = agent.act(obs)
            obs2, r, done, _ = env.step_against(a, foe)
            agent.remember(obs, a, r, obs2, float(done))
            recent_td.append(agent.td_error(obs, a, r, obs2, float(done)))
            tick += 1
            if tick % args.train_every == 0 and tick >= warmup:
                agent.learn()
            obs = obs2
        agent.decay_epsilon()
        for k in STAT_KEYS:
            train_stats[k] += env.stats[k]
        train_n += 1

        if (ep + 1) % args.log_every == 0:
            s = {k: v / train_n for k, v in train_stats.items()}
            print(f"ep {ep + 1:6d}  avg_td={np.mean(recent_td):7.3f}  eps={agent.eps:.3f}  "
                  f"{(ep + 1) / (time.time() - t0):.2f} ep/s  | train: shots={s['shots']:.1f} "
                  f"hits={s['hits']:.1f} blocked={s['blocked']:.1f} dealt={s['dealt']:.2f} "
                  f"taken={s['taken']:.2f}", flush=True)
            train_stats = {k: 0.0 for k in STAT_KEYS}
            train_n = 0

        if (ep + 1) % args.eval_every == 0:
            res = evaluate(greedy, args.eval_games, args)
            score = float(np.mean([m["net"] for m in res.values()]))
            score_ema = score if score_ema is None else 0.3 * score + 0.7 * score_ema
            print(f"  [eval ep {ep + 1}] ema={score_ema:+.3f}")
            print_eval(res, prefix="    ")
            vals = [f"{res[n][k]:.4f}" for n in EVAL_SETS for k in ("net",) + STAT_KEYS]
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(f"{ep + 1},{np.mean(recent_td):.5f},{agent.eps:.4f},"
                         + ",".join(vals) + f",{score:.5f},{score_ema:.5f}\n")
            agent.save(ckpt)
            if score_ema > best:
                best = score_ema
                agent.save(ckpt_best)
                print(f"  new best score (ema) {score_ema:+.3f}", flush=True)

    agent.save(ckpt)
    print(f"Done. Saved {ckpt}  (best: {ckpt_best}, metrics: {metrics_path})")


if __name__ == "__main__":
    main()
