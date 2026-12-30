"""Train the Double-DQN learner against the H1/H2 opponents (champion / teacher / improve).

This is the neural counterpart of train_tabular.py: same opponents, same eval cadence, same
metrics CSV columns (so analyze.py reads both), but the learner is the DQNAgent from dqn.py on
continuous observations. New file only -- train.py (self-play) and train_tabular.py are unchanged.

    python train_dqn.py --opponent champion                    # legacy env, 13 obs / 15 actions
    python train_dqn.py --opponent teacher --kit sword         # realistic sword kit
    python train_dqn.py --opponent improve --kit axe           # axe kit (shield, bow, crossbow)
    python train_dqn.py --eval --tag <tag>                     # greedy eval of <tag>_best.pt
    python train_dqn.py --opponent teacher --match-tabular     # same reward as train_tabular.py
    python train_dqn.py --opponent teacher --passive-prob 0.2  # 20% episodes vs a passive foe
    python train_dqn.py --opponent teacher --random-start      # random start distance/facing

Eval yardstick (fixed for every arm so numbers are comparable):
    no kit  -> the scripted w-tap (env.step_eval), exactly as train_tabular.py
    kit     -> KitFSM.champion with a fixed seed, re-created at every eval
Every eval also plays a few fights vs a STANDING-STILL opponent (separate env, so the main
numbers are unaffected) and logs them to <tag>_passive_eval.csv: a bot that never learned to
walk up to someone scores ~0 there.

--match-tabular : discrete reward + no per-tick cost, exactly the train_tabular.py defaults, so a
                  Q-table vs neural comparison differs only in the learner.
--passive-prob P: each training episode, with probability P, the learner fights a PassiveOpponent
                  (stands / strafes / backs off, hits back only in reach) instead of the H1
                  opponent, so it must learn to approach. The H1 opponent gets no reset,
                  feedback or behaviour logging for those episodes. With P > 0 the best
                  checkpoint is chosen by the average of the main and standing-still scores.
--random-start  : every training episode starts the opponent 3-40 blocks away in a random
                  direction, with both bots facing random ways (default: always 10 blocks,
                  face to face). Evals keep the fixed start so numbers stay comparable.
--random-start-passive : same, but only in the passive-opponent episodes; fights vs the H1
                  opponent keep the normal face-to-face start.
--rival CKPT    : demo kit bot only. A share (--rival-prob) of the non-passive episodes is vs the
                  trained demo bot (mod `neural` brain) in CKPT, and the best checkpoint also
                  counts the score vs it.
--branching     : demo kit bot only. One output group per control (item / movement / jump / click)
                  so the bot can do one of each in the same tick (branch_dqn.BranchDQNAgent,
                  demo_kit_env BRANCHES). Tag gets _br.
--blocker-prob P: demo kit bot only. A share P of the episodes that are neither passive nor rival
                  is vs demo_kit_env.ShieldWallOpponent (keeps its shield up like a human), so
                  the bot meets real blocking and can learn to disable shields with the axe. The
                  best checkpoint also counts the score vs it. Tag gets _blk.
--blocker-kind  : wall (default, ShieldWallOpponent) or axecrit (AxeCritOpponent: the human
                  axe/shield style -- disables a raised shield, jump crits, only drops its shield
                  when the learner cannot hit back). axecrit tag gets _blkac. bait
                  (BaitOpponent: baits the axe with its shield, then jump-crits at once) tag
                  _blkb; kiter (KiterOpponent: archer / runs off to heal) tag _blkk; mix
                  (MixedKitOpponent: axecrit / bait / kiter per fight) tag _blkmix.
--xbow-preload P: demo kit bot only. Chance per fighter that its crossbow starts loaded. Tag
                  gets _xp<P%>.
--random-start-blocker : demo kit bot only. The --blocker-prob episodes also start 3-40 blocks
                  apart, facing random ways (room for bow / crossbow). Tag gets _rsb.

H1 metric: avg_td = mean per-step |TD error| of the DQN (Double-DQN target, computed per step and
also fed to the TD teacher). H2 metric: health_diff vs the eval yardstick.
"""

import argparse
import os
import random
import time
from collections import deque

import numpy as np
import torch

from dqn import DQNAgent
from environment import (DuelEnv, OBS_DIM, NUM_ACTIONS, MAX_HEALTH, IDLE, ATTACK, BACK,
                         STRAFE_LEFT, STRAFE_RIGHT, LOOK_AT_TARGET, _ray_hits)
from core.opponents import ParameterizedFSM, AdaptiveTeacher, ImprovementTeacher

LEGACY_OPPONENTS = {
    "champion": ParameterizedFSM.champion,
    "teacher": AdaptiveTeacher,
    "improve": ImprovementTeacher,
}
EVAL_SEED = 12345
PASSIVE_EVAL_EPISODES = 3
# --blocker-kind -> (tag part, demo_kit_env class)
BLOCKER_TAGS = {"wall": "_blk", "axecrit": "_blkac", "bait": "_blkb", "kiter": "_blkk",
                "mix": "_blkmix"}
BLOCKER_CLASSES = {"wall": "ShieldWallOpponent", "axecrit": "AxeCritOpponent",
                   "bait": "BaitOpponent", "kiter": "KiterOpponent", "mix": "MixedKitOpponent"}
BEHAVIOR_KEYS = ["attack_rate", "retreat_rate", "strafe_rate", "approach_rate",
                 "idle_rate", "avg_distance"]


class PassiveOpponent:
    """An opponent that never comes to the learner. Per episode it picks a mode -- 'still'
    (stands), 'strafe' (side-steps back and forth) or 'kite' (backs off when closer than 5
    blocks) -- always faces the learner, and swings back only when a charged hit would land
    AND the learner has been in reach for more than `react` ticks (a human-like reaction delay,
    4-12 ticks per episode unless fixed). Without the delay a fully charged, waiting opponent
    always lands the first hit, and the learner learns to hover just outside reach."""
    MODES = ("still", "strafe", "kite")

    def __init__(self, seed=0, mode=None, react=None):
        self.rng = random.Random(seed)
        self.fixed_mode = mode
        self.fixed_react = react
        self.mode = mode or "still"
        self.react = react if react is not None else 8
        self._in_reach = 0
        self._dir = STRAFE_LEFT
        self._t = 0

    def reset(self):
        self.mode = self.fixed_mode or self.rng.choice(self.MODES)
        self.react = self.fixed_react if self.fixed_react is not None else self.rng.randint(4, 12)
        self._in_reach = 0
        self._dir = STRAFE_LEFT
        self._t = self.rng.randint(20, 40)

    def act(self, env, me, opp):
        hits = _ray_hits(me, opp)
        self._in_reach = self._in_reach + 1 if hits else 0
        if hits and self._in_reach > self.react and me.charge >= 0.9:
            return ATTACK
        if env._aim_error(me, opp) > 0.15:
            return LOOK_AT_TARGET
        if self.mode == "still":
            return IDLE
        if self.mode == "kite" and np.hypot(opp.x - me.x, opp.z - me.z) < 5.0:
            return BACK
        self._t -= 1
        if self._t <= 0:
            self._dir = STRAFE_RIGHT if self._dir == STRAFE_LEFT else STRAFE_LEFT
            self._t = self.rng.randint(20, 40)
        return self._dir


def random_start(env, rng, lo=3.0, hi=40.0):
    """Re-place the bots after env.reset(): opponent lo-hi (default 3-40) blocks away in a random
    direction, both facing random ways. Recomputes the reward baselines the same way
    DuelEnv.reset() does."""
    d = rng.uniform(lo, hi)
    ang = rng.uniform(0.0, 2.0 * np.pi)
    env.bot1.reset(0.0, 0.0, rng.uniform(-180.0, 180.0))
    env.bot2.reset(d * np.cos(ang), d * np.sin(ang), rng.uniform(-180.0, 180.0))
    env._prev_dist = env._dist()
    env._prev_aim1 = env._aim_error(env.bot1, env.bot2)
    env._prev_aim2 = env._aim_error(env.bot2, env.bot1)
    env._prev_db1, env._prev_dir1 = env._state_buckets(env.bot1, env.bot2)
    return env._observe(env.bot1, env.bot2)


def make_env(args, seed=None):
    seed = args.seed if seed is None else seed
    if args.kit == "none":
        kw = dict(time_penalty=0.0, reward_mode="discrete") if args.match_tabular else {}
        env_cls = DuelEnv
        obs_dim = OBS_DIM
        n_actions = NUM_ACTIONS
        if args.demo_mechanics:
            from demo_env import DemoDuelEnv, DEMO_OBS_DIM, DEMO_NUM_ACTIONS
            env_cls = DemoDuelEnv
            obs_dim = DEMO_OBS_DIM
            n_actions = DEMO_NUM_ACTIONS
        return env_cls(max_steps=args.max_steps or 1200, seed=seed, **kw), obs_dim, n_actions
    if args.demo_mechanics:
        from demo_kit_env import DemoKitDuelEnv, DEMO_KIT_OBS_DIM, num_actions, branch_sizes
        env = DemoKitDuelEnv(kit=args.kit, max_steps=args.max_steps, seed=seed,
                             branching=args.branching, xbow_preload=args.xbow_preload)
        return env, DEMO_KIT_OBS_DIM, \
            branch_sizes(args.kit) if args.branching else num_actions(args.kit)
    from kit_env import KitDuelEnv, KIT_OBS_DIM, KIT_NUM_ACTIONS
    return KitDuelEnv(kit=args.kit, max_steps=args.max_steps, seed=seed), \
        KIT_OBS_DIM, KIT_NUM_ACTIONS


def make_opponent(args):
    if args.kit == "none":
        return LEGACY_OPPONENTS[args.opponent](seed=args.seed)
    from kit_opponents import KitFSM, KitAdaptiveTeacher, KitImprovementTeacher
    return {"champion": KitFSM.champion, "teacher": KitAdaptiveTeacher,
            "improve": KitImprovementTeacher}[args.opponent](seed=args.seed)


def make_eval_opponent(args):
    if args.kit == "none":
        return None
    from kit_opponents import KitFSM
    return KitFSM.champion(seed=EVAL_SEED)


def td_error(agent, s, a, r, s2, done):
    """|Double-DQN TD error| of one transition (no gradient)."""
    with torch.no_grad():
        x = torch.as_tensor(np.stack([s, s2]), dtype=torch.float32, device=agent.device)
        q = agent.q(x)
        next_a = int(q[1].argmax())
        q_next = float(agent.target(x[1:2])[0, next_a])
        target = r + agent.gamma * q_next * (1.0 - done)
        return abs(target - float(q[0, a]))


def evaluate(env, agent, eval_opp, episodes):
    """Greedy rollout vs the fixed yardstick. Same metrics as train_tabular.evaluate()."""
    wins = 0
    total_dealt = total_taken = total_hdiff = 0.0
    total_steps = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        if eval_opp is not None:
            eval_opp.reset()
        done = False
        while not done:
            a = agent.act(obs, greedy=True)
            if eval_opp is None:
                obs, _, done, info = env.step_eval(a)
            else:
                obs, _, done, info = env.step_against(a, eval_opp)
            total_dealt += info["dmg_dealt"]
            total_taken += info["dmg_taken"]
            total_steps += 1
        if env.bot2.health <= 0 < env.bot1.health:
            wins += 1
        total_hdiff += (max(0.0, env.bot1.health) - max(0.0, env.bot2.health)) / MAX_HEALTH
    n = episodes
    return {
        "health_diff": total_hdiff / n,
        "win_rate": wins / n,
        "dmg_ratio": total_dealt / max(total_taken, 1e-6),
        "avg_steps": total_steps / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", choices=list(LEGACY_OPPONENTS), default="champion")
    ap.add_argument("--kit", choices=["none", "sword", "axe"], default="none",
                    help="none = legacy env (13 obs, 15 actions); sword/axe = kit_env.KitDuelEnv")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="episode tick cap (default 1200 legacy, kit's max_steps for kits)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", action="store_true", help="only evaluate <out-dir>/<tag>_best.pt")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--train-every", type=int, default=4,
                    help="gradient update every N env ticks (every transition is stored)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps-decay", type=float, default=0.9995, help="per-episode epsilon decay")
    ap.add_argument("--hidden", type=int, default=128,
                    help="neurons per hidden layer of the Q-network (default 128 = paper); "
                         "other sizes add _h<N> to the tag")
    ap.add_argument("--out-dir", default="runs_dqn")
    ap.add_argument("--tag", default=None,
                    help="filename stem (default: dqn[_<kit>][_mt][_p<P%>]_<opponent>_s<seed>_ep<episodes>)")
    ap.add_argument("--match-tabular", action="store_true",
                    help="use train_tabular.py's reward (discrete, no per-tick cost); legacy env only")
    ap.add_argument("--passive-prob", type=float, default=0.0,
                    help="fraction of training episodes vs a PassiveOpponent (default 0 = off)")
    ap.add_argument("--random-start", action="store_true",
                    help="random start distance (3-40) and facing for training episodes; legacy env only")
    ap.add_argument("--random-start-passive", action="store_true",
                    help="like --random-start, but only for the passive-opponent episodes")
    ap.add_argument("--demo-mechanics", action="store_true",
                    help="demo bot only: i-frames, sticky keys, jump costs, anti-stalling reward "
                         "(demo_env.py; demo_kit_env.py with --kit)")
    ap.add_argument("--rival", default=None,
                    help="demo kit bot only (--kit + --demo-mechanics): also fight this trained demo "
                         "bot (a demo_env DQN checkpoint, the mod's `neural` brain)")
    ap.add_argument("--rival-prob", type=float, default=0.5,
                    help="fraction of the non-passive training episodes vs --rival")
    ap.add_argument("--branching", action="store_true",
                    help="demo kit bot only: one output group per control (item / move / jump / "
                         "click), all used in the same tick (branch_dqn.py)")
    ap.add_argument("--blocker-prob", type=float, default=0.0,
                    help="demo kit bot only: fraction of the non-passive, non-rival training "
                         "episodes vs a shield-holding opponent (default 0 = off)")
    ap.add_argument("--blocker-kind", choices=list(BLOCKER_TAGS), default="wall",
                    help="opponent for the --blocker-prob episodes")
    ap.add_argument("--xbow-preload", type=float, default=0.0,
                    help="demo kit bot only: chance per fighter that its crossbow starts loaded")
    ap.add_argument("--random-start-blocker", action="store_true",
                    help="demo kit bot only: random start distance/facing in the blocker episodes")
    ap.add_argument("--init", default=None,
                    help="start from this checkpoint's weights instead of from scratch "
                         "(must have the same obs/actions); tag gets _ft")
    ap.add_argument("--init-eps", type=float, default=0.3,
                    help="starting exploration rate with --init (default 0.3)")
    ap.add_argument("--init-warmup", type=int, default=20000,
                    help="with --init: ticks stored before the first update (default 20000)")
    ap.add_argument("--ranged-guide", type=float, default=0.0,
                    help="axe demo kit + branching only: fraction of training episodes where a "
                         "script plays complete bow/crossbow shots while the opponent is far "
                         "(demo_kit_env.RangedGuide); these start 15-30 blocks apart")
    ap.add_argument("--far-start", type=float, default=0.0,
                    help="demo kit only: fraction of the other training episodes that start "
                         "15-30 blocks apart")
    ap.add_argument("--hold-explore", action="store_true",
                    help="axe demo kit + branching only: a randomly started right-click is held "
                         "15-30 ticks (demo_kit_env.hold_explore)")
    args = ap.parse_args()
    if args.match_tabular and args.kit != "none":
        ap.error("--match-tabular only applies to the legacy env (--kit none)")
    ap_rsp = args.random_start_passive
    if args.random_start and args.kit != "none":
        ap.error("--random-start only applies to the legacy env (--kit none)")
    if ap_rsp and args.kit != "none" and not args.demo_mechanics:
        ap.error("--random-start-passive needs the legacy env (--kit none) or --demo-mechanics")
    if args.random_start and ap_rsp:
        ap.error("use only one of --random-start / --random-start-passive")
    if ap_rsp and args.passive_prob <= 0:
        ap.error("--random-start-passive needs --passive-prob > 0")
    if not 0.0 <= args.passive_prob <= 1.0:
        ap.error("--passive-prob must be between 0 and 1")
    if args.rival and (args.kit == "none" or not args.demo_mechanics):
        ap.error("--rival needs --kit sword|axe and --demo-mechanics")
    if args.branching and (args.kit == "none" or not args.demo_mechanics):
        ap.error("--branching needs --kit sword|axe and --demo-mechanics")
    if args.blocker_prob > 0 and (args.kit == "none" or not args.demo_mechanics):
        ap.error("--blocker-prob needs --kit sword|axe and --demo-mechanics")
    if not 0.0 <= args.blocker_prob <= 1.0:
        ap.error("--blocker-prob must be between 0 and 1")
    if args.xbow_preload > 0 and (args.kit == "none" or not args.demo_mechanics):
        ap.error("--xbow-preload needs --kit sword|axe and --demo-mechanics")
    if args.random_start_blocker and args.blocker_prob <= 0:
        ap.error("--random-start-blocker needs --blocker-prob > 0")
    if (args.ranged_guide > 0 or args.hold_explore) and not (args.kit == "axe" and args.branching):
        ap.error("--ranged-guide / --hold-explore need --kit axe --demo-mechanics --branching")
    if args.far_start > 0 and (args.kit == "none" or not args.demo_mechanics):
        ap.error("--far-start needs --kit sword|axe and --demo-mechanics")
    if args.hidden != 128 and args.branching:
        ap.error("--hidden is not supported with --branching")
    if args.hidden < 1:
        ap.error("--hidden must be at least 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env, obs_dim, n_actions = make_env(args)
    passive_env, _, _ = make_env(args, seed=EVAL_SEED)       # own env: no shared RNG with `env`
    passive_eval_opp = PassiveOpponent(seed=EVAL_SEED, mode="still", react=8)
    if args.branching:
        from branch_dqn import BranchDQNAgent
        from demo_kit_env import branch_noop, hold_explore
        agent = BranchDQNAgent(obs_dim, n_actions, explore_noop=branch_noop(args.kit),
                               lr=args.lr, eps_decay=args.eps_decay,
                               hold_explore=hold_explore(args.kit) if args.hold_explore else None)
    else:
        agent = DQNAgent(obs_dim, n_actions, lr=args.lr, eps_decay=args.eps_decay,
                         hidden=args.hidden)
    if args.init and not args.eval:
        agent.load(args.init)
        agent.eps = args.init_eps
    kit_part = "" if args.kit == "none" else f"_{args.kit}"
    mt_part = "_mt" if args.match_tabular else ""
    mt_part += f"_h{args.hidden}" if args.hidden != 128 else ""
    pp_part = f"_p{round(args.passive_prob * 100)}" if args.passive_prob > 0 else ""
    pp_part += "_rs" if args.random_start else ""
    pp_part += "_rsp" if args.random_start_passive else ""
    pp_part += "_demo" if args.demo_mechanics else ""
    pp_part += "_rival" if args.rival else ""
    pp_part += "_br" if args.branching else ""
    pp_part += BLOCKER_TAGS[args.blocker_kind] if args.blocker_prob > 0 else ""
    pp_part += f"_xp{round(args.xbow_preload * 100)}" if args.xbow_preload > 0 else ""
    pp_part += "_rsb" if args.random_start_blocker else ""
    pp_part += f"_rg{round(args.ranged_guide * 100)}" if args.ranged_guide > 0 else ""
    pp_part += f"_far{round(args.far_start * 100)}" if args.far_start > 0 else ""
    pp_part += "_hx" if args.hold_explore else ""
    pp_part += "_ft" if args.init else ""
    tag = args.tag or (f"dqn{kit_part}{mt_part}{pp_part}_{args.opponent}"
                       f"_s{args.seed}_ep{args.episodes}")
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, f"{tag}.pt")
    ckpt_best = os.path.join(args.out_dir, f"{tag}_best.pt")

    if args.eval:
        agent.load(ckpt_best)
        m = evaluate(env, agent, make_eval_opponent(args), episodes=50)
        print(f"Eval (50): hdiff={m['health_diff']:+.3f}  win={m['win_rate']:.0%}  "
              f"dmg-ratio={m['dmg_ratio']:.2f}  ttk={m['avg_steps']:.0f}t")
        p = evaluate(passive_env, agent, passive_eval_opp, PASSIVE_EVAL_EPISODES)
        print(f"vs standing still ({PASSIVE_EVAL_EPISODES}): hdiff={p['health_diff']:+.3f}  "
              f"win={p['win_rate']:.0%}  ttk={p['avg_steps']:.0f}t")
        return

    metrics_path = os.path.join(args.out_dir, f"{tag}_metrics.csv")
    with open(metrics_path, "w", encoding="utf-8") as mf:
        mf.write("episode,avg_td,health_diff,hdiff_ema,hdiff_best,win_rate,dmg_ratio,avg_steps\n")
    behavior_path = os.path.join(args.out_dir, f"{tag}_behavior.csv")
    with open(behavior_path, "w", encoding="utf-8") as bf:
        bf.write("episode," + ",".join(BEHAVIOR_KEYS) + "\n")
    passive_path = os.path.join(args.out_dir, f"{tag}_passive_eval.csv")
    with open(passive_path, "w", encoding="utf-8") as pf:
        pf.write("episode,health_diff,win_rate,avg_steps\n")
    print(f"[run] tag={tag}  opponent={args.opponent}  kit={args.kit}  seed={args.seed}  "
          f"episodes={args.episodes}  obs={obs_dim}  actions={n_actions}  device={agent.device}  "
          f"match_tabular={args.match_tabular}  passive_prob={args.passive_prob}  "
          f"random_start={args.random_start}  random_start_passive={args.random_start_passive}")

    opponent = make_opponent(args)
    passive_opp = PassiveOpponent(seed=args.seed + 1_000_003)
    if args.demo_mechanics:
        # Demo bot: 40% of the passive episodes are vs a human-like hit-and-run player.
        from demo_env import HitAndRunOpponent, MixedOpponent
        passive_opp = MixedOpponent([passive_opp, HitAndRunOpponent(seed=args.seed + 4_000_003)],
                                    [0.6, 0.4], seed=args.seed + 5_000_003)
    passive_rng = random.Random(args.seed + 2_000_003)   # only drawn from when passive_prob > 0
    passive_eps = 0
    start_rng = random.Random(args.seed + 3_000_003)     # only drawn from with --random-start
    rival_opp = None
    if args.rival:
        from demo_kit_env import DemoPolicyOpponent
        rival_opp = DemoPolicyOpponent(args.rival, seed=args.seed + 6_000_003)
        rival_rng = random.Random(args.seed + 7_000_003)
        rival_env, _, _ = make_env(args, seed=EVAL_SEED + 1)
        rival_env.sticky_bot2 = True
        rival_eval_opp = DemoPolicyOpponent(args.rival, seed=EVAL_SEED)
        rival_path = os.path.join(args.out_dir, f"{tag}_rival_eval.csv")
        with open(rival_path, "w", encoding="utf-8") as rf:
            rf.write("episode,health_diff,win_rate,avg_steps\n")
    rival_eps = 0
    blocker_opp = None
    if args.blocker_prob > 0:
        import demo_kit_env
        blocker_cls = getattr(demo_kit_env, BLOCKER_CLASSES[args.blocker_kind])
        blocker_opp = blocker_cls(seed=args.seed + 9_000_003)
        blocker_rng = random.Random(args.seed + 8_000_003)
        blocker_env, _, _ = make_env(args, seed=EVAL_SEED + 2)
        blocker_path = os.path.join(args.out_dir, f"{tag}_blocker_eval.csv")
        with open(blocker_path, "w", encoding="utf-8") as bkf:
            bkf.write("episode,health_diff,win_rate,avg_steps\n")
    blocker_eps = 0
    guide = None
    if args.ranged_guide > 0:
        from demo_kit_env import RangedGuide
        guide = RangedGuide(args.kit, seed=args.seed + 10_000_003)
    guide_rng = random.Random(args.seed + 11_000_003)
    far_rng = random.Random(args.seed + 12_000_003)
    guided_eps = 0
    eval_opp = make_eval_opponent(args)
    opp_feedback = getattr(opponent, "feedback", None)
    opp_improve = getattr(opponent, "improvement_feedback", None)
    prev_eval_hd = None
    if opp_improve is not None:
        prev_eval_hd = evaluate(env, agent, eval_opp, args.eval_episodes)["health_diff"]

    best_score = -1e9
    hdiff_ema = None
    score_ema = None
    hdiff_best = -1e9
    recent_td = deque(maxlen=5000)
    behav_sum = {k: 0.0 for k in BEHAVIOR_KEYS}
    behav_eps = 0
    tick = 0
    warmup = args.init_warmup if args.init else 0
    t0 = time.time()

    for ep in range(args.episodes):
        passive = args.passive_prob > 0 and passive_rng.random() < args.passive_prob
        rival = rival_opp is not None and not passive and rival_rng.random() < args.rival_prob
        blocker = (blocker_opp is not None and not passive and not rival
                   and blocker_rng.random() < args.blocker_prob)
        foe = passive_opp if passive else rival_opp if rival else blocker_opp if blocker \
            else opponent
        if rival_opp is not None:
            env.sticky_bot2 = rival
        guided = guide is not None and guide_rng.random() < args.ranged_guide
        far = guided or (args.far_start > 0 and far_rng.random() < args.far_start)
        obs, _ = env.reset()
        if far:
            obs = random_start(env, start_rng, 15.0, 30.0)
        elif args.random_start or (args.random_start_passive and (passive or rival)) \
                or (args.random_start_blocker and blocker):
            obs = random_start(env, start_rng)
        foe.reset()
        if guided:
            guide.reset()
            guided_eps += 1
        if args.branching:
            agent.end_hold()
        done = False
        while not done:
            a = agent.act(obs)
            if guided:
                a = guide.act(a, env)
            obs2, r, done, _ = env.step_against(a, foe)
            agent.remember(obs, a, r, obs2, float(done))
            td = agent.td_error(obs, a, r, obs2, float(done)) if args.branching \
                else td_error(agent, obs, a, r, obs2, float(done))
            recent_td.append(td)
            if opp_feedback is not None and not (passive or rival or blocker):
                opp_feedback(td)
            tick += 1
            if tick % args.train_every == 0 and tick >= warmup:
                agent.learn()
            obs = obs2
        agent.decay_epsilon()

        if passive:
            passive_eps += 1
        elif rival:
            rival_eps += 1
        elif blocker:
            blocker_eps += 1
        else:
            bs = opponent.behavior_summary()
            for k in BEHAVIOR_KEYS:
                if k in bs:
                    behav_sum[k] += float(bs[k])
            behav_eps += 1

        if (ep + 1) % args.log_every == 0:
            eps_s = (ep + 1) / (time.time() - t0)
            print(f"ep {ep+1:6d}  avg_td={np.mean(recent_td):7.3f}  eps={agent.eps:.3f}  "
                  f"{eps_s:.2f} ep/s  passive_eps={passive_eps}"
                  + (f"  rival_eps={rival_eps}" if rival_opp is not None else "")
                  + (f"  blocker_eps={blocker_eps}" if blocker_opp is not None else "")
                  + (f"  guided_eps={guided_eps}" if guide is not None else ""))

        if (ep + 1) % args.eval_every == 0:
            m = evaluate(env, agent, eval_opp, args.eval_episodes)
            avg_td = float(np.mean(recent_td)) if recent_td else 0.0
            hd = m["health_diff"]
            if opp_improve is not None:
                opp_improve(hd - prev_eval_hd)
                prev_eval_hd = hd
            hdiff_ema = hd if hdiff_ema is None else 0.3 * hd + 0.7 * hdiff_ema
            hdiff_best = max(hdiff_best, hd)
            p = evaluate(passive_env, agent, passive_eval_opp, PASSIVE_EVAL_EPISODES)
            phd = p["health_diff"]
            print(f"  [eval] hdiff={hd:+.3f}  ema={hdiff_ema:+.3f}  best={hdiff_best:+.3f}  "
                  f"win={m['win_rate']:.0%}  dmg-ratio={m['dmg_ratio']:.2f}  ttk={m['avg_steps']:.0f}t  "
                  f"| vs still: hdiff={phd:+.3f} ttk={p['avg_steps']:.0f}t")
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(f"{ep+1},{avg_td:.6f},{hd:.6f},{hdiff_ema:.6f},{hdiff_best:.6f},"
                         f"{m['win_rate']:.6f},{m['dmg_ratio']:.6f},{m['avg_steps']:.3f}\n")
            with open(passive_path, "a", encoding="utf-8") as pf:
                pf.write(f"{ep+1},{phd:.6f},{p['win_rate']:.6f},{p['avg_steps']:.3f}\n")
            agent.save(ckpt)
            # Best checkpoint: main EMA as before; with passive training, the EMA of the
            # average of main and standing-still scores (so the saved bot also approaches).
            score = hd if args.passive_prob == 0 else 0.5 * (hd + phd)
            if rival_opp is not None:
                rv = evaluate(rival_env, agent, rival_eval_opp, args.eval_episodes)
                print(f"  [rival] hdiff={rv['health_diff']:+.3f}  win={rv['win_rate']:.0%}  "
                      f"ttk={rv['avg_steps']:.0f}t")
                with open(rival_path, "a", encoding="utf-8") as rf:
                    rf.write(f"{ep+1},{rv['health_diff']:.6f},{rv['win_rate']:.6f},"
                             f"{rv['avg_steps']:.3f}\n")
                # Main and standing-still scores saturate fast; the rival score decides.
                score = (hd + phd + rv["health_diff"]) / 3.0
            if blocker_opp is not None:
                bk = evaluate(blocker_env, agent, blocker_cls(seed=EVAL_SEED),
                              args.eval_episodes)
                print(f"  [blocker] hdiff={bk['health_diff']:+.3f}  win={bk['win_rate']:.0%}  "
                      f"ttk={bk['avg_steps']:.0f}t")
                with open(blocker_path, "a", encoding="utf-8") as bkf:
                    bkf.write(f"{ep+1},{bk['health_diff']:.6f},{bk['win_rate']:.6f},"
                              f"{bk['avg_steps']:.3f}\n")
                parts = [hd, bk["health_diff"]]
                if args.passive_prob > 0:
                    parts.append(phd)
                if rival_opp is not None:
                    parts.append(rv["health_diff"])
                score = sum(parts) / len(parts)
            score_ema = score if score_ema is None else 0.3 * score + 0.7 * score_ema
            if score_ema > best_score:
                best_score = score_ema
                agent.save(ckpt_best)
                print(f"  new best score (ema) {score_ema:+.3f}")
            if behav_eps > 0:
                with open(behavior_path, "a", encoding="utf-8") as bf:
                    vals = [f"{behav_sum[k] / behav_eps:.6f}" for k in BEHAVIOR_KEYS]
                    bf.write(f"{ep+1}," + ",".join(vals) + "\n")
                behav_sum = {k: 0.0 for k in BEHAVIOR_KEYS}
                behav_eps = 0

    agent.save(ckpt)
    opp_export = getattr(opponent, "export_genome", None)
    if opp_export is not None:
        genome_path = os.path.join(args.out_dir, f"{tag}_genome.json")
        opp_export(genome_path)
        print(f"Exported best {args.opponent} genome -> {genome_path}")
    print(f"Done. Saved {ckpt}  (best: {ckpt_best}, metrics: {metrics_path})")


if __name__ == "__main__":
    main()
