"""Shared pieces for Study 2: roles, start positions, fixed evaluation sets, evaluation, genome
distance. Used by train_study2.py, study2_check.py and (later) tournament.py / analyze_study2.py.

Evaluation sets (fixed before any main run; every run sees exactly the same fights):
    A  checkpoint evaluation vs the Original fighter, every --eval-every episodes   (M1)
    B  Mentor's reward signal only (same fighter, different starts and env seed)
    C  final test of each saved snapshot vs all 5 fighters                          (M2, M3)
    D  tournament starts
Each set = a list of start positions from its own seed + its own DuelEnv seed + a freshly built
fighter, so a frozen policy always gets the same result on the same set.
"""

import hashlib
import math
import random

import numpy as np

from environment import DuelEnv, MAX_HEALTH
from core.opponents import ParameterizedFSM, AdaptiveTeacher, ImprovementTeacher
from core.study2_opponents import EvolvedChampion, Pacer, Randomizer
from robustness_eval import make_evaluator
from train_tabular import _LEARNER_ACTION_CATEGORY

ROLES = ["fixed_champion", "evolved_champion", "surpriser", "mentor", "pacer", "randomizer"]
FIGHTERS = ["wtap", "defensive", "strafer", "beginner", "aggressive"]   # wtap = Original
UNSEEN_FIGHTERS = FIGHTERS[1:]

ENV_KWARGS = dict(max_steps=1200, time_penalty=0.0, reward_mode="discrete")
START_LO, START_HI = 4.0, 12.0        # random start distance (blocks)
SET_SEEDS = {"A": 1001, "B": 2002, "C": 3003, "D": 4004}

BEHAVIOR_KEYS = ["attack_rate", "retreat_rate", "strafe_rate", "approach_rate",
                 "idle_rate", "avg_distance"]


def make_role(role, seed, pacer_variant="B", pacer_penalty=1.0):
    if role == "fixed_champion":
        return ParameterizedFSM.champion(seed=seed)
    if role == "evolved_champion":
        return EvolvedChampion(seed=seed)
    if role == "surpriser":
        return AdaptiveTeacher(name="surpriser", seed=seed)
    if role == "mentor":
        return ImprovementTeacher(name="mentor", seed=seed)
    if role == "pacer":
        return Pacer(seed=seed, variant=pacer_variant, penalty=pacer_penalty)
    if role == "randomizer":
        return Randomizer(seed=seed)
    raise ValueError(role)


# ------------------------------------------------------------------ start positions
def sample_start(rng, lo=START_LO, hi=START_HI):
    """(distance, angle, yaw1, yaw2): bot2 `distance` blocks from bot1 in a random direction,
    both facing random ways."""
    return (rng.uniform(lo, hi), rng.uniform(0.0, 2.0 * math.pi),
            rng.uniform(-180.0, 180.0), rng.uniform(-180.0, 180.0))


def make_starts(set_name, n, lo=START_LO, hi=START_HI):
    rng = random.Random(SET_SEEDS[set_name])
    return [sample_start(rng, lo, hi) for _ in range(n)]


def starts_hash(starts):
    if all(s is None for s in starts):          # --fixed-start (Study 1's start positions)
        return f"fixed{len(starts)}"
    return hashlib.sha256(repr([tuple(round(v, 9) for v in s) for s in starts])
                          .encode()).hexdigest()[:12]


def place(env, start):
    """Re-place both bots after env.reset() and recompute the env's reward baselines the same
    way DuelEnv.reset() does. start=None keeps Study 1's fixed start."""
    if start is None:
        return
    d, ang, yaw1, yaw2 = start
    env.bot1.reset(0.0, 0.0, yaw1)
    env.bot2.reset(d * math.cos(ang), d * math.sin(ang), yaw2)
    env._prev_dist = env._dist()
    env._prev_aim1 = env._aim_error(env.bot1, env.bot2)
    env._prev_aim2 = env._aim_error(env.bot2, env.bot1)
    env._prev_db1, env._prev_dir1 = env._state_buckets(env.bot1, env.bot2)


# ------------------------------------------------------------------ genomes
def current_genome(opp):
    """The genome the opponent is playing right now (call after opp.reset())."""
    if hasattr(opp, "current_genome"):
        return opp.current_genome()
    if isinstance(opp, AdaptiveTeacher):
        return opp._genome[opp._active]
    if isinstance(opp, ParameterizedFSM):
        return opp.params
    raise TypeError(type(opp))


FIGHTER_GENOMES = {f: make_evaluator(f).params for f in UNSEEN_FIGHTERS}
NUMERIC_GENOME_KEYS = list(AdaptiveTeacher.PARAM_SPACE)


def genome_distance(g, h):
    """Distance between two genomes: each numeric search parameter scaled by its search range
    (so 1.0 = the full range), each yes/no parameter counts 0 or 1; Euclidean."""
    s = 0.0
    for k, spec in AdaptiveTeacher.PARAM_SPACE.items():
        s += ((g[k] - h[k]) / (spec[1] - spec[0])) ** 2
    for k in AdaptiveTeacher.BOOL_PARAMS:
        s += float(bool(g[k]) != bool(h[k]))
    return math.sqrt(s)


# ------------------------------------------------------------------ evaluation
def run_fights(policy, fighter, starts, env_seed, track_behavior=False):
    """Frozen `policy(env, me, opp) -> action` plays bot1 against `fighter` once from each start.
    Returns health_diff / win_rate / dmg_ratio / avg_steps / timeout_rate (+ learner behavior)."""
    env = DuelEnv(seed=env_seed, **ENV_KWARGS)
    foe = make_evaluator(fighter)           # fresh -> same fighter randomness on every call
    wins = timeouts = steps = 0
    hdiff = dealt = taken = 0.0
    counts = {"attack": 0, "retreat": 0, "strafe": 0, "approach": 0, "idle": 0}
    dist_sum = 0.0
    for st in starts:
        env.reset()
        place(env, st)
        if foe is not None:
            foe.reset()
        done = False
        while not done:
            a = policy(env, env.bot1, env.bot2)
            if track_behavior:
                cat = _LEARNER_ACTION_CATEGORY.get(a)
                if cat is not None:
                    counts[cat] += 1
                dist_sum += env._dist()
            if foe is None:
                _, _, done, info = env.step_eval(a)
            else:
                _, _, done, info = env.step_against(a, foe)
            dealt += info["dmg_dealt"]
            taken += info["dmg_taken"]
            steps += 1
        if env.bot2.health <= 0 < env.bot1.health:
            wins += 1
        if env.bot1.health > 0 and env.bot2.health > 0:
            timeouts += 1
        hdiff += (max(0.0, env.bot1.health) - max(0.0, env.bot2.health)) / MAX_HEALTH
    n = len(starts)
    out = {"health_diff": hdiff / n, "win_rate": wins / n,
           "dmg_ratio": dealt / max(taken, 1e-6), "avg_steps": steps / n,
           "timeout_rate": timeouts / n}
    if track_behavior:
        t = max(steps, 1)
        out["behavior"] = {**{f"{k}_rate": v / t for k, v in counts.items()},
                           "avg_distance": dist_sum / t}
    return out


# ------------------------------------------------------------------ learner inputs
_ONE_HOT = np.eye(DuelEnv.NUM_STATES, dtype=np.float32)


def coarse_obs(env, me, opp):
    """The Q-table's view for a DQN: one-hot of state_index (48 boxes = distance 3 x
    direction 8 x charged 2)."""
    return _ONE_HOT[env.state_index(me, opp)]


def full_obs(env, me, opp):
    return env._observe(me, opp)


def obs_fn(coarse):
    return coarse_obs if coarse else full_obs


def obs_dim(coarse):
    from environment import OBS_DIM
    return DuelEnv.NUM_STATES if coarse else OBS_DIM


# ------------------------------------------------------------------ saved policies
def learner_name(learner, hidden, coarse=False):
    return "qtable" if learner == "qtable" else f"{learner}{hidden}" + ("c" if coarse else "")


def load_policy(path, learner, hidden=128, coarse=False):
    """Policy from a saved snapshot. Works for either side: policy(env, me, opp)."""
    if learner == "ppo":
        from ppo.ppo_learner import load_policy as ppo_load_policy
        return ppo_load_policy(path, hidden, coarse)
    if learner == "qtable":
        from core.tabular import TabularQLearner
        q = TabularQLearner(DuelEnv.NUM_STATES)
        q.load(path)
        table = q.table
        return lambda env, me, opp: table.best_action(env.state_index(me, opp))
    import torch
    from dqn import DQNAgent
    from environment import NUM_ACTIONS
    agent = DQNAgent(obs_dim(coarse), NUM_ACTIONS, device=torch.device("cpu"), hidden=hidden)
    agent.load(path)
    obs = obs_fn(coarse)
    return lambda env, me, opp: agent.act(obs(env, me, opp), greedy=True)
