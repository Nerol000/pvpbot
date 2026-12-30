"""Demo only: a PPO version of the sword-kit demo bot.

Same game, opponents and best-checkpoint rule as the DQN sword demo bot (runs/demo/dqn_kit_sword2:
teacher + 30% passive/hit-and-run with random start + 30% of the rest vs the demo6 rival bot).
The PPO update is ppo/ppo_agent.PPOAgent unchanged; only the networks are ReLU (same layout as the
DQN Q-network), so the mod's NeuralPolicy runs the exported actor as is (argmax of the logits).
Study 1 / Study 2 code is imported, never changed.

Train:   python train_ppo_demo.py --seed 1
Eval:    python train_ppo_demo.py --eval <ckpt.pt> [--games 30]     (PPO or DQN sword checkpoint)
Export:  python train_ppo_demo.py --export <ckpt.pt> <policy_kit.json>
"""
import argparse
import json
import os
import random
import time
from argparse import Namespace
from collections import deque

import numpy as np
import torch
import torch.nn as nn

import train_dqn as T
from demo_env import HitAndRunOpponent, MixedOpponent
from demo_kit_env import (DEMO_KIT_ACTION_NAMES, DEMO_KIT_OBS_DIM, DEMO_KIT_OBS_NAMES, HEALTH_OBS,
                          LEARNER_ACTIONS, DemoPolicyOpponent, num_actions)
from environment import MAX_HEALTH
from ppo.ppo_agent import PPOAgent

KIT = "sword"
HERE = os.path.dirname(os.path.abspath(__file__))
RIVAL = os.path.join(HERE, "runs", "demo", "dqn_demo6",
                     "dqn_mt_p30_rsp_demo_champion_s3_ep20000_best.pt")


def relu_mlp(inp, hidden, out, out_gain):
    net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, out))
    lin = [m for m in net if isinstance(m, nn.Linear)]
    for i, m in enumerate(lin):
        nn.init.orthogonal_(m.weight, out_gain if i == len(lin) - 1 else np.sqrt(2))
        nn.init.zeros_(m.bias)
    return net


class DemoPPOAgent(PPOAgent):
    """PPOAgent with ReLU actor/critic (Java NeuralPolicy is ReLU only) and a DQN-style act()."""

    def __init__(self, obs_dim, n_actions, hidden=128, lr=3e-4, seed=0, **kw):
        super().__init__(obs_dim, n_actions, hidden=hidden, lr=lr, seed=seed, **kw)
        self.actor = relu_mlp(obs_dim, hidden, n_actions, 0.01)
        self.critic = relu_mlp(obs_dim, hidden, 1, 1.0)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) +
                                    list(self.critic.parameters()), lr=lr, eps=1e-5)

    def act(self, obs, greedy=True):
        return self.greedy(obs)


class ReturnScaler:
    """Divides rewards by the running std of the discounted return (usual PPO reward scaling),
    so the critic loss does not swamp the shared gradient clip."""

    def __init__(self, gamma):
        self.gamma, self.ret = gamma, 0.0
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r
        self.n += 1
        d = self.ret - self.mean
        self.mean += d / self.n
        self.m2 += d * (self.ret - self.mean)
        if done:
            self.ret = 0.0
        std = (self.m2 / self.n) ** 0.5 if self.n > 1 else 1.0
        return r / max(std, 1e-3)


def env_args(seed):
    return Namespace(kit=KIT, max_steps=None, seed=seed, demo_mechanics=True, branching=False,
                     xbow_preload=0.0, match_tabular=False, opponent="teacher")


def load_agent(path):
    state = torch.load(path, map_location="cpu")
    n = num_actions(KIT)
    if "actor" in state:
        agent = DemoPPOAgent(DEMO_KIT_OBS_DIM, n, hidden=state.get("hidden", 128))
        agent.load(path)
        return agent, "ppo"
    from dqn import DQNAgent
    agent = DQNAgent(DEMO_KIT_OBS_DIM, n, device=torch.device("cpu"))
    agent.load(path)
    return agent, "dqn"


def eval_suite(agent, games, rival=RIVAL):
    """Fixed-seed fights vs 6 opponents; same seeds for every checkpoint, so PPO vs DQN is fair."""
    ns = env_args(T.EVAL_SEED)
    out = {}
    env, _, _ = T.make_env(ns, seed=T.EVAL_SEED)
    out["champion"] = T.evaluate(env, agent, T.make_eval_opponent(ns), games)
    for mode in T.PassiveOpponent.MODES:
        env, _, _ = T.make_env(ns, seed=T.EVAL_SEED)
        out[mode] = T.evaluate(env, agent, T.PassiveOpponent(seed=T.EVAL_SEED, mode=mode, react=8),
                               games)
    env, _, _ = T.make_env(ns, seed=T.EVAL_SEED)
    out["hit&run"] = T.evaluate(env, agent, HitAndRunOpponent(seed=T.EVAL_SEED), games)
    env, _, _ = T.make_env(ns, seed=T.EVAL_SEED + 1)
    env.sticky_bot2 = True
    out["demo6"] = T.evaluate(env, agent, DemoPolicyOpponent(rival, seed=T.EVAL_SEED), games)
    return out


def export(ckpt, out_path):
    from kit_env import kit_spec
    agent, kind = load_agent(ckpt)
    if kind != "ppo":
        raise SystemExit("not a PPO checkpoint; use demo_kit_env.py for DQN")
    lin = [m for m in agent.actor if isinstance(m, nn.Linear)]
    with torch.no_grad():                    # health inputs were always 1.0 in training
        for i in HEALTH_OBS:
            lin[0].bias += lin[0].weight[:, i]
            lin[0].weight[:, i] = 0.0
    spec = kit_spec(KIT)
    spec["obs_names"] = DEMO_KIT_OBS_NAMES
    spec["action_names"] = [DEMO_KIT_ACTION_NAMES[a] for a in LEARNER_ACTIONS[KIT]]
    layers = [{"w": m.weight.tolist(), "b": m.bias.tolist()} for m in lin]
    # Check: the JSON net (ReLU hidden, argmax) picks the same action as the PPO actor.
    ref, _ = load_agent(ckpt)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        o = rng.uniform(-1, 1, DEMO_KIT_OBS_DIM).astype(np.float32)
        o[list(HEALTH_OBS)] = 1.0
        x = o.astype(np.float64)
        for k, L in enumerate(layers):
            x = np.asarray(L["w"]) @ x + np.asarray(L["b"])
            if k < len(layers) - 1:
                x = np.maximum(x, 0.0)
        if int(np.argmax(x)) != ref.greedy(o):
            raise SystemExit("export check failed: JSON net and PPO actor disagree")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"obs_dim": DEMO_KIT_OBS_DIM, "actions": len(spec["action_names"]),
                   "layers": layers, **spec}, f)
    print(f"Wrote {out_path}  (kit={KIT}, obs_dim={DEMO_KIT_OBS_DIM}, "
          f"outputs={len(spec['action_names'])}; check vs actor OK)")
    print("Copy it to: RL/Bot/src/main/resources/assets/pvp_bot/policy_kit.json")


def train(a):
    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    ns = env_args(a.seed)
    env, obs_dim, n_act = T.make_env(ns)
    passive_env, _, _ = T.make_env(ns, seed=T.EVAL_SEED)
    rival_env, _, _ = T.make_env(ns, seed=T.EVAL_SEED + 1)
    rival_env.sticky_bot2 = True
    eval_opp = T.make_eval_opponent(ns)
    still_opp = T.PassiveOpponent(seed=T.EVAL_SEED, mode="still", react=8)
    rival_eval_opp = DemoPolicyOpponent(a.rival, seed=T.EVAL_SEED)

    agent = DemoPPOAgent(obs_dim, n_act, hidden=a.hidden, lr=a.lr, seed=a.seed,
                         ent_coef=a.ent_coef)
    teacher = T.make_opponent(ns)
    passive_opp = MixedOpponent([T.PassiveOpponent(seed=a.seed + 1_000_003),
                                 HitAndRunOpponent(seed=a.seed + 4_000_003)],
                                [0.6, 0.4], seed=a.seed + 5_000_003)
    rival_opp = DemoPolicyOpponent(a.rival, seed=a.seed + 6_000_003)
    passive_rng = random.Random(a.seed + 2_000_003)
    start_rng = random.Random(a.seed + 3_000_003)
    rival_rng = random.Random(a.seed + 7_000_003)
    scaler = ReturnScaler(agent.gamma)

    tag = f"ppo_{KIT}_p{round(a.passive_prob * 100)}_rsp_demo_rival_teacher_s{a.seed}_ep{a.episodes}"
    os.makedirs(a.out_dir, exist_ok=True)
    ckpt = os.path.join(a.out_dir, f"{tag}.pt")
    ckpt_best = os.path.join(a.out_dir, f"{tag}_best.pt")
    metrics = os.path.join(a.out_dir, f"{tag}_metrics.csv")
    with open(metrics, "w", encoding="utf-8") as f:
        f.write("episode,updates,avg_td,champ_hd,champ_win,still_hd,rival_hd,rival_win,"
                "score,score_ema,avg_steps\n")
    print(f"[run] tag={tag} obs={obs_dim} actions={n_act} lr={a.lr} ent={a.ent_coef} "
          f"passive={a.passive_prob} rival_prob={a.rival_prob}", flush=True)

    recent_td = deque(maxlen=5000)
    best, score_ema = -1e9, None
    n_passive = n_rival = 0
    t0 = time.time()
    for ep in range(a.episodes):
        passive = passive_rng.random() < a.passive_prob
        rival = not passive and rival_rng.random() < a.rival_prob
        foe = passive_opp if passive else rival_opp if rival else teacher
        env.sticky_bot2 = rival
        obs, _ = env.reset()
        if passive or rival:
            obs = T.random_start(env, start_rng)
        foe.reset()
        logits, v = agent.evaluate(obs)
        done = False
        while not done:
            act, logp = agent.sample(logits)
            obs2, r, done, _ = env.step_against(act, foe)
            rs = scaler(r, done)
            d = float(done)
            logits2, v2 = agent.evaluate(obs2)
            td = abs(rs + agent.gamma * v2 * (1.0 - d) - v)
            recent_td.append(td)
            if foe is teacher:
                teacher.feedback(td)
            agent.store(obs, act, logp, rs, d, v)
            if agent.full():
                agent.update(last_value=v2)
                logits2, v2 = agent.evaluate(obs2)
            obs, logits, v = obs2, logits2, v2
        if passive:
            n_passive += 1
        elif rival:
            n_rival += 1
        else:
            teacher.behavior_summary()

        if (ep + 1) % a.log_every == 0:
            print(f"ep {ep + 1:6d}  avg_td={np.mean(recent_td):6.3f}  updates={agent.updates}  "
                  f"entropy={agent.last_stats.get('entropy', float('nan')):.3f}  "
                  f"kl={agent.last_stats.get('approx_kl', float('nan')):.4f}  "
                  f"{(ep + 1) / (time.time() - t0):.2f} ep/s  passive_eps={n_passive}  "
                  f"rival_eps={n_rival}", flush=True)

        if (ep + 1) % a.eval_every == 0:
            m = T.evaluate(env, agent, eval_opp, a.eval_episodes)
            p = T.evaluate(passive_env, agent, still_opp, T.PASSIVE_EVAL_EPISODES)
            rv = T.evaluate(rival_env, agent, rival_eval_opp, a.eval_episodes)
            score = (m["health_diff"] + p["health_diff"] + rv["health_diff"]) / 3.0
            score_ema = score if score_ema is None else 0.3 * score + 0.7 * score_ema
            print(f"  [eval] champ hd={m['health_diff']:+.3f} win={m['win_rate']:.0%} "
                  f"ttk={m['avg_steps']:.0f}t | still hd={p['health_diff']:+.3f} | "
                  f"rival hd={rv['health_diff']:+.3f} win={rv['win_rate']:.0%} | "
                  f"score={score:+.3f} ema={score_ema:+.3f}", flush=True)
            with open(metrics, "a", encoding="utf-8") as f:
                f.write(f"{ep + 1},{agent.updates},{np.mean(recent_td):.6f},"
                        f"{m['health_diff']:.6f},{m['win_rate']:.6f},{p['health_diff']:.6f},"
                        f"{rv['health_diff']:.6f},{rv['win_rate']:.6f},{score:.6f},"
                        f"{score_ema:.6f},{m['avg_steps']:.3f}\n")
            agent.save(ckpt)
            if score_ema > best:
                best = score_ema
                agent.save(ckpt_best)
                print(f"  new best score (ema) {score_ema:+.3f}", flush=True)
    agent.save(ckpt)
    print(f"Done. Saved {ckpt}  (best: {ckpt_best}, metrics: {metrics})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=15000)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "runs", "demo", "ppo_kit_sword"))
    ap.add_argument("--rival", default=RIVAL)
    ap.add_argument("--passive-prob", type=float, default=0.3)
    ap.add_argument("--rival-prob", type=float, default=0.3,
                    help="fraction of the non-passive episodes vs --rival")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--eval", default=None, help="evaluate this PPO or DQN sword checkpoint")
    ap.add_argument("--games", type=int, default=30, help="games per opponent with --eval")
    ap.add_argument("--export", nargs=2, metavar=("CKPT", "JSON"), default=None)
    a = ap.parse_args()
    if a.export:
        export(*a.export)
    elif a.eval:
        torch.set_num_threads(a.threads)
        agent, kind = load_agent(a.eval)
        print(f"{kind}: {a.eval}  ({a.games} games per opponent; hp = health lead out of 20)")
        for name, m in eval_suite(agent, a.games, a.rival).items():
            print(f"  {name:9s} win={m['win_rate']:4.0%}  hp={m['health_diff'] * MAX_HEALTH:+6.1f}  "
                  f"ttk={m['avg_steps']:4.0f}t")
    else:
        train(a)


if __name__ == "__main__":
    main()
