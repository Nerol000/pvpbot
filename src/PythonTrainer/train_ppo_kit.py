"""Demo only: a PPO version of the axe-kit demo DQN bot (runs/demo/dqn_kit_axe_br5).

Same capabilities as that bot in the mod: axe kit (sword, axe, bow, crossbow, shield), the same 71
inputs and the same branching controls -- one choice per tick in each of item (idle / sword / axe /
bow / crossbow), move, jump and click (idle / attack / start using / stop using) -- so it switches
weapons, blocks and attribute-swaps like the DQN bot. The exported json has the same branch layout,
so the mod's KitNeuralBrain loads it unchanged. Export with --noscript: unlike br5, the PPO bot
learns to draw and shoot the bow by itself, and the mod's scripted ranged layer (KitRangedScript),
which br5 needs, fights its own item choices (s1-s3: ~20% wins with the layer vs 85-97% without,
train_ppo_kit.py --eval ... [--noscript]).

Same game and training mix as br5 (train_dqn.py --kit axe --demo-mechanics --branching
--opponent teacher --passive-prob 0.3 --random-start-passive --rival <demo6> --rival-prob 0.3
--blocker-prob 0.6 --blocker-kind mix --xbow-preload 0.5) and the same best-checkpoint score
(EMA of the champion / standing-still / rival / blocker health margins). PPO starts from scratch:
it cannot load DQN weights. Each branch is its own categorical distribution (log-probs and
entropies add up); the actor's output biases start at demo_kit_env.EXPLORE_NOOP, so early random
play mostly keeps its item and keys, like the DQN's exploration. Study 1 / Study 2 code is
imported, never changed.

Train:   python train_ppo_kit.py --seed 1
Eval:    python train_ppo_kit.py --eval <ckpt.pt|teacher> [--games 20]   (with the mod's ranged layer)
Export:  python train_ppo_kit.py --export <ckpt.pt> <policy_kit.json> --noscript
Run from RL/PythonTrainer (the rival and teacher checkpoint paths are relative).
"""
import argparse
import json
import math
import os
import random
import time
from argparse import Namespace
from collections import Counter, deque
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kits as K
import train_dqn as T
from demo_env import HitAndRunOpponent, MixedOpponent
from demo_kit_env import (BRANCHES, DEMO_KIT_ACTION_NAMES, DEMO_KIT_OBS_DIM, DEMO_KIT_OBS_NAMES,
                          HEALTH_OBS, DemoKitDuelEnv, DemoPolicyOpponent, MixedKitOpponent,
                          branch_noop, branch_sizes)
from train_ppo_demo import RIVAL, ReturnScaler, relu_mlp

KIT = "axe"
SIZES = branch_sizes(KIT)
I_SWORD, I_AXE, I_BOW, I_XBOW = 1, 2, 3, 4          # item options in BRANCHES["axe"]


class BranchPPOAgent:
    """PPO (clipped objective, GAE; same update as ppo/ppo_agent.PPOAgent) with one categorical
    head per control branch. ReLU actor/critic so the mod's NeuralPolicy runs the actor as is."""

    def __init__(self, obs_dim, sizes, *, hidden=256, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2,
                 rollout=4096, epochs=10, minibatch=512, ent_coef=0.01, vf_coef=0.5,
                 max_grad_norm=0.5, seed=0):
        self.sizes = list(sizes)
        self.hidden = hidden
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.rollout, self.epochs, self.minibatch = rollout, epochs, minibatch
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.actor = relu_mlp(obs_dim, hidden, sum(self.sizes), 0.01)
        self.critic = relu_mlp(obs_dim, hidden, 1, 1.0)
        with torch.no_grad():
            self.actor[-1].bias.copy_(self._noop_bias())
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()),
                                    lr=lr, eps=1e-5)
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        nb = len(self.sizes)
        self.buf_obs = np.zeros((rollout, obs_dim), dtype=np.float32)
        self.buf_act = np.zeros((rollout, nb), dtype=np.int64)
        self.buf_logp = np.zeros(rollout, dtype=np.float32)
        self.buf_rew = np.zeros(rollout, dtype=np.float32)
        self.buf_done = np.zeros(rollout, dtype=np.float32)
        self.buf_val = np.zeros(rollout, dtype=np.float32)
        self.n = 0
        self.updates = 0
        self.last_stats = {}

    def _noop_bias(self):
        """Initial logits: option 0 ("do nothing") gets EXPLORE_NOOP of the probability."""
        out = []
        for p0, n in zip(branch_noop(KIT), self.sizes):
            out += [math.log(p0)] + [math.log((1.0 - p0) / (n - 1))] * (n - 1)
        return torch.tensor(out, dtype=torch.float32)

    def _log_probs(self, logits):
        return [F.log_softmax(x, dim=-1) for x in torch.split(logits, self.sizes, dim=-1)]

    # ---------------------------------------------------------------- acting
    @torch.no_grad()
    def evaluate(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return self.actor(x)[0], float(self.critic(x)[0, 0])

    @torch.no_grad()
    def sample(self, logits):
        """One option per branch; returns (tuple of options, summed log-prob)."""
        a, logp = [], 0.0
        for lp in self._log_probs(logits):
            i = int(torch.multinomial(lp.exp(), 1, generator=self.gen).item())
            a.append(i)
            logp += float(lp[i])
        return tuple(a), logp

    @torch.no_grad()
    def greedy(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return tuple(int(s.argmax(dim=1).item())
                     for s in torch.split(self.actor(x), self.sizes, dim=1))

    def act(self, obs, greedy=True):
        return self.greedy(obs)

    # ---------------------------------------------------------------- learning
    def store(self, obs, a, logp, r, done, v):
        i = self.n
        self.buf_obs[i], self.buf_act[i], self.buf_logp[i] = obs, a, logp
        self.buf_rew[i], self.buf_done[i], self.buf_val[i] = r, done, v
        self.n += 1

    def full(self):
        return self.n >= self.rollout

    def update(self, last_value):
        n = self.n
        rew, done, val = self.buf_rew[:n], self.buf_done[:n], self.buf_val[:n]
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in range(n - 1, -1, -1):
            nv = last_value if t == n - 1 else val[t + 1]
            nonterm = 1.0 - done[t]
            delta = rew[t] + self.gamma * nv * nonterm - val[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        ret = adv + val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs = torch.as_tensor(self.buf_obs[:n])
        act = torch.as_tensor(self.buf_act[:n])
        old_logp = torch.as_tensor(self.buf_logp[:n])
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)
        params = list(self.actor.parameters()) + list(self.critic.parameters())

        kl_sum = ent_sum = clipfrac_sum = 0.0
        steps = 0
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, self.minibatch):
                idx = torch.as_tensor(perm[s:s + self.minibatch])
                lps = self._log_probs(self.actor(obs[idx]))
                logp = sum(lp.gather(1, act[idx, d:d + 1]).squeeze(1) for d, lp in enumerate(lps))
                entropy = sum(-(lp.exp() * lp).sum(dim=1) for lp in lps).mean()
                ratio = torch.exp(logp - old_logp[idx])
                a = adv_t[idx]
                pg_loss = -torch.min(ratio * a, ratio.clamp(1 - self.clip, 1 + self.clip) * a).mean()
                v_loss = F.mse_loss(self.critic(obs[idx]).squeeze(1), ret_t[idx])
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl_sum += float((old_logp[idx] - logp).mean())
                    ent_sum += float(entropy)
                    clipfrac_sum += float(((ratio - 1).abs() > self.clip).float().mean())
                steps += 1
        self.n = 0
        self.updates += 1
        self.last_stats = {"approx_kl": kl_sum / steps, "entropy": ent_sum / steps,
                           "clipfrac": clipfrac_sum / steps}

    # ---------------------------------------------------------------- files
    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "hidden": self.hidden, "sizes": self.sizes, "updates": self.updates,
                    "kind": "ppo_branch"}, path)

    def load(self, path):
        d = torch.load(path, map_location="cpu")
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.updates = d.get("updates", 0)


def load_policy(path):
    """A greedy branching policy: this script's PPO checkpoint or a branch_dqn checkpoint (br5)."""
    state = torch.load(path, map_location="cpu")
    if state.get("sizes") != SIZES:
        raise SystemExit(f"{path}: branch sizes {state.get('sizes')} != axe kit {SIZES}")
    if "actor" in state:
        agent = BranchPPOAgent(DEMO_KIT_OBS_DIM, SIZES, hidden=state.get("hidden", 256))
    else:
        from branch_dqn import BranchDQNAgent
        agent = BranchDQNAgent(DEMO_KIT_OBS_DIM, SIZES, hidden=state.get("hidden", 256),
                               device=torch.device("cpu"))
    agent.load(path)
    return agent


# ----------------------------------------------------------------- in-game style evaluation
def _eval_job(job):
    policy, oname, start, games, script = job
    torch.set_num_threads(1)
    from train_dqfd import TEACHER_CKPT, far_start, make_opp, ranged_override
    agent = load_policy(TEACHER_CKPT if policy == "teacher" else policy)
    opp, sticky = make_opp(oname, 101)
    env = DemoKitDuelEnv(KIT, seed=201, sticky_bot2=sticky, branching=True)
    rng = random.Random(301)
    c = Counter()
    for g in range(games):
        obs, _ = env.reset()
        if start == "far":
            obs = far_start(env, rng)
        elif g % 2:
            obs = T.random_start(env, rng)
        opp.reset()
        done = False
        while not done:
            me = env.bot1
            arrows, xl, held = me.arrows, me.xbow_loaded, me.main_item()
            a = tuple(int(v) for v in agent.act(obs, greedy=True))
            if script:                       # the mod's KitRangedScript
                a = ranged_override(a, me, env.bot2)
            obs, _, done, info = env.step_against(a, opp)
            c["switch"] += me.main_item() != held
            if held not in (K.BOW, K.CROSSBOW):
                c["melee_t"] += 1
                c["sword_t"] += held == K.SWORD
                c["axe_t"] += held == K.AXE
            if me.arrows < arrows and held == K.BOW:
                c["bow"] += 1
            if xl and not me.xbow_loaded:
                c["xbow"] += 1
        h1, h2 = max(0.0, env.bot1.health), max(0.0, env.bot2.health)
        c["w"] += h2 <= 0 < h1
        c["hd"] += h1 - h2
        c["n"] += 1
    return start, oname, c


def eval_suite(policy, games, script=True, procs=8):
    """train_dqfd's 10 opponents x (far, mixed) starts, with the mod's ranged layer unless
    script=False. Prints win rate / HP margin and how often the bot switches items and shoots."""
    from train_dqfd import OPPS
    jobs = [(policy, o, s, games, script) for s in ("far", "mix") for o in OPPS]
    with Pool(min(procs, len(jobs))) as p:
        res = {(s, o): c for s, o, c in p.imap_unordered(_eval_job, jobs)}
    for s in ("far", "mix"):
        tot = Counter()
        for o in OPPS:
            tot.update(res[(s, o)])
        n = tot["n"]
        line = " | ".join(f"{o} {res[(s, o)]['w'] / games:4.0%} ({res[(s, o)]['hd'] / games:+5.1f})"
                          for o in OPPS)
        mt = max(1, tot["melee_t"])
        print(f"{s:4s} win {tot['w'] / n:4.0%} hd {tot['hd'] / n:+5.1f} | {line}")
        print(f"     item switches/game {tot['switch'] / n:.1f} | shots/game bow {tot['bow'] / n:.1f} "
              f"xbow {tot['xbow'] / n:.1f} | melee ticks sword {tot['sword_t'] / mt:.0%} "
              f"axe {tot['axe_t'] / mt:.0%}")


# ----------------------------------------------------------------- export
def export(ckpt, out_path, noscript=False):
    from kit_env import kit_spec
    state = torch.load(ckpt, map_location="cpu")
    if "actor" not in state:
        raise SystemExit("not a PPO checkpoint; export br5-style DQN checkpoints with demo_kit_env.py")
    agent = load_policy(ckpt)
    lin = [m for m in agent.actor if isinstance(m, nn.Linear)]
    with torch.no_grad():                    # health inputs were always 1.0 in training
        for i in HEALTH_OBS:
            lin[0].bias += lin[0].weight[:, i]
            lin[0].weight[:, i] = 0.0
    spec = kit_spec(KIT)
    spec["obs_names"] = DEMO_KIT_OBS_NAMES
    spec["action_names"] = [DEMO_KIT_ACTION_NAMES[a] for _, acts in BRANCHES[KIT] for a in acts]
    spec["branch_names"] = [name for name, _ in BRANCHES[KIT]]
    spec["branch_sizes"] = SIZES
    if noscript:
        spec["ranged_script"] = False
    layers = [{"w": m.weight.tolist(), "b": m.bias.tolist()} for m in lin]
    # Check: the JSON net (ReLU hidden, arg-max per branch, as KitNeuralBrain) = the PPO actor.
    ref = load_policy(ckpt)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        o = rng.uniform(-1, 1, DEMO_KIT_OBS_DIM).astype(np.float32)
        o[list(HEALTH_OBS)] = 1.0
        x = o.astype(np.float64)
        for k, L in enumerate(layers):
            x = np.asarray(L["w"]) @ x + np.asarray(L["b"])
            if k < len(layers) - 1:
                x = np.maximum(x, 0.0)
        got = tuple(int(np.argmax(g)) for g in np.split(x, np.cumsum(SIZES)[:-1]))
        if got != ref.greedy(o):
            raise SystemExit("export check failed: JSON net and PPO actor disagree")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"obs_dim": DEMO_KIT_OBS_DIM, "actions": len(spec["action_names"]),
                   "layers": layers, **spec}, f)
    print(f"Wrote {out_path}  (kit={KIT}, obs_dim={DEMO_KIT_OBS_DIM}, branches="
          f"{spec['branch_names']} {SIZES}, ranged layer {'off' if noscript else 'on'}; "
          f"check vs actor OK)")
    print("Copy it to: RL/Bot/src/main/resources/assets/pvp_bot/policy_kit.json")


# ----------------------------------------------------------------- training
def train(a):
    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    ns = Namespace(kit=KIT, max_steps=None, seed=a.seed, demo_mechanics=True, branching=True,
                   xbow_preload=a.xbow_preload, match_tabular=False, opponent="teacher")
    env, obs_dim, sizes = T.make_env(ns)
    passive_env, _, _ = T.make_env(ns, seed=T.EVAL_SEED)
    rival_env, _, _ = T.make_env(ns, seed=T.EVAL_SEED + 1)
    rival_env.sticky_bot2 = True
    blocker_env, _, _ = T.make_env(ns, seed=T.EVAL_SEED + 2)
    eval_opp = T.make_eval_opponent(ns)
    still_opp = T.PassiveOpponent(seed=T.EVAL_SEED, mode="still", react=8)
    rival_eval_opp = DemoPolicyOpponent(a.rival, seed=T.EVAL_SEED)

    agent = BranchPPOAgent(obs_dim, sizes, hidden=a.hidden, lr=a.lr, seed=a.seed,
                           ent_coef=a.ent_coef, rollout=a.rollout, minibatch=a.minibatch)
    # Same opponents and seed offsets as train_dqn.py.
    teacher = T.make_opponent(ns)
    passive_opp = MixedOpponent([T.PassiveOpponent(seed=a.seed + 1_000_003),
                                 HitAndRunOpponent(seed=a.seed + 4_000_003)],
                                [0.6, 0.4], seed=a.seed + 5_000_003)
    rival_opp = DemoPolicyOpponent(a.rival, seed=a.seed + 6_000_003)
    blocker_opp = MixedKitOpponent(seed=a.seed + 9_000_003)
    passive_rng = random.Random(a.seed + 2_000_003)
    start_rng = random.Random(a.seed + 3_000_003)
    rival_rng = random.Random(a.seed + 7_000_003)
    blocker_rng = random.Random(a.seed + 8_000_003)
    scaler = ReturnScaler(agent.gamma)

    tag = (f"ppo_{KIT}_p{round(a.passive_prob * 100)}_rsp_demo_rival_br_blkmix"
           f"_xp{round(a.xbow_preload * 100)}_teacher_s{a.seed}_ep{a.episodes}")
    os.makedirs(a.out_dir, exist_ok=True)
    ckpt = os.path.join(a.out_dir, f"{tag}.pt")
    ckpt_best = os.path.join(a.out_dir, f"{tag}_best.pt")
    metrics = os.path.join(a.out_dir, f"{tag}_metrics.csv")
    with open(metrics, "w", encoding="utf-8") as f:
        f.write("episode,updates,avg_td,entropy,champ_hd,champ_win,still_hd,rival_hd,rival_win,"
                "blocker_hd,blocker_win,score,score_ema,avg_steps\n")
    print(f"[run] tag={tag} obs={obs_dim} branches={sizes} hidden={a.hidden} lr={a.lr} "
          f"ent={a.ent_coef} passive={a.passive_prob} rival={a.rival_prob} "
          f"blocker={a.blocker_prob} xbow_preload={a.xbow_preload}", flush=True)

    recent_td = deque(maxlen=5000)
    best, score_ema = -1e9, None
    n_passive = n_rival = n_blocker = 0
    t0 = time.time()
    for ep in range(a.episodes):
        passive = passive_rng.random() < a.passive_prob
        rival = not passive and rival_rng.random() < a.rival_prob
        blocker = not passive and not rival and blocker_rng.random() < a.blocker_prob
        foe = passive_opp if passive else rival_opp if rival else blocker_opp if blocker \
            else teacher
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
        elif blocker:
            n_blocker += 1
        else:
            teacher.behavior_summary()

        if (ep + 1) % a.log_every == 0:
            print(f"ep {ep + 1:6d}  avg_td={np.mean(recent_td):6.3f}  updates={agent.updates}  "
                  f"entropy={agent.last_stats.get('entropy', float('nan')):.3f}  "
                  f"kl={agent.last_stats.get('approx_kl', float('nan')):.4f}  "
                  f"{(ep + 1) / (time.time() - t0):.2f} ep/s  passive_eps={n_passive}  "
                  f"rival_eps={n_rival}  blocker_eps={n_blocker}", flush=True)

        if (ep + 1) % a.eval_every == 0:
            env.sticky_bot2 = False
            m = T.evaluate(env, agent, eval_opp, a.eval_episodes)
            p = T.evaluate(passive_env, agent, still_opp, T.PASSIVE_EVAL_EPISODES)
            rv = T.evaluate(rival_env, agent, rival_eval_opp, a.eval_episodes)
            bk = T.evaluate(blocker_env, agent, MixedKitOpponent(seed=T.EVAL_SEED), a.eval_episodes)
            score = (m["health_diff"] + bk["health_diff"] + p["health_diff"] + rv["health_diff"]) / 4.0
            score_ema = score if score_ema is None else 0.3 * score + 0.7 * score_ema
            print(f"  [eval] champ hd={m['health_diff']:+.3f} win={m['win_rate']:.0%} "
                  f"ttk={m['avg_steps']:.0f}t | still hd={p['health_diff']:+.3f} | "
                  f"rival hd={rv['health_diff']:+.3f} win={rv['win_rate']:.0%} | "
                  f"blocker hd={bk['health_diff']:+.3f} win={bk['win_rate']:.0%} | "
                  f"score={score:+.3f} ema={score_ema:+.3f}", flush=True)
            with open(metrics, "a", encoding="utf-8") as f:
                f.write(f"{ep + 1},{agent.updates},{np.mean(recent_td):.6f},"
                        f"{agent.last_stats.get('entropy', float('nan')):.6f},"
                        f"{m['health_diff']:.6f},{m['win_rate']:.6f},{p['health_diff']:.6f},"
                        f"{rv['health_diff']:.6f},{rv['win_rate']:.6f},{bk['health_diff']:.6f},"
                        f"{bk['win_rate']:.6f},{score:.6f},{score_ema:.6f},{m['avg_steps']:.3f}\n")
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
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--out-dir", default=os.path.join("runs", "demo", "ppo_kit_axe"))
    ap.add_argument("--rival", default=RIVAL)
    ap.add_argument("--passive-prob", type=float, default=0.3)
    ap.add_argument("--rival-prob", type=float, default=0.3,
                    help="fraction of the non-passive episodes vs --rival")
    ap.add_argument("--blocker-prob", type=float, default=0.6,
                    help="fraction of the remaining episodes vs MixedKitOpponent")
    ap.add_argument("--xbow-preload", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--rollout", type=int, default=4096)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--eval", default=None,
                    help="evaluate a PPO or branching DQN checkpoint ('teacher' = br5 s4)")
    ap.add_argument("--games", type=int, default=20, help="games per opponent and start with --eval")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--export", nargs=2, metavar=("CKPT", "JSON"), default=None)
    ap.add_argument("--noscript", action="store_true",
                    help="--eval without the mod's ranged layer / --export with it turned off")
    a = ap.parse_args()
    if a.export:
        export(*a.export, noscript=a.noscript)
    elif a.eval:
        print(f"{a.eval}: {a.games} games per opponent and start, mod ranged layer "
              f"{'off' if a.noscript else 'on'}")
        eval_suite(a.eval, a.games, script=not a.noscript, procs=a.procs)
    else:
        train(a)


if __name__ == "__main__":
    main()
