"""Demo only: a Dreamer-style sword-kit demo bot (small version using DreamerV3 ideas).

How it learns:
  1. Fights in the simulator (same opponents as the PPO / DQN sword demo bots: teacher + 30%
     passive/hit-and-run with random start + 30% of the rest vs the demo6 rival bot) and stores
     every step in a replay memory.
  2. Learns a world model from that memory: an ensemble of 5 small networks that predict the next
     71 game numbers, the reward and whether the fight goes on (PETS / MBPO style, in observation
     space instead of DreamerV3's RSSM latent, so the Java NeuralPolicy can run the actor as is).
  3. Trains the actor and critic on imagined fights inside the world model (DreamerV3: lambda
     returns, slow critic, return normalization by the 5-95% range, REINFORCE + entropy, symlog).
Same eval seeds and best-checkpoint rule as train_ppo_demo.py, so the bots can be compared.
Study 1 / Study 2 code is imported, never changed.

Train:   python train_dreamer_demo.py --seed 1
Eval:    python train_dreamer_demo.py --eval <ckpt.pt> [--games 30]
Export:  python train_dreamer_demo.py --export <ckpt.pt> <policy_kit.json>
"""
import argparse
import copy
import json
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_dqn as T
from demo_env import HitAndRunOpponent, MixedOpponent
from demo_kit_env import (DEMO_KIT_ACTION_NAMES, DEMO_KIT_OBS_DIM, DEMO_KIT_OBS_NAMES, HEALTH_OBS,
                          LEARNER_ACTIONS, DemoPolicyOpponent, num_actions)
from environment import MAX_HEALTH
from train_ppo_demo import KIT, RIVAL, env_args, eval_suite, relu_mlp

HERE = os.path.dirname(os.path.abspath(__file__))
UNIMIX = 0.01          # DreamerV3: 1% uniform mixed into the actor's action probabilities
REW_MAX = 3.5          # symlog cap on predicted reward (real per-tick reward is within +-23)
VAL_MAX = 6.0          # symlog cap on predicted value (|value| <= ~400)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * (torch.exp(x.abs()) - 1.0)


class EnsembleLinear(nn.Module):
    def __init__(self, members, inp, out):
        super().__init__()
        self.w = nn.Parameter(torch.empty(members, inp, out))
        self.b = nn.Parameter(torch.zeros(members, 1, out))
        nn.init.trunc_normal_(self.w, std=1.0 / (2.0 * np.sqrt(inp)))

    def forward(self, x, k=None):              # x: (members, batch, inp), or (batch, inp) for k
        if k is None:
            return torch.baddbmm(self.b, x, self.w)
        return torch.addmm(self.b[k], x, self.w[k])


class WorldModel(nn.Module):
    """Ensemble of MLPs: (obs, action) -> Gaussian change of obs, symlog reward, continue logit."""

    def __init__(self, obs_dim, n_act, members=5, hidden=256):
        super().__init__()
        self.E, self.D, self.A = members, obs_dim, n_act
        self.l1 = EnsembleLinear(members, obs_dim + n_act, hidden)
        self.l2 = EnsembleLinear(members, hidden, hidden)
        self.l3 = EnsembleLinear(members, hidden, hidden)
        self.out = EnsembleLinear(members, hidden, 2 * obs_dim + 2)
        self.max_logstd = nn.Parameter(torch.full((1, 1, obs_dim), 0.5))
        self.min_logstd = nn.Parameter(torch.full((1, 1, obs_dim), -6.0))
        self.register_buffer("d_scale", torch.ones(obs_dim))   # std of obs change per number

    def forward(self, obs, act_onehot, k=None):   # (E, B, D), (E, B, A); or (B, .) with member k
        h = F.silu(self.l1(torch.cat([obs, act_onehot], -1), k))
        h = F.silu(self.l2(h, k))
        h = F.silu(self.l3(h, k))
        o = self.out(h, k)
        D = self.D
        mu, ls = o[..., :D], o[..., D:2 * D]
        ls = self.max_logstd - F.softplus(self.max_logstd - ls)
        ls = self.min_logstd + F.softplus(ls - self.min_logstd)
        return mu, ls, o[..., 2 * D], o[..., 2 * D + 1]


class Replay:
    def __init__(self, cap, obs_dim):
        self.cap, self.n, self.i = cap, 0, 0
        self.obs = np.zeros((cap, obs_dim), np.float32)
        self.nxt = np.zeros((cap, obs_dim), np.float32)
        self.act = np.zeros(cap, np.int64)
        self.rew = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, np.float32)
        self.lo = np.full(obs_dim, np.inf, np.float32)
        self.hi = np.full(obs_dim, -np.inf, np.float32)

    def add(self, o, a, r, o2, d):
        i = self.i
        self.obs[i], self.act[i], self.rew[i], self.nxt[i], self.done[i] = o, a, r, o2, d
        np.minimum(self.lo, o2, out=self.lo)
        np.maximum(self.hi, o2, out=self.hi)
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)


class DreamerAgent:
    def __init__(self, obs_dim, n_act, hidden=128, critic_hidden=128, wm_hidden=200, members=5,
                 wm_lr=1e-3, actor_lr=1e-4, critic_lr=3e-4, horizon=15, gamma=0.99, lam=0.95,
                 entropy=3e-3, batch=256, starts=256, seed=0):
        torch.manual_seed(seed)
        self.obs_dim, self.n_act, self.hidden = obs_dim, n_act, hidden
        self.cfg = dict(hidden=hidden, critic_hidden=critic_hidden, wm_hidden=wm_hidden,
                        members=members)
        self.H, self.gamma, self.lam, self.eta = horizon, gamma, lam, entropy
        self.batch, self.starts = batch, starts
        self.actor = relu_mlp(obs_dim, hidden, n_act, 0.01)
        self.critic = relu_mlp(obs_dim, critic_hidden, 1, 0.0)    # outputs symlog(value)
        self.slow = copy.deepcopy(self.critic)
        self.wm = WorldModel(obs_dim, n_act, members, wm_hidden)
        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=wm_lr, eps=1e-8)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)
        self.ret_scale = None
        self.updates = 0
        self.skipped = 0                                # optimizer steps skipped (non-finite)
        self.stats = {}
        self.gen = np.random.default_rng(seed)

    # ---- acting in the real game -------------------------------------------------------------
    def _probs(self, logits):
        return (1.0 - UNIMIX) * torch.softmax(logits, -1) + UNIMIX / self.n_act

    def act(self, obs, greedy=True):
        with torch.no_grad():
            logits = self.actor(torch.as_tensor(obs, dtype=torch.float32))
        if greedy:
            return int(logits.argmax())
        return int(torch.multinomial(self._probs(logits), 1))

    def value(self, obs):
        with torch.no_grad():
            v = self.critic(torch.as_tensor(obs, dtype=torch.float32)).clamp(-VAL_MAX, VAL_MAX)
            return float(symexp(v)[0])

    def _step(self, opt, params, loss):
        """Optimizer step, skipped if the loss or gradient is not finite."""
        opt.zero_grad()
        if not torch.isfinite(loss):
            self.skipped += 1
            return
        loss.backward()
        if torch.isfinite(nn.utils.clip_grad_norm_(params, 100.0)):
            opt.step()
        else:
            self.skipped += 1

    # ---- learning ----------------------------------------------------------------------------
    def set_delta_scale(self, rb, n=20000):
        idx = self.gen.integers(0, rb.n, min(n, rb.n))
        d = rb.nxt[idx] - rb.obs[idx]
        self.wm.d_scale.copy_(torch.as_tensor(np.maximum(d.std(0), 1e-2)))

    def train_world_model(self, rb):
        E, B = self.wm.E, self.batch
        idx = self.gen.integers(0, rb.n, (E, B))          # own random batch per member
        o = torch.as_tensor(rb.obs[idx])
        o2 = torch.as_tensor(rb.nxt[idx])
        a = F.one_hot(torch.as_tensor(rb.act[idx]), self.n_act).float()
        r = torch.as_tensor(rb.rew[idx])
        cont = 1.0 - torch.as_tensor(rb.done[idx])
        mu, ls, rp, cl = self.wm(o, a)
        target = (o2 - o) / self.wm.d_scale
        nll = (0.5 * ((target - mu) * torch.exp(-ls)) ** 2 + ls).mean()
        bound = 0.01 * (self.wm.max_logstd.sum() - self.wm.min_logstd.sum())
        rew_loss = ((rp - symlog(r)) ** 2).mean()
        cont_loss = F.binary_cross_entropy_with_logits(cl, cont)
        loss = nll + bound + rew_loss + cont_loss
        self._step(self.wm_opt, self.wm.parameters(), loss)
        with torch.no_grad():
            mse = ((target - mu) ** 2).mean()
        return mse.item(), rew_loss.item(), cont_loss.item()

    def imagine(self, rb):
        E, A, B = self.wm.E, self.n_act, self.starts
        lo, hi = torch.as_tensor(rb.lo), torch.as_tensor(rb.hi)
        s = torch.as_tensor(rb.obs[self.gen.integers(0, rb.n, B)])
        states, acts, rews, conts = [s], [], [], []
        with torch.no_grad():
            for _ in range(self.H):
                a = torch.multinomial(self._probs(self.actor(s)), 1).squeeze(1)
                oh = F.one_hot(a, A).float()
                k = int(self.gen.integers(E))                 # random ensemble member per step
                mu, ls, rp, cl = self.wm(s, oh, k)
                ls = ls[0]                                    # drop the logstd bound's member axis
                s = s + (mu + torch.randn_like(mu) * ls.exp()) * self.wm.d_scale
                s = torch.maximum(torch.minimum(torch.nan_to_num(s), hi), lo)
                s[:, list(HEALTH_OBS)] = 1.0
                states.append(s)
                acts.append(a)
                rews.append(symexp(rp.clamp(-REW_MAX, REW_MAX)))
                conts.append(torch.sigmoid(cl))
        return torch.stack(states), torch.stack(acts), torch.stack(rews), torch.stack(conts)

    def train_actor_critic(self, rb):
        S, A, R, C = self.imagine(rb)                         # (H+1,B,D) (H,B) (H,B) (H,B)
        with torch.no_grad():
            v_slow = symexp(self.slow(S).squeeze(-1).clamp(-VAL_MAX, VAL_MAX))   # (H+1, B)
            disc = self.gamma * C
            ret = torch.zeros_like(R)
            nxt = v_slow[-1]
            for t in reversed(range(self.H)):
                nxt = R[t] + disc[t] * ((1.0 - self.lam) * v_slow[t + 1] + self.lam * nxt)
                ret[t] = nxt
            w = torch.cat([torch.ones_like(disc[:1]), torch.cumprod(disc[:-1], 0)], 0)
            spread = float(torch.quantile(ret, 0.95) - torch.quantile(ret, 0.05))
            if np.isfinite(spread):
                self.ret_scale = spread if self.ret_scale is None else \
                    0.99 * self.ret_scale + 0.01 * spread
            scale = max(1.0, self.ret_scale or 1.0)

        pred = self.critic(S[:-1]).squeeze(-1)                # symlog space
        critic_loss = (w * ((pred - symlog(ret)) ** 2 +
                            (pred - symlog(v_slow[:-1])) ** 2)).mean()
        self._step(self.critic_opt, self.critic.parameters(), critic_loss)

        adv = (ret - symexp(pred.detach().clamp(-VAL_MAX, VAL_MAX))) / scale
        probs = self._probs(self.actor(S[:-1]))
        logp = torch.log(probs.gather(-1, A.unsqueeze(-1)).squeeze(-1))
        ent = -(probs * torch.log(probs)).sum(-1)
        actor_loss = -(w * (logp * adv + self.eta * ent)).mean()
        self._step(self.actor_opt, self.actor.parameters(), actor_loss)

        with torch.no_grad():                                 # slow critic follows at 2%/update
            for p, q in zip(self.slow.parameters(), self.critic.parameters()):
                p.mul_(0.98).add_(0.02 * q)
        return critic_loss.item(), ent.mean().item(), ret.mean().item()

    def update(self, rb):
        mse, rl, cl = self.train_world_model(rb)
        crit, ent, ret = self.train_actor_critic(rb)
        self.updates += 1
        self.stats = dict(obs_mse=mse, rew_loss=rl, cont_loss=cl, critic=crit, entropy=ent,
                          skipped=self.skipped,
                          imag_ret=ret, ret_scale=self.ret_scale)

    def save(self, path):
        torch.save({"dreamer": True, "cfg": self.cfg, "obs_dim": self.obs_dim,
                    "n_act": self.n_act, "actor": self.actor.state_dict(),
                    "critic": self.critic.state_dict(), "slow": self.slow.state_dict(),
                    "wm": self.wm.state_dict(), "updates": self.updates}, path)

    @classmethod
    def load(cls, path):
        st = torch.load(path, map_location="cpu")
        if not st.get("dreamer"):
            raise SystemExit("not a Dreamer checkpoint; use train_ppo_demo.py --eval for PPO/DQN")
        agent = cls(st["obs_dim"], st["n_act"], **st["cfg"])
        agent.actor.load_state_dict(st["actor"])
        agent.critic.load_state_dict(st["critic"])
        agent.slow.load_state_dict(st["slow"])
        agent.wm.load_state_dict(st["wm"])
        agent.updates = st["updates"]
        return agent


def export(ckpt, out_path):
    from kit_env import kit_spec
    agent = DreamerAgent.load(ckpt)
    ref = DreamerAgent.load(ckpt)
    lin = [m for m in agent.actor if isinstance(m, nn.Linear)]
    with torch.no_grad():                    # health inputs were always 1.0 in training
        for i in HEALTH_OBS:
            lin[0].bias += lin[0].weight[:, i]
            lin[0].weight[:, i] = 0.0
    spec = kit_spec(KIT)
    spec["obs_names"] = DEMO_KIT_OBS_NAMES
    spec["action_names"] = [DEMO_KIT_ACTION_NAMES[a] for a in LEARNER_ACTIONS[KIT]]
    layers = [{"w": m.weight.tolist(), "b": m.bias.tolist()} for m in lin]
    # Check: the JSON net (ReLU hidden, argmax) picks the same action as the Dreamer actor.
    rng = np.random.default_rng(0)
    for _ in range(2000):
        o = rng.uniform(-1, 1, DEMO_KIT_OBS_DIM).astype(np.float32)
        o[list(HEALTH_OBS)] = 1.0
        x = o.astype(np.float64)
        for k, L in enumerate(layers):
            x = np.asarray(L["w"]) @ x + np.asarray(L["b"])
            if k < len(layers) - 1:
                x = np.maximum(x, 0.0)
        if int(np.argmax(x)) != ref.act(o, greedy=True):
            raise SystemExit("export check failed: JSON net and Dreamer actor disagree")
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

    agent = DreamerAgent(obs_dim, n_act, hidden=a.hidden, horizon=a.horizon,
                         entropy=a.entropy, actor_lr=a.actor_lr, seed=a.seed)
    rb = Replay(a.replay, obs_dim)
    teacher = T.make_opponent(ns)
    passive_opp = MixedOpponent([T.PassiveOpponent(seed=a.seed + 1_000_003),
                                 HitAndRunOpponent(seed=a.seed + 4_000_003)],
                                [0.6, 0.4], seed=a.seed + 5_000_003)
    rival_opp = DemoPolicyOpponent(a.rival, seed=a.seed + 6_000_003)
    passive_rng = random.Random(a.seed + 2_000_003)
    start_rng = random.Random(a.seed + 3_000_003)
    rival_rng = random.Random(a.seed + 7_000_003)
    act_rng = random.Random(a.seed + 8_000_003)

    tag = f"dreamer_{KIT}_p{round(a.passive_prob * 100)}_rsp_demo_rival_teacher_s{a.seed}" \
          f"_ep{a.episodes}"
    os.makedirs(a.out_dir, exist_ok=True)
    ckpt = os.path.join(a.out_dir, f"{tag}.pt")
    ckpt_best = os.path.join(a.out_dir, f"{tag}_best.pt")
    metrics = os.path.join(a.out_dir, f"{tag}_metrics.csv")
    with open(metrics, "w", encoding="utf-8") as f:
        f.write("episode,steps,updates,avg_td,obs_mse,rew_loss,entropy,champ_hd,champ_win,"
                "still_hd,rival_hd,rival_win,score,score_ema,avg_steps\n")
    print(f"[run] tag={tag} obs={obs_dim} actions={n_act} horizon={a.horizon} "
          f"train_every={a.train_every} prefill={a.prefill} passive={a.passive_prob} "
          f"rival_prob={a.rival_prob}", flush=True)

    recent_td = deque(maxlen=5000)
    best, score_ema = -1e9, None
    n_passive = n_rival = 0
    steps = 0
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
        v = agent.value(obs)
        done = False
        while not done:
            act = act_rng.randrange(n_act) if steps < a.prefill else agent.act(obs, greedy=False)
            obs2, r, done, _ = env.step_against(act, foe)
            rb.add(obs, act, r, obs2, float(done))
            v2 = agent.value(obs2)
            td = abs(r + agent.gamma * v2 * (1.0 - float(done)) - v)
            recent_td.append(td)
            if foe is teacher:
                teacher.feedback(td)
            steps += 1
            if steps == a.prefill:
                agent.set_delta_scale(rb)
                for _ in range(a.pretrain):
                    agent.update(rb)
            elif steps > a.prefill and steps % a.train_every == 0:
                agent.update(rb)
                if agent.updates % 5000 == 0:
                    agent.set_delta_scale(rb)
            obs, v = obs2, v2
        if passive:
            n_passive += 1
        elif rival:
            n_rival += 1
        else:
            teacher.behavior_summary()

        st = agent.stats
        if (ep + 1) % a.log_every == 0:
            print(f"ep {ep + 1:5d}  steps={steps}  updates={agent.updates}  "
                  f"avg_td={np.mean(recent_td):6.3f}  obs_mse={st.get('obs_mse', float('nan')):.3f}"
                  f"  rew={st.get('rew_loss', float('nan')):.3f}  "
                  f"cont={st.get('cont_loss', float('nan')):.4f}  "
                  f"ent={st.get('entropy', float('nan')):.3f}  "
                  f"imag_ret={st.get('imag_ret', float('nan')):+.2f}  "
                  f"scale={st.get('ret_scale') or float('nan'):.2f}  skipped={agent.skipped}  "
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
                f.write(f"{ep + 1},{steps},{agent.updates},{np.mean(recent_td):.6f},"
                        f"{st.get('obs_mse', float('nan')):.6f},"
                        f"{st.get('rew_loss', float('nan')):.6f},"
                        f"{st.get('entropy', float('nan')):.6f},"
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
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "runs", "demo", "dreamer_kit_sword"))
    ap.add_argument("--rival", default=RIVAL)
    ap.add_argument("--passive-prob", type=float, default=0.3)
    ap.add_argument("--rival-prob", type=float, default=0.3,
                    help="fraction of the non-passive episodes vs --rival")
    ap.add_argument("--hidden", type=int, default=128, help="actor hidden size (exported)")
    ap.add_argument("--horizon", type=int, default=15, help="imagined steps per start state")
    ap.add_argument("--entropy", type=float, default=3e-3)
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--train-every", type=int, default=16, help="real steps per update")
    ap.add_argument("--prefill", type=int, default=5000, help="random-action steps first")
    ap.add_argument("--pretrain", type=int, default=500, help="updates right after prefill")
    ap.add_argument("--replay", type=int, default=400_000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--eval", default=None, help="evaluate this Dreamer sword checkpoint")
    ap.add_argument("--games", type=int, default=30, help="games per opponent with --eval")
    ap.add_argument("--export", nargs=2, metavar=("CKPT", "JSON"), default=None)
    a = ap.parse_args()
    if a.export:
        export(*a.export)
    elif a.eval:
        torch.set_num_threads(a.threads)
        agent = DreamerAgent.load(a.eval)
        print(f"dreamer: {a.eval}  ({a.games} games per opponent; hp = health lead out of 20)")
        for name, m in eval_suite(agent, a.games, a.rival).items():
            print(f"  {name:9s} win={m['win_rate']:4.0%}  hp={m['health_diff'] * MAX_HEALTH:+6.1f}  "
                  f"ttk={m['avg_steps']:4.0f}t")
    else:
        train(a)


if __name__ == "__main__":
    main()
