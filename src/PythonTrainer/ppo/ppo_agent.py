"""PPO (clipped objective, GAE) actor-critic for the duel env. CPU, two small MLPs
(actor and critic, no shared layers). Deterministic for a given seed: action sampling
uses its own torch.Generator and minibatch shuffling its own numpy Generator."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(inp, hidden, out, out_gain):
    net = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(),
                        nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, out))
    linears = [m for m in net if isinstance(m, nn.Linear)]
    for i, m in enumerate(linears):
        nn.init.orthogonal_(m.weight, out_gain if i == len(linears) - 1 else np.sqrt(2))
        nn.init.zeros_(m.bias)
    return net


class PPOAgent:
    def __init__(self, obs_dim, num_actions, *, hidden=128, lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, rollout=2048, epochs=10, minibatch=256, ent_coef=0.01,
                 vf_coef=0.5, max_grad_norm=0.5, seed=0):
        self.num_actions = num_actions
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.rollout, self.epochs, self.minibatch = rollout, epochs, minibatch
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.hidden = hidden

        self.actor = _mlp(obs_dim, hidden, num_actions, 0.01)
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()),
                                    lr=lr, eps=1e-5)
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.buf_obs = np.zeros((rollout, obs_dim), dtype=np.float32)
        self.buf_act = np.zeros(rollout, dtype=np.int64)
        self.buf_logp = np.zeros(rollout, dtype=np.float32)
        self.buf_rew = np.zeros(rollout, dtype=np.float32)
        self.buf_done = np.zeros(rollout, dtype=np.float32)
        self.buf_val = np.zeros(rollout, dtype=np.float32)
        self.n = 0
        self.updates = 0
        self.last_stats = {}

    # ---------------------------------------------------------------- acting
    @torch.no_grad()
    def evaluate(self, obs):
        """(action logits, state value) for one observation."""
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return self.actor(x)[0], float(self.critic(x)[0, 0])

    @torch.no_grad()
    def sample(self, logits):
        """Sample an action from the policy; returns (action, log-prob)."""
        logp_all = F.log_softmax(logits, dim=-1)
        a = int(torch.multinomial(logp_all.exp(), 1, generator=self.gen).item())
        return a, float(logp_all[a])

    @torch.no_grad()
    def greedy(self, obs):
        """Most likely action (used for every test and by the Mentor)."""
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return int(self.actor(x).argmax(dim=1).item())

    # ---------------------------------------------------------------- learning
    def store(self, obs, a, logp, r, done, v):
        i = self.n
        self.buf_obs[i], self.buf_act[i], self.buf_logp[i] = obs, a, logp
        self.buf_rew[i], self.buf_done[i], self.buf_val[i] = r, done, v
        self.n += 1

    def full(self):
        return self.n >= self.rollout

    def update(self, last_value):
        """One PPO update on the stored rollout. last_value = V(state after the last step)."""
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

        kl_sum = ent_sum = clipfrac_sum = 0.0
        steps = 0
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, self.minibatch):
                idx = torch.as_tensor(perm[s:s + self.minibatch])
                logp_all = F.log_softmax(self.actor(obs[idx]), dim=-1)
                logp = logp_all.gather(1, act[idx].unsqueeze(1)).squeeze(1)
                ratio = torch.exp(logp - old_logp[idx])
                a = adv_t[idx]
                pg_loss = -torch.min(ratio * a, ratio.clamp(1 - self.clip, 1 + self.clip) * a).mean()
                v_loss = F.mse_loss(self.critic(obs[idx]).squeeze(1), ret_t[idx])
                entropy = -(logp_all.exp() * logp_all).sum(dim=1).mean()
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()),
                                         self.max_grad_norm)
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
                    "hidden": self.hidden, "updates": self.updates}, path)

    def load(self, path):
        d = torch.load(path, map_location="cpu")
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.updates = d.get("updates", 0)
