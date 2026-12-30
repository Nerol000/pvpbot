"""Branching Double-DQN for the demo kit bot (demo only; the paper uses dqn.py).

Instead of one Q value per single action, the network has one group of outputs ("branch") per
part of the controls -- e.g. item / movement / jump / click -- and every tick the bot picks the
best option in EACH branch, so it can switch item, move, jump and click in the same tick, like a
player. Action branching as in Tavakoli et al. 2018 (BDQ):

    shared trunk -> state value V(s) + advantages A_d(s, .) per branch d
    Q_d(s, a_d) = V(s) + A_d(s, a_d) - mean(A_d(s, .))
    target y    = r + gamma * mean_d Q_d^target(s', argmax Q_d(s', .))   (Double DQN per branch)
    loss        = mean_d Huber(Q_d(s, a_d), y)

Option 0 of every branch must be the "do nothing" option: exploration picks it with probability
explore_noop[d] so random play does not switch items / toggle keys on almost every tick.

hold_explore (optional dict: branch, start, stop, freeze, prob, ticks=(lo, hi)): when exploration
randomly picks option `start` in `branch`, with probability `prob` that branch then does nothing
(keeps holding) for lo..hi ticks and finally picks `stop`; the `freeze` branches do nothing
meanwhile. Used so a random right-click lasts long enough to finish a bow draw / crossbow reload.
Greedy actions are never changed.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dqn import ReplayBuffer


class BranchQNetwork(nn.Module):
    def __init__(self, obs_dim, sizes, hidden=256):
        super().__init__()
        self.sizes = list(sizes)
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.value = nn.Linear(hidden, 1)
        self.adv = nn.Linear(hidden, sum(self.sizes))

    def forward(self, x):
        """List of [batch, size_d] Q tensors, one per branch."""
        h = self.trunk(x)
        v = self.value(h)
        return [v + a - a.mean(dim=1, keepdim=True)
                for a in torch.split(self.adv(h), self.sizes, dim=1)]

    def folded_head(self):
        """Value + advantage heads as ONE linear layer that outputs every branch's Q values
        (concatenated), so the exported net is a plain MLP."""
        ws, bs = [], []
        for wa, ba in zip(torch.split(self.adv.weight, self.sizes, dim=0),
                          torch.split(self.adv.bias, self.sizes, dim=0)):
            ws.append(self.value.weight + wa - wa.mean(dim=0, keepdim=True))
            bs.append(self.value.bias + ba - ba.mean())
        return torch.cat(ws), torch.cat(bs)


class BranchDQNAgent:
    def __init__(self, obs_dim, sizes, *, explore_noop=None, hidden=256,
                 lr=1e-3, gamma=0.99, buffer_size=100_000, batch_size=128,
                 target_sync=1000, eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                 device=None, hold_explore=None):
        self.sizes = list(sizes)
        self.hidden = hidden
        self.explore_noop = list(explore_noop) if explore_noop else [1.0 / n for n in self.sizes]
        self.hold_explore = hold_explore
        self.hold_left = 0
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q = BranchQNetwork(obs_dim, self.sizes, hidden).to(self.device)
        self.target = BranchQNetwork(obs_dim, self.sizes, hidden).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.replay = ReplayBuffer(buffer_size)
        self.learn_steps = 0

    def act(self, obs, greedy=False):
        """Tuple with one option index per branch (epsilon-greedy per branch)."""
        rand = [not greedy and random.random() < self.eps for _ in self.sizes]
        qs = None
        if not all(rand):
            with torch.no_grad():
                t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                qs = self.q(t)
        out = []
        for d, n in enumerate(self.sizes):
            if rand[d]:
                out.append(0 if random.random() < self.explore_noop[d] else random.randrange(1, n))
            else:
                out.append(int(qs[d].argmax(dim=1).item()))
        h = self.hold_explore
        if h is None or greedy:
            return tuple(out)
        if self.hold_left > 0:
            self.hold_left -= 1
            for b in h["freeze"]:
                out[b] = 0
            out[h["branch"]] = 0 if self.hold_left > 0 else h["stop"]
        elif rand[h["branch"]] and out[h["branch"]] == h["start"] and random.random() < h["prob"]:
            self.hold_left = random.randint(*h["ticks"])
        return tuple(out)

    def end_hold(self):
        """Episode over: drop any hold-explore in progress."""
        self.hold_left = 0

    def remember(self, s, a, r, s2, done):
        self.replay.push(s, a, r, s2, done)

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def _targets(self, s2, r, d):
        nxt = self.q(s2)
        tq = self.target(s2)
        q_next = torch.stack([t.gather(1, n.argmax(dim=1, keepdim=True))
                              for n, t in zip(nxt, tq)]).mean(dim=0)
        return r + self.gamma * q_next * (1.0 - d)

    def learn(self):
        if len(self.replay) < self.batch_size:
            return None
        s, a, r, s2, d = self.replay.sample(self.batch_size)
        s, a, r, s2, d = (x.to(self.device) for x in (s, a, r, s2, d))
        a = a.squeeze(1)                                  # [batch, branches]

        qs = self.q(s)
        q_sa = torch.cat([q.gather(1, a[:, i:i + 1]) for i, q in enumerate(qs)], dim=1)
        with torch.no_grad():
            target = self._targets(s2, r, d)
        loss = F.smooth_l1_loss(q_sa, target.expand_as(q_sa))

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def td_error(self, s, a, r, s2, done):
        """Mean over branches of |Double-DQN TD error| for one transition (no gradient)."""
        with torch.no_grad():
            x = torch.as_tensor(np.stack([s, s2]), dtype=torch.float32, device=self.device)
            qs = self.q(x[:1])
            rr = torch.tensor([[r]], dtype=torch.float32, device=self.device)
            dd = torch.tensor([[done]], dtype=torch.float32, device=self.device)
            y = float(self._targets(x[1:], rr, dd))
            return float(np.mean([abs(y - float(q[0, i])) for q, i in zip(qs, a)]))

    def save(self, path):
        torch.save({"q": self.q.state_dict(), "eps": self.eps, "learn_steps": self.learn_steps,
                    "sizes": self.sizes, "hidden": self.hidden}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.q.load_state_dict(ckpt["q"])
        self.target.load_state_dict(ckpt["q"])
        self.eps = ckpt.get("eps", self.eps_end)
        self.learn_steps = ckpt.get("learn_steps", 0)
