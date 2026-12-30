# =============================================================================================
# ppo_agent_annotated.py - READING COPY of ppo\ppo_agent.py with line-by-line comments (made 2026-12-23).
# NOT used by any training: the real, frozen file is ppo\ppo_agent.py (hash in study2_v1.0_code_manifest.txt).
# The code below is identical to ppo\ppo_agent.py; only the comments were added.
# =============================================================================================

"""PPO (clipped objective, GAE) actor-critic for the duel env. CPU, two small MLPs
(actor and critic, no shared layers). Deterministic for a given seed: action sampling
uses its own torch.Generator and minibatch shuffling its own numpy Generator."""
# ^ File summary: a PPO learner with two networks - the ACTOR ("player": how likely is each move?)
#   and the CRITIC ("judge": how well is this fight going?). Same seed -> exactly the same run.

import numpy as np                 # NumPy: fast arrays of numbers
import torch                       # PyTorch: the neural-network library
import torch.nn as nn              # building blocks for networks
import torch.nn.functional as F    # ready-made functions (softmax, loss functions)


def _mlp(inp, hidden, out, out_gain):
    # Builds one small network: inp inputs -> hidden -> hidden -> out outputs.
    net = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(),     # layer 1: 13 -> 128; Tanh squeezes values into -1..+1
                        nn.Linear(hidden, hidden), nn.Tanh(),  # layer 2: 128 -> 128, Tanh again
                        nn.Linear(hidden, out))                 # output layer: 128 -> out
    linears = [m for m in net if isinstance(m, nn.Linear)]      # the 3 weight layers
    for i, m in enumerate(linears):
        nn.init.orthogonal_(m.weight, out_gain if i == len(linears) - 1 else np.sqrt(2))
        # ^ starting weights ("orthogonal" initialisation, standard for PPO). The LAST layer uses out_gain:
        #   0.01 for the actor -> all 15 moves start with almost equal chance (nearly random at first)
        nn.init.zeros_(m.bias)                                  # starting offsets = 0
    return net


class PPOAgent:
    def __init__(self, obs_dim, num_actions, *, hidden=128, lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, rollout=2048, epochs=10, minibatch=256, ent_coef=0.01,
                 vf_coef=0.5, max_grad_norm=0.5, seed=0):
        # Settings (the values used in the studies are these defaults):
        #   hidden 128 neurons per layer; lr = learning rate 0.0003; gamma = discount 0.99
        #   lam = 0.95: how far ahead to look when judging a move ("GAE", see update())
        #   clip = 0.2: never change a move's chance by more than about 20% in one update
        #   rollout = 2,048 moves collected before each update (about 4-6 fights)
        #   epochs = 10 passes over those moves per update; minibatch = 256 moves per learning step
        #   ent_coef = 0.01: small bonus for keeping some variety in its choices
        #   vf_coef = 0.5: how much the critic's error counts in the total error
        #   max_grad_norm = 0.5: limit on how big one weight change may be
        #
        # ---- WHY these values (lines 23-24 of ppo_agent.py) -----------------------------------------
        # PPO was added on 11/30 as the second neural-network method; no recorded tuning experiment was run.
        # The values are the standard PPO settings from the original paper (Schulman et al. 2017, reference
        # [9], its continuous-control settings) and the widely used Stable-Baselines3 defaults:
        #   lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, rollout=2048, epochs=10, vf_coef=0.5,
        #   max_grad_norm=0.5 -> exactly those standard defaults.
        #   gamma=0.99 is also the DQN's value, so both networks look equally far ahead.
        #   minibatch=256 (standard is 64): larger batches -> fewer, smoother steps; faster on a CPU.
        #   ent_coef=0.01 (Stable-Baselines3 uses 0; the PPO paper used 0.01 for its Atari games): a small
        #       bonus that keeps PPO trying varied moves, since it has no separate random-move schedule.
        #   hidden=128 (Stable-Baselines3 uses 64): set to match the DQN's 128 so the two networks are the
        #       same size and only the learning method differs. Tanh and the orthogonal start weights in
        #       _mlp() are also the Stable-Baselines3 defaults.
        # ---------------------------------------------------------------------------------------------
        self.num_actions = num_actions                                   # 15 moves
        self.gamma, self.lam, self.clip = gamma, lam, clip               # remember discount, GAE factor, clip
        self.rollout, self.epochs, self.minibatch = rollout, epochs, minibatch   # remember batch settings
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm  # remember weights/limits
        self.hidden = hidden                                             # remember the layer width (saved with snapshots)

        self.actor = _mlp(obs_dim, hidden, num_actions, 0.01)   # PLAYER: 13 inputs -> 15 move preferences
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)             # JUDGE: 13 inputs -> 1 number (how well it's going)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()),
                                    lr=lr, eps=1e-5)            # Adam adjusts the weights of BOTH networks
        self.gen = torch.Generator().manual_seed(seed)          # its own random-number source for choosing moves
        self.rng = np.random.default_rng(seed)                  # its own random-number source for shuffling batches

        # The short-term "rollout" store: room for exactly 2,048 moves (overwritten after every update).
        self.buf_obs = np.zeros((rollout, obs_dim), dtype=np.float32)   # what it saw (2,048 x 13)
        self.buf_act = np.zeros(rollout, dtype=np.int64)                # which move it chose
        self.buf_logp = np.zeros(rollout, dtype=np.float32)             # how likely that move was (as a log)
        self.buf_rew = np.zeros(rollout, dtype=np.float32)              # the reward it got
        self.buf_done = np.zeros(rollout, dtype=np.float32)             # did the fight end? (1/0)
        self.buf_val = np.zeros(rollout, dtype=np.float32)              # the judge's estimate at that moment
        self.n = 0                                                      # how many moves are stored now
        self.updates = 0                                                # how many updates so far
        self.last_stats = {}                                            # numbers about the last update (for logs)

    # ---------------------------------------------------------------- acting
    @torch.no_grad()                                    # no learning while acting (faster)
    def evaluate(self, obs):
        """(action logits, state value) for one observation."""
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)     # 13 numbers -> tensor
        return self.actor(x)[0], float(self.critic(x)[0, 0])
        # ^ returns the player's 15 raw preferences ("logits") and the judge's estimate for this situation

    @torch.no_grad()
    def sample(self, logits):
        """Sample an action from the policy; returns (action, log-prob)."""
        logp_all = F.log_softmax(logits, dim=-1)        # turn the 15 preferences into probabilities (as logs)
        a = int(torch.multinomial(logp_all.exp(), 1, generator=self.gen).item())
        # ^ TRAINING: pick a move AT RANDOM, weighted by those probabilities (this is PPO's exploration)
        return a, float(logp_all[a])                    # the move and how likely it was

    @torch.no_grad()
    def greedy(self, obs):
        """Most likely action (used for every test and by the Mentor)."""
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return int(self.actor(x).argmax(dim=1).item())  # TESTS: always the single most likely move, no randomness

    # ---------------------------------------------------------------- learning
    def store(self, obs, a, logp, r, done, v):
        # Save one move into the next free slot of the 2,048-move store.
        i = self.n
        self.buf_obs[i], self.buf_act[i], self.buf_logp[i] = obs, a, logp
        self.buf_rew[i], self.buf_done[i], self.buf_val[i] = r, done, v
        self.n += 1                                      # one more move stored

    def full(self):
        return self.n >= self.rollout                    # True when 2,048 moves are stored -> time to update

    def update(self, last_value):
        """One PPO update on the stored rollout. last_value = V(state after the last step)."""
        n = self.n                                       # number of stored moves (2,048)
        rew, done, val = self.buf_rew[:n], self.buf_done[:n], self.buf_val[:n]
        # Step 1 - "advantage": for every move, was it BETTER or WORSE than the judge expected?
        # (GAE: computed backwards from the last move, mixing near and far future with lam = 0.95)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in range(n - 1, -1, -1):                   # go backwards through the moves
            nv = last_value if t == n - 1 else val[t + 1]         # the judge's estimate of the NEXT situation
            nonterm = 1.0 - done[t]                                # 0 if the fight ended here, else 1
            delta = rew[t] + self.gamma * nv * nonterm - val[t]    # surprise: (reward + future) - what was expected
            gae = delta + self.gamma * self.lam * nonterm * gae    # add the discounted surprises that follow
            adv[t] = gae                                           # advantage of this move
        ret = adv + val                                  # the target the judge should have predicted ("return")
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)    # rescale advantages to average 0, spread 1 (stabler)

        obs = torch.as_tensor(self.buf_obs[:n])          # turn the stored moves into tensors
        act = torch.as_tensor(self.buf_act[:n])
        old_logp = torch.as_tensor(self.buf_logp[:n])    # how likely each move was BEFORE this update
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)

        kl_sum = ent_sum = clipfrac_sum = 0.0            # running totals, only for the log
        steps = 0
        # Step 2 - learn: 10 passes over the 2,048 moves, in random batches of 256.
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)               # shuffle the move order
            for s in range(0, n, self.minibatch):
                idx = torch.as_tensor(perm[s:s + self.minibatch])           # the next 256 moves
                logp_all = F.log_softmax(self.actor(obs[idx]), dim=-1)      # the player's probabilities NOW
                logp = logp_all.gather(1, act[idx].unsqueeze(1)).squeeze(1) # ... for the moves actually taken
                ratio = torch.exp(logp - old_logp[idx])  # new chance / old chance of each move (1 = unchanged)
                a = adv_t[idx]                           # was each move better (+) or worse (-) than expected?
                pg_loss = -torch.min(ratio * a, ratio.clamp(1 - self.clip, 1 + self.clip) * a).mean()
                # ^ PLAYER error: make good moves more likely and bad moves less likely, but the "clamp"
                #   stops any move's chance from changing by more than ~20% (clip 0.2) in one update
                v_loss = F.mse_loss(self.critic(obs[idx]).squeeze(1), ret_t[idx])
                # ^ JUDGE error: how far its estimates are from what actually happened
                entropy = -(logp_all.exp() * logp_all).sum(dim=1).mean()
                # ^ how spread out the player's choices are (higher = more variety)
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy
                # ^ total error: player error + half the judge error - a small reward for variety
                self.opt.zero_grad()                     # clear old gradient information
                loss.backward()                          # work out which direction to change each weight
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()),
                                         self.max_grad_norm)   # limit very large changes
                self.opt.step()                          # Adam changes the weights a little
                with torch.no_grad():                    # log-only numbers below (do not affect learning):
                    kl_sum += float((old_logp[idx] - logp).mean())   # how much the player changed (approx. KL)
                    ent_sum += float(entropy)                        # how varied its choices are
                    clipfrac_sum += float(((ratio - 1).abs() > self.clip).float().mean())  # share of moves hitting the clip
                steps += 1
        self.n = 0                                       # EMPTY the store: these 2,048 moves are thrown away
        self.updates += 1                                # one more update done
        self.last_stats = {"approx_kl": kl_sum / steps, "entropy": ent_sum / steps,
                           "clipfrac": clipfrac_sum / steps}   # averages for the log

    # ---------------------------------------------------------------- files
    def save(self, path):
        # Save both networks, the layer width and the update count (the snapshot files of the final test).
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "hidden": self.hidden, "updates": self.updates}, path)

    def load(self, path):
        # Load a saved snapshot back (final test, tournaments, Minecraft bot export).
        d = torch.load(path, map_location="cpu")
        self.actor.load_state_dict(d["actor"])           # restore the player
        self.critic.load_state_dict(d["critic"])         # restore the judge
        self.updates = d.get("updates", 0)               # restore the update count
