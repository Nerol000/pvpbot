# =============================================================================================
# dqn_annotated.py - READING COPY of dqn.py with line-by-line comments (made 2026-12-23).
# NOT used by any training: the real, frozen file is dqn.py (hash in study2_v1.0_code_manifest.txt).
# The code below is identical to dqn.py; only the comments were added.
# =============================================================================================

"""Double-DQN agent for the duel env: an MLP Q-network with a target network,
experience replay, and epsilon-greedy exploration. CPU-friendly."""
# ^ File summary: a DQN learner ("Double DQN" variant) with three parts - a neural network that
#   scores moves, a slowly updated copy of it (target network), and a memory of past moves.

import random                      # Python's random numbers: random moves (exploration), random batches
from collections import deque      # deque = a list with a maximum length; the oldest item drops out

import numpy as np                 # NumPy: fast arrays of numbers
import torch                       # PyTorch: the neural-network library
import torch.nn as nn              # nn = building blocks for networks (layers, activations)
import torch.nn.functional as F    # F = ready-made functions (e.g. the loss function used below)


class QNetwork(nn.Module):
    # The "brain": takes the 13 input numbers, outputs one score (Q-value) for each of the 15 moves.
    def __init__(self, obs_dim, num_actions, hidden=128):
        # obs_dim = number of inputs (13); num_actions = number of moves (15); hidden = layer width (128)
        super().__init__()                         # required set-up for every PyTorch network
        self.net = nn.Sequential(                  # layers applied one after another:
            nn.Linear(obs_dim, hidden), nn.ReLU(),     # layer 1: 13 inputs -> 128 numbers; ReLU turns negatives into 0
            nn.Linear(hidden, hidden), nn.ReLU(),      # layer 2: 128 -> 128, ReLU again
            nn.Linear(hidden, num_actions),            # output layer: 128 -> 15 scores, one per move
        )

    def forward(self, x):
        # Running the network: give it the inputs x, get back the 15 move scores.
        return self.net(x)


class ReplayBuffer:
    # The replay MEMORY: stores past moves so the DQN can re-study them later (Study 2 changes its size).
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)          # holds at most `capacity` moves; when full, the oldest is dropped

    def push(self, s, a, r, s2, done):
        # Store one move: what it saw (s), what it did (a), the reward (r), what it saw next (s2),
        # and whether the fight ended (done).
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        # Pick `batch_size` (128) stored moves at random to study.
        batch = random.sample(self.buf, batch_size)    # random moves from the whole memory (no repeats)
        s, a, r, s2, d = zip(*batch)                    # split the moves into 5 separate lists
        return (                                        # turn each list into a PyTorch tensor (array):
            torch.as_tensor(np.array(s), dtype=torch.float32),               # what it saw: 128 x 13 numbers
            torch.as_tensor(a, dtype=torch.int64).unsqueeze(1),              # which move it chose: 128 x 1
            torch.as_tensor(r, dtype=torch.float32).unsqueeze(1),            # the reward: 128 x 1
            torch.as_tensor(np.array(s2), dtype=torch.float32),              # what it saw next: 128 x 13
            torch.as_tensor(d, dtype=torch.float32).unsqueeze(1),            # fight ended? 1 or 0: 128 x 1
        )

    def __len__(self):
        return len(self.buf)                        # how many moves are stored right now


class DQNAgent:
    # The whole DQN learner: network + target network + memory + exploration + learning rule.
    def __init__(self, obs_dim, num_actions, *,
                 lr=1e-3, gamma=0.99, buffer_size=100_000, batch_size=128,
                 target_sync=1000, eps_start=1.0, eps_end=0.05, eps_decay=0.9995,
                 device=None, hidden=128):
        # Settings (the values used in the studies are these defaults unless noted):
        #   lr = learning rate 0.001 (how big each learning step is)
        #   gamma = discount 0.99 (how much future rewards count; 0.99 = almost as much as now)
        #   buffer_size = memory size 100,000 moves (Study 2 replaces the memory with 5,000 / 2,000)
        #   batch_size = 128 moves studied per learning step
        #   target_sync = refresh the target network every 1,000 learning steps (follow-up #2 pilot changed this)
        #   eps_start / eps_end / eps_decay = exploration: 100% random moves at first, shrinking x0.9995 per fight
        #     down to 5% (train_study2.py passes eps_decay=0.9995 explicitly)
        #   hidden = 128 neurons per layer
        #
        # ---- WHY these values (lines 49-52 of dqn.py) -----------------------------------------------
        # None of these numbers was tuned in a recorded experiment; they are standard choices carried over
        # from the project's earlier DQN trainer and frozen for Study 1. Reasons:
        #   lr=1e-3: the usual starting learning rate for the Adam optimizer on small networks (it is also
        #       PyTorch's Adam default). train_study2.py passes it explicitly.
        #   gamma=0.99: the value used in the original DQN paper (Mnih et al. 2015, reference [8]); the bot
        #       looks ~100 moves (~5 s of game time) ahead - long enough to plan a hit-and-retreat. PPO uses
        #       the same 0.99 (the Q-table uses 0.9, see core\tabular_annotated.py).
        #   buffer_size=100,000: a common size for small control tasks (the original DQN used 1,000,000 for
        #       Atari games); ~200-300 fights of experience. Study 2 tests whether this size matters.
        #   batch_size=128: a common batch size (the original DQN used 32); larger batches give smoother,
        #       steadier learning steps on a CPU.
        #   target_sync=1000: a common refresh interval for small tasks (the original DQN used 10,000).
        #       Follow-up #2's pilot (12/21) showed it matters a lot: refreshing every 100 steps or faster
        #       made the DQN fail to learn in this task, so 1,000 is inside the range that works.
        #   eps_start=1.0, eps_end=0.05, eps_decay=0.9995: standard epsilon-greedy exploration (Sutton & Barto
        #       [7], Mnih [8]). Exactly the same schedule as the Q-table on purpose, so only the method differs.
        #       Reaches 5% after ~6,000 fights (~12% of training; on the long side, not tuned).
        #   hidden=128: two layers of 128 - a standard small network for 13 inputs; even 8 neurons beat the
        #       Q-table in an earlier capacity check, so size is not what drives the results.
        #   device: the studies force the CPU (train_study2.py) so every run is exactly reproducible.
        # ---------------------------------------------------------------------------------------------
        self.num_actions = num_actions             # remember: 15 moves
        self.gamma = gamma                         # remember the discount
        self.batch_size = batch_size               # remember the batch size
        self.target_sync = target_sync             # remember how often to refresh the target network
        self.eps = eps_start                       # current share of random moves (starts at 1.0 = 100%)
        self.eps_end = eps_end                     # the minimum share (0.05 = 5%)
        self.eps_decay = eps_decay                 # multiply the share by this after every fight
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # ^ where to compute: the graphics card if available, else the CPU (the studies force the CPU)

        self.q = QNetwork(obs_dim, num_actions, hidden).to(self.device)       # the learning network ("online")
        self.target = QNetwork(obs_dim, num_actions, hidden).to(self.device)  # the slowly updated copy (target network)
        self.target.load_state_dict(self.q.state_dict())                     # start the copy identical to the original
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)               # Adam = the rule that adjusts the weights
        self.replay = ReplayBuffer(buffer_size)                               # the memory (train_study3.py swaps in a new size)
        self.learn_steps = 0                                                  # counts learning steps (for target refresh)

    def act(self, obs, greedy=False):
        # Choose a move for the current situation `obs` (the 13 numbers).
        if not greedy and random.random() < self.eps:
            return random.randrange(self.num_actions)       # EXPLORE: with chance eps, pick any move at random
        with torch.no_grad():                               # no learning while choosing (faster)
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # 13 numbers -> tensor
            return int(self.q(t).argmax(dim=1).item())      # EXPLOIT: pick the move with the highest score
        # greedy=True is used in all test fights: always the best move, never random.

    def remember(self, s, a, r, s2, done):
        # Store one move in the memory.
        self.replay.push(s, a, r, s2, done)

    def decay_epsilon(self):
        # Called after every fight: shrink the random share, but never below the minimum (5%).
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def learn(self):
        # One learning step (train_study2.py calls this every 4 moves).
        if len(self.replay) < self.batch_size:
            return None                                     # not enough moves stored yet (< 128): skip
        s, a, r, s2, d = self.replay.sample(self.batch_size)    # take 128 random moves from memory
        s, a, r, s2, d = (x.to(self.device) for x in (s, a, r, s2, d))   # move them to the CPU/GPU

        q_sa = self.q(s).gather(1, a)
        # ^ the network's CURRENT score for the move that was actually taken in each of the 128 moves
        with torch.no_grad():                               # the "answer key" below is not learned directly
            # Double DQN: action chosen by online net, valued by target net.
            next_a = self.q(s2).argmax(dim=1, keepdim=True)
            # ^ in the next situation, which move does the learning network think is best?
            q_next = self.target(s2).gather(1, next_a)
            # ^ how good is that move according to the slowly updated TARGET network?
            target = r + self.gamma * q_next * (1.0 - d)
            # ^ the score the move SHOULD have had: reward now + 0.99 x value of the next situation
            #   (if the fight ended, d = 1, so the future part is 0)
        loss = F.smooth_l1_loss(q_sa, target)
        # ^ how far the current scores are from the "should have" scores (Huber loss: robust to big errors)

        self.opt.zero_grad()                                # clear old gradient information
        loss.backward()                                     # work out which direction to change each weight
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0) # limit very large changes (keeps learning stable)
        self.opt.step()                                     # Adam changes the weights a little

        self.learn_steps += 1                               # one more learning step done
        if self.learn_steps % self.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())    # every 1,000 steps: refresh the target copy
        return float(loss.item())                           # report the error size (for logging)

    def save(self, path):
        # Save the learning network's weights, the current random share and the step count to a file
        # (these are the snapshot files used in the final test).
        torch.save({"q": self.q.state_dict(), "eps": self.eps,
                    "learn_steps": self.learn_steps}, path)

    def load(self, path):
        # Load a saved snapshot back (used by the final test and the Minecraft bot export).
        ckpt = torch.load(path, map_location=self.device)
        self.q.load_state_dict(ckpt["q"])                   # restore the learning network
        self.target.load_state_dict(ckpt["q"])              # make the target copy identical to it
        self.eps = ckpt.get("eps", self.eps_end)            # restore the random share (default: minimum)
        self.learn_steps = ckpt.get("learn_steps", 0)       # restore the step count
