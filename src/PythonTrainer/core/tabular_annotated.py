# =============================================================================================
# tabular_annotated.py - READING COPY of core\tabular.py with comments on WHY the Q-table settings
# (lines 75-77 of the real file) were chosen (made 2026-12-23). NOT used by any training: the real,
# frozen file is core\tabular.py (hash in study2_v1.0_code_manifest.txt). Code identical; comments added.
# Note: the docstring below says '24-cell'; the Q-table actually uses 48 states (distance 3 x direction 8
# x charged 2, environment.state_index). The '24' is left over from before the 'charged' bit was added.
# =============================================================================================

"""Tabular Q-learning learner (Python port of RL/Simulator's QTable.java + Agent.java).

Faithful to the Java version's update rule and CSV format, but generalized so it plugs into
the shared experiment loop:
  - state space  = the env's 24-cell discrete index (Environment.state_index)
  - action space = the env's 15-action space (environment.NUM_ACTIONS)
  - learn() returns |TD error| so H1 can log it per step.

The Java learner used a fixed epsilon=0.2; here epsilon decays (start->end) like the DQN
so both architectures share the same exploration schedule for a fair comparison. Set
eps_start == eps_end to recover the fixed-epsilon Java behavior.
"""

import random

from environment import NUM_ACTIONS  # 15-action space, shared with the neural learner


class QTable:
    """A [num_states][num_actions] table with the Java save/load CSV format.

    CSV: first line "numStates,numActions", then one row of comma-separated doubles per state.
    Matches RL/Simulator QTable.save()/load() and the mod's QTableLoader, so a trained table
    is loadable by both.
    """

    def __init__(self, num_states, num_actions):
        self.num_states = num_states
        self.num_actions = num_actions
        self.q = [[0.0] * num_actions for _ in range(num_states)]

    def best_action(self, s):
        row = self.q[s]
        best_a, best_q = 0, row[0]
        for a in range(1, self.num_actions):
            if row[a] > best_q:
                best_q, best_a = row[a], a
        return best_a

    def max_q(self, s):
        return max(self.q[s])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{self.num_states},{self.num_actions}\n")
            for s in range(self.num_states):
                f.write(",".join(repr(v) for v in self.q[s]) + "\n")

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            file_states, file_actions = int(header[0]), int(header[1])
            if file_states != self.num_states or file_actions != self.num_actions:
                raise ValueError(
                    f"QTable dimension mismatch: file {file_states}x{file_actions}, "
                    f"expected {self.num_states}x{self.num_actions}")
            for s in range(self.num_states):
                cells = f.readline().strip().split(",")
                self.q[s] = [float(c) for c in cells]


class TabularQLearner:
    """Q-learning agent with the shared learner API. Update rule mirrors Agent.learn():
    Q(s,a) += lr(s,a) * (r + gamma * max_a' Q(s',a') * (1-done) - Q(s,a)).

    The learning rate is ANNEALED per (state, action) by visit count:
        lr(s,a) = max(lr_end, lr_start / (1 + n(s,a) * lr_decay)).
    A constant lr (the old fixed 0.1) never lets a cell settle: every episode yanks Q(s,a) by
    10% of the TD error against a STOCHASTIC opponent, so the greedy action inside a coarse
    48-cell bucket keeps flipping between evals -> the jagged, non-converging health_diff curve.
    Count-based annealing is the classic Robbins-Monro condition for tabular Q-learning to
    converge: early visits move fast (learn), later visits move little (stabilize the policy) as
    epsilon drops. Set lr_decay=0 to recover the old fixed-lr behavior."""

    # ---- WHY these settings (lines 75-77 of core\tabular.py) ------------------------------------
    # lr=0.1 (starting learning rate): the value of the original Java Q-table (RL/Simulator), a common
    #     textbook choice. Each update moves a score 10% of the way toward its new target at first.
    # lr_decay=0.002 (how fast the learning rate shrinks): lr(s,a) = 0.1 / (1 + 0.002 x visits of that
    #     cell). Halves after 500 visits, reaches the floor 0.01 after 4,500 visits. Reason (class
    #     docstring): with a fixed 0.1 the scores never settled against a random-acting opponent, so the
    #     chosen move kept flipping; shrinking steps = fast learning early, stable choices later (the
    #     classic Robbins-Monro condition for Q-learning to converge). The exact number 0.002 has no
    #     recorded tuning - it is a chosen value.
    # lr_end=0.01 (floor): never stop learning completely, because the training opponents keep
    #     changing their style (code comment: 'so a non-stationary opponent stays trackable').
    # gamma=0.9 (discount): carried over from the Java Q-table; no other recorded reason. NOTE: DQN and
    #     PPO use 0.99. 0.9 means the Q-table looks ~10 moves (~0.5 s of game time) ahead, the networks
    #     ~100 moves (~5 s) - a real difference between the methods that the paper should state.
    # eps_start=1.0, eps_end=0.05, eps_decay=0.9995 (exploration): exactly the DQN's schedule, so both
    #     explore the same way and only the method differs (module docstring: 'share the same
    #     exploration schedule for a fair comparison'). The Java version used a fixed 20% random moves.
    # seed=0: overwritten by each run's seed (reproducible random moves).
    # ---------------------------------------------------------------------------------------------
    def __init__(self, num_states, num_actions=NUM_ACTIONS, *,
                 lr=0.1, lr_end=0.01, lr_decay=0.002, gamma=0.9,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.9995, seed=0):
        self.table = QTable(num_states, num_actions)
        self.num_states = num_states
        self.num_actions = num_actions
        self.lr = lr                 # starting (max) learning rate
        self.lr_end = lr_end         # floor so a non-stationary opponent stays trackable
        self.lr_decay = lr_decay     # visit-count anneal speed (0 -> constant lr)
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.rng = random.Random(seed)
        # Per-(s,a) visit counts drive the annealing schedule.
        self.counts = [[0] * num_actions for _ in range(num_states)]

    def act(self, s, greedy=False):
        if (not greedy) and self.rng.random() < self.eps:
            return self.rng.randrange(self.num_actions)
        return self.table.best_action(s)

    def observe(self, s, a, r, s2, done):
        """One Q-update. Returns |TD error| (the H1 secondary metric)."""
        target = r + (0.0 if done else self.gamma * self.table.max_q(s2))
        td = target - self.table.q[s][a]
        self.counts[s][a] += 1
        lr = max(self.lr_end, self.lr / (1.0 + self.counts[s][a] * self.lr_decay))
        self.table.q[s][a] += lr * td
        return abs(td)

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def save(self, path, deploy_safe=False):
        """Persist the table in the Java-compatible CSV format.

        deploy_safe=True masks every NEVER-VISITED (count == 0) cell down to a pessimistic
        floor before writing. Q is zero-initialized, so against a strong opponent (where the
        learned landscape is almost entirely negative) an untrained 0.0 cell out-ranks every
        real, negative learned action -- the greedy argmax then latches onto an action the
        learner never actually tried (typically LOOK_AT / IDLE / a random turn), which is a
        big part of the "bot just stands/turns and never commits" pathology. Flooring those
        cells guarantees the deployed greedy policy only ever selects actions the learner has
        real evidence for. Visited cells are written unchanged, so a well-trained table is
        byte-identical to a plain save()."""
        if not deploy_safe:
            self.table.save(path)
            return
        visited = [self.table.q[s][a]
                   for s in range(self.num_states)
                   for a in range(self.num_actions)
                   if self.counts[s][a] > 0]
        floor = (min(visited) - 1.0) if visited else 0.0
        snapshot = [
            [self.table.q[s][a] if self.counts[s][a] > 0 else floor
             for a in range(self.num_actions)]
            for s in range(self.num_states)
        ]
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{self.num_states},{self.num_actions}\n")
            for row in snapshot:
                f.write(",".join(repr(v) for v in row) + "\n")

    def load(self, path):
        self.table.load(path)
