"""PPO learner with the same interface as train_study2's QTableLearner / DQNLearner:
begin / act / learn (returns |TD error| for the Surpriser) / end_episode / policy / save.

Surpriser signal: |r + gamma * V(s') * (1 - done) - V(s)| from the current critic, i.e. the
same kind of one-step TD error the DQN learner reports (there with Q instead of V).
Tests use the greedy policy (most likely action), like the Q-table and DQN."""

import torch

import study2_common as sc
from environment import NUM_ACTIONS
from ppo.ppo_agent import PPOAgent


class PPOLearner:
    ext = "pt"

    def __init__(self, seed, hidden, threads, coarse=False):
        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        self.obs = sc.obs_fn(coarse)
        self.agent = PPOAgent(sc.obs_dim(coarse), NUM_ACTIONS, hidden=hidden, seed=seed)

    def begin(self, env):
        self._o = self.obs(env, env.bot1, env.bot2)
        self._logits, self._v = self.agent.evaluate(self._o)

    def act(self, env):
        self._a, self._logp = self.agent.sample(self._logits)
        return self._a

    def learn(self, env, r, done):
        o2 = self.obs(env, env.bot1, env.bot2)
        logits2, v2 = self.agent.evaluate(o2)
        d = float(done)
        td = abs(r + self.agent.gamma * v2 * (1.0 - d) - self._v)
        self.agent.store(self._o, self._a, self._logp, r, d, self._v)
        if self.agent.full():
            self.agent.update(last_value=v2)
            if not done:                      # networks changed: refresh the next state's outputs
                logits2, v2 = self.agent.evaluate(o2)
        self._o, self._logits, self._v = o2, logits2, v2
        return td

    def end_episode(self):
        pass

    def policy(self):
        obs, agent = self.obs, self.agent
        return lambda env, me, opp: agent.greedy(obs(env, me, opp))

    def save(self, path):
        self.agent.save(path)


def load_policy(path, hidden=128, coarse=False):
    """Greedy policy from a saved PPO snapshot. Works for either side: policy(env, me, opp)."""
    agent = PPOAgent(sc.obs_dim(coarse), NUM_ACTIONS, hidden=hidden)
    agent.load(path)
    obs = sc.obs_fn(coarse)
    return lambda env, me, opp: agent.greedy(obs(env, me, opp))
