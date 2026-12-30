"""Study 2 training opponents (roles). Study 1's classes in core/opponents.py are NOT changed.

    Role              Class                      Genome choice is rewarded by
    ----------------  -------------------------  ---------------------------------------------
    fixed_champion    ParameterizedFSM.champion  (nothing -- one hand-tuned genome, Study 1)
    evolved_champion  EvolvedChampion            its own health difference at the end of a fight
    surpriser         AdaptiveTeacher            learner's mean |TD error| per fight (Study 1)
    mentor            ImprovementTeacher         change in learner's checkpoint score (Study 1)
    pacer             Pacer                      -|health difference| (+ optional no-damage penalty)
    randomizer        Randomizer                 (nothing -- a new uniform random genome per fight)

EvolvedChampion and Pacer reuse AdaptiveTeacher's population, UCB selection and evolution
unchanged; only the reward differs. The trainer reports each finished fight through
episode_result(); the reward is committed at the next reset(), exactly like Surpriser's TD reward.
"""

import random

from environment import MAX_HEALTH
from core.opponents import Opponent, ParameterizedFSM, AdaptiveTeacher


def random_genome(rng):
    """Uniform random genome over the same search space the evolving roles use."""
    g = dict(ParameterizedFSM.DEFAULTS)
    for k, spec in AdaptiveTeacher.PARAM_SPACE.items():
        v = rng.uniform(spec[0], spec[1])
        g[k] = int(round(v)) if len(spec) == 3 else v
    for k in AdaptiveTeacher.BOOL_PARAMS:
        g[k] = rng.random() < 0.5
    return g


class _FightRewardTeacher(AdaptiveTeacher):
    """AdaptiveTeacher whose per-fight reward comes from the fight result, not from TD error."""

    def feedback(self, td):
        return   # TD error is not this role's objective

    def fight_reward(self, hd_learner, total_damage, timed_out):
        raise NotImplementedError

    def episode_result(self, hd_learner, total_damage, timed_out):
        """Called once after each training fight. AdaptiveTeacher._commit_episode() (run by the
        next reset()) uses _ep_td_sum / _ep_ticks as the reward, so store the reward there."""
        self._ep_td_sum = float(self.fight_reward(hd_learner, total_damage, timed_out))
        self._ep_ticks = 1


class EvolvedChampion(_FightRewardTeacher):
    """Evolves genomes that beat the learner. Reward = the opponent's own end-of-fight health
    difference (-1..+1) = -(learner's health difference). Starts from Study 1's 6 anchors plus the
    hand-tuned Champion genome (also an anchor), with the same 6 evolvable slots (pop 13)."""

    SEED_MODES = {**AdaptiveTeacher.SEED_MODES, "champion": ParameterizedFSM.champion().params}

    def __init__(self, name="evolved_champion", seed=0, **kw):
        kw.setdefault("pop_size", 13)
        super().__init__(name=name, seed=seed, **kw)

    def fight_reward(self, hd_learner, total_damage, timed_out):
        return -hd_learner


class Pacer(_FightRewardTeacher):
    """Evolves genomes that give the learner even fights. Reward = -|health difference|.
    variant "B" subtracts `penalty` when the two fighters together dealt less than half a health
    bar, so a genome cannot score "even" by avoiding the fight."""

    def __init__(self, name="pacer", seed=0, variant="B", penalty=1.0, **kw):
        if variant not in ("A", "B"):
            raise ValueError(f"Pacer variant must be A or B, got {variant!r}")
        self.variant = variant
        self.penalty = penalty
        super().__init__(name=name, seed=seed, **kw)

    def fight_reward(self, hd_learner, total_damage, timed_out):
        r = -abs(hd_learner)
        if self.variant == "B" and total_damage < 0.5 * MAX_HEALTH:
            r -= self.penalty
        return r


class Randomizer(Opponent):
    """Control role: a new uniform random genome from the search space every fight, no reward."""

    def __init__(self, name="randomizer", seed=0):
        self.name = name
        self.rng = random.Random(seed)
        self._fsm = ParameterizedFSM(name="randomizer_fsm", seed=seed)
        self._genome = None

    def reset(self):
        self._genome = random_genome(self.rng)
        self._fsm.params = {**ParameterizedFSM.DEFAULTS, **self._genome}
        self._fsm.reset()

    def act(self, env, me, opp) -> int:
        return self._fsm.act(env, me, opp)

    def behavior_summary(self):
        return self._fsm.behavior_summary()

    def current_genome(self):
        return self._genome
