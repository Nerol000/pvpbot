"""Kit-aware opponents for kit_env.KitDuelEnv. Opt-in only (core/opponents.py is untouched).

KitFSM = the legacy ParameterizedFSM (all its spacing / s-tap / strafe / jump-reset logic) plus a
small kit layer evaluated first each tick:
  * ranged   : beyond `ranged_range`, with arrows (or a loaded crossbow) and probability
               `ranged_prob`, it switches to crossbow/bow, draws to full power, and looses.
  * melee    : holds the axe when `prefer_axe`, or when `axe_vs_shield` and the target's shield is up
               (an axe hit disables a raised shield for 5 s); otherwise the sword.
  * shield   : while recharging inside reach, raises the offhand shield with probability
               `shield_prob` for up to `shield_ticks`, dropping it as soon as a full-charge hit is on.
In the sword kit (sword only, no shield, no arrows) the kit layer never fires, so KitFSM behaves
exactly like the ParameterizedFSM genome it wraps.

KitAdaptiveTeacher / KitImprovementTeacher reuse the SAME bandit + evolution as AdaptiveTeacher /
ImprovementTeacher; the only changes are that the evolved genome also contains the kit knobs and the
FSM they drive is a KitFSM.
"""

import math

import kits as K
from core.opponents import ParameterizedFSM, AdaptiveTeacher, ImprovementTeacher
from environment import IDLE, LOOK_AT_TARGET, REACH, _ray_hits
from kit_env import HOLD_SWORD, HOLD_AXE, HOLD_BOW, HOLD_CROSSBOW, USE_START, USE_STOP

_HOLD = {K.SWORD: HOLD_SWORD, K.AXE: HOLD_AXE, K.BOW: HOLD_BOW, K.CROSSBOW: HOLD_CROSSBOW}

KIT_DEFAULTS = dict(
    prefer_axe=False, axe_vs_shield=True, shield_prob=0.3, shield_ticks=6,
    ranged_prob=0.5, ranged_range=8.0, crossbow_first=True,
)
KIT_PARAM_SPACE = {
    "shield_prob": (0.0, 0.8), "shield_ticks": (2, 15, "int"),
    "ranged_prob": (0.0, 1.0), "ranged_range": (5.0, 15.0),
}
KIT_BOOL_PARAMS = ("prefer_axe", "axe_vs_shield", "crossbow_first")


class KitFSM(ParameterizedFSM):
    DEFAULTS = {**ParameterizedFSM.DEFAULTS, **KIT_DEFAULTS}

    def __init__(self, name="kit_fsm", seed=0, **params):
        super().__init__(name=name, seed=seed, **params)
        self._shield = 0
        self._ranged = False
        self._counts.update({"shield": 0, "ranged": 0, "switch": 0})

    def reset(self):
        super().reset()
        self._shield = 0
        self._ranged = False

    def _tally(self, me, opp, kind):
        self._ticks += 1
        self._dist_sum += math.hypot(opp.x - me.x, opp.z - me.z)
        self._counts[kind] += 1

    def act(self, env, me, opp) -> int:
        p = self.params
        dist = math.hypot(opp.x - me.x, opp.z - me.z)
        main = me.main_item()
        aimed = env._aim_error(me, opp) <= p["aim_tol"]

        # --- ranged: finish what's in the hands first
        use = me.use_item()
        if use in (K.BOW, K.CROSSBOW):
            if not aimed:
                self._tally(me, opp, "ranged")
                return LOOK_AT_TARGET
            done = (me.use_ticks >= K.BOW_FULL_DRAW) if use == K.BOW \
                else (me.use_ticks >= K.CROSSBOW_LOAD_TICKS)
            if done or dist < 0.5 * p["ranged_range"]:
                self._tally(me, opp, "ranged")
                return USE_STOP
            self._tally(me, opp, "ranged")
            return IDLE
        if me.use_held and use == K.EMPTY and main in (K.BOW, K.CROSSBOW):
            self._tally(me, opp, "ranged")
            return USE_STOP                              # just fired / out of arrows: let go

        has_ammo = me.arrows > 0 or me.xbow_loaded
        if dist > p["ranged_range"] and has_ammo and (me.has_item(K.BOW) or me.has_item(K.CROSSBOW)):
            if not self._ranged and self.rng.random() < p["ranged_prob"]:
                self._ranged = True
        elif dist < 0.6 * p["ranged_range"] or not has_ammo:
            self._ranged = False
        if self._ranged:
            if use == K.SHIELD or (me.use_held and use == K.EMPTY):
                self._tally(me, opp, "ranged")
                return USE_STOP                          # lower the shield before going ranged
            want = K.CROSSBOW if (me.xbow_loaded or p["crossbow_first"]) else K.BOW
            if not me.has_item(want):
                want = K.BOW if want == K.CROSSBOW else K.CROSSBOW
            if want in me.hotbar and main != want:
                self._tally(me, opp, "switch")
                return _HOLD[want]
            if main == want:
                if not aimed:
                    self._tally(me, opp, "ranged")
                    return LOOK_AT_TARGET
                self._tally(me, opp, "ranged")
                return USE_START

        # --- melee weapon choice
        opp_blocking = opp.blocking()
        want = K.AXE if (p["prefer_axe"] or (p["axe_vs_shield"] and opp_blocking)) else K.SWORD
        if want not in me.hotbar:
            want = K.SWORD if K.SWORD in me.hotbar else K.AXE
        if want in me.hotbar and main != want:
            if me.use_hand == 2 and use == K.SHIELD and not opp_blocking:
                pass                                     # keep blocking; switch after
            else:
                self._tally(me, opp, "switch")
                return _HOLD[want]

        # --- shield
        ready = me.charge >= 1.0
        if use == K.SHIELD:
            if (ready and _ray_hits(me, opp)) or self._shield <= 0:
                self._shield = 0
                self._tally(me, opp, "shield")
                return USE_STOP
            self._shield -= 1
            self._tally(me, opp, "shield")
            return IDLE if aimed else LOOK_AT_TARGET
        if me.use_held:
            self._tally(me, opp, "shield")
            return USE_STOP                              # shield disabled mid-hold: let go
        if (me.offhand == K.SHIELD and me.shield_cd == 0 and not ready
                and dist <= REACH + 1.0 and self.rng.random() < p["shield_prob"]):
            self._shield = p["shield_ticks"]
            self._tally(me, opp, "shield")
            return USE_START

        return super().act(env, me, opp)

    # --- presets
    @classmethod
    def champion(cls, seed=0):
        base = ParameterizedFSM.champion(seed=seed).params
        return cls(name="champion", seed=seed, **{**base, **KIT_DEFAULTS})


# Anchors = the six AdaptiveTeacher seed genomes with default kit knobs, plus two kit-specific
# styles so the population starts with real ranged and shield/axe play.
KIT_SEED_MODES = {k: {**v, **KIT_DEFAULTS} for k, v in AdaptiveTeacher.SEED_MODES.items()}
KIT_SEED_MODES["archer"] = {**AdaptiveTeacher.SEED_MODES["evasive"], **KIT_DEFAULTS,
                            "ranged_prob": 0.9, "ranged_range": 7.0, "shield_prob": 0.2}
KIT_SEED_MODES["shield_axe"] = {**AdaptiveTeacher.SEED_MODES["pressure"], **KIT_DEFAULTS,
                                "prefer_axe": True, "shield_prob": 0.6, "shield_ticks": 8,
                                "ranged_prob": 0.1}


class _KitPopulation:
    """Mixin: kit genome space + KitFSM driver for the AdaptiveTeacher family."""
    SEED_MODES = KIT_SEED_MODES
    PARAM_SPACE = {**AdaptiveTeacher.PARAM_SPACE, **KIT_PARAM_SPACE}
    BOOL_PARAMS = AdaptiveTeacher.BOOL_PARAMS + KIT_BOOL_PARAMS

    def _use_kit_fsm(self, seed):
        self._fsm = KitFSM(name=f"{self.name}_fsm", seed=seed)
        for g in self._genome.values():
            for k, v in KIT_DEFAULTS.items():
                g.setdefault(k, v)


class KitAdaptiveTeacher(_KitPopulation, AdaptiveTeacher):
    def __init__(self, name="teacher", seed=0, **kw):
        super().__init__(name=name, seed=seed, **kw)
        self._use_kit_fsm(seed)


class KitImprovementTeacher(_KitPopulation, ImprovementTeacher):
    def __init__(self, name="improve", seed=0, **kw):
        kw.setdefault("pop_size", 10)    # 8 anchors -> leave room for evolved genomes
        super().__init__(name=name, seed=seed, **kw)
        self._use_kit_fsm(seed)
        self._activate(self._active)
