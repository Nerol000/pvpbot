"""Smoke checks for the kit env (python test_kit_env.py). Fast; no training."""

import math

import kits as K
from environment import ATTACK, IDLE, LOOK_AT_TARGET, SPRINT_FORWARD
from kit_env import (KitDuelEnv, KIT_OBS_DIM, HOLD_AXE, HOLD_BOW, HOLD_CROSSBOW, SWAP_HANDS,
                     USE_START, USE_STOP)
from kit_opponents import KitFSM, KitAdaptiveTeacher, KitImprovementTeacher


class Scripted:
    def __init__(self, actions):
        self.actions = list(actions)

    def reset(self):
        pass

    def act(self, env, me, opp):
        return self.actions.pop(0) if self.actions else IDLE


def place(env, gap):
    env.bot1.x, env.bot1.z, env.bot1.yaw = 0.0, 0.0, 0.0
    env.bot2.x, env.bot2.z, env.bot2.yaw = gap, 0.0, 180.0


def test_armor():
    assert abs(K.KITS["sword"].damage_multiplier(7.0) - 0.1188) < 1e-3
    assert abs(K.KITS["axe"].damage_multiplier(7.0) - 0.27) < 1e-3


def test_sword_hit_and_iframes():
    env = KitDuelEnv("sword", seed=0)
    env.reset()
    place(env, 2.0)
    _, _, _, info = env.step_against(ATTACK, Scripted([]))
    assert abs(info["dmg_dealt"] - 7.0 * K.KITS["sword"].damage_multiplier(7.0)) < 1e-6
    assert env.bot1.charge < 0.2
    place(env, 2.0)
    _, _, _, info = env.step_against(ATTACK, Scripted([]))   # weak swing inside i-frames
    assert info["dmg_dealt"] == 0.0


def test_shield_and_axe_disable():
    env = KitDuelEnv("axe", seed=0)
    env.reset()
    place(env, 2.0)
    opp = Scripted([USE_START] * 10)
    for _ in range(6):
        env.step_against(IDLE, opp)
    assert env.bot2.blocking()
    _, _, _, info = env.step_against(ATTACK, opp)            # sword into shield: blocked
    assert info["dmg_dealt"] == 0.0 and env.bot2.blocking()
    env.step_against(HOLD_AXE, opp)
    for _ in range(25):
        place(env, 2.0)
        env.step_against(IDLE, opp)
    place(env, 2.0)
    env.step_against(ATTACK, opp)                            # axe disables the shield
    assert not env.bot2.blocking() and env.bot2.shield_cd > 90


def test_bow_and_crossbow():
    env = KitDuelEnv("axe", seed=0)
    env.reset()
    place(env, 10.0)
    hp = env.bot2.health
    acts = [LOOK_AT_TARGET, HOLD_BOW, USE_START] + [IDLE] * 21 + [USE_STOP] + [IDLE] * 10
    for a in acts:
        env.step_against(a, Scripted([]))
        env.bot2.x, env.bot2.z = 10.0, 0.0
    assert env.bot1.arrows == 5 and env.bot2.health < hp, (env.bot1.arrows, env.bot2.health)
    acts = [HOLD_CROSSBOW, USE_START] + [IDLE] * 26 + [USE_STOP]
    for a in acts:
        env.step_against(a, Scripted([]))
    assert env.bot1.xbow_loaded and env.bot1.arrows == 4
    env.step_against(USE_START, Scripted([]))
    assert not env.bot1.xbow_loaded and len(env.arrows) == 1


def test_swap_and_hunger():
    env = KitDuelEnv("axe", seed=0)
    env.reset()
    env.step_against(SWAP_HANDS, Scripted([]))
    assert env.bot1.main_item() == K.SHIELD and env.bot1.offhand == K.SWORD
    env.bot1.food, env.bot1.saturation = 6, 0.0
    env.step_against(SPRINT_FORWARD, Scripted([]))
    assert not env.bot1.sprinting


def test_rollouts():
    for kit, opp in (("sword", KitFSM.champion(seed=0)), ("axe", KitAdaptiveTeacher(seed=0)),
                     ("axe", KitImprovementTeacher(seed=0))):
        env = KitDuelEnv(kit, seed=1, max_steps=1500)
        me = KitFSM.champion(seed=3)
        for _ in range(2):
            obs, _ = env.reset()
            opp.reset()
            me.reset()
            done = False
            while not done:
                assert obs.shape == (KIT_OBS_DIM,) and all(math.isfinite(x) for x in obs)
                obs, r, done, _ = env.step_against(me.act(env, env.bot1, env.bot2), opp)
        print(f"  {kit}/{type(opp).__name__}: steps={env.steps} hp={env.bot1.health:.1f}/"
              f"{env.bot2.health:.1f} arrows={env.bot1.arrows}/{env.bot2.arrows} "
              f"food={env.bot1.food}/{env.bot2.food} beh={me.behavior_summary()}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
