"""Demo-only kit simulator: kit_env.KitDuelEnv plus the demo bot's fixes from demo_env.py.

Used only to train the science-fair weapon-kit bot (train_dqn.py --kit sword|axe --demo-mechanics).
The paper experiments never import this module.

KitDuelEnv already has Minecraft's hurt i-frames, attack-strength formula, sprint-jump boost,
armor/Protection, hunger, items, shield and arrows. On top of that, for the learner (bot1):

1. Sticky movement keys, like the mod's ActionPack.executeBotAction (same toggle rules as
   demo_env.DemoBot). Item actions leave the held keys alone. Actual sprint = sprint key held,
   food > 6 and no item in use (KitActionExecutor's ActionPack.setSprintAllowed).
2. Minecraft ground movement (friction 0.546, 5x push on the ground), and the learner's own push
   and sprint-jump boost are added after any hit in the same tick (demo_env items 2 and 9).
3. Aim always locked on the opponent and no turning actions: the learner has IDLE .. JUMP, plus
   the 7 item actions in the axe kit (LEARNER_ACTIONS).
4. Health inputs hidden (always 1.0); the export folds them into the first layer.
5. The demo rewards: jump costs (refunded on a crit or a jump reset), wasted-swing cost, retreat
   and stalling costs, chase reward (demo_env items 5 and 6). Damage reward is scaled so one sword
   hit is worth about the same as in the demo bot, despite the real armor.

Game mechanics added for both fighters (v2, to match a default survival world):

6. Hunger as in MC FoodData.tick with natural regeneration ON, Normal difficulty: healing costs
   6 exhaustion per HP, so saturation and food really drain during a fight.
7. Shield stun: a blocked hit (melee or arrow) puts the defender in hurt i-frames with last damage
   0, so a follow-up hit in the next 10 ticks deals full damage with no knockback.
8. Attribute swapping: selecting an item and swinging in the same tick (branching controls,
   item 11). MC applies the held item's attributes (damage, attack speed) once per tick, so the
   hit uses the OLD item's damage and charge but the NEW item's ability (an axe disables a shield).
9. Random start per fight: arrows 0-16 (kits with arrows), food 16-20, saturation 0-5.
10. Shield shaping (learner only, kits with a shield): reward for disabling the opponent's shield,
    small cost for every tick the shield is not in the offhand. (No reward for blocking itself:
    a blocked hit already avoids the damage penalty, and a block reward taught the bot to stand
    in front of attacks with the shield up.)
11. Branching controls (branching=True, used with branch_dqn.BranchDQNAgent): instead of one
    action per tick, the learner picks one option in each group of BRANCHES[kit] every tick --
    item (hold sword/axe/bow/crossbow), movement key, jump, click (attack, start / stop using) --
    and they run in that order, like a player's hotbar key, WASD, space and mouse in one tick.
    Option 0 of every group is "do nothing". Item + attack in one tick is the attribute swap of
    item 8. There is no swap-hands option, so the shield always stays in the offhand.
12. Weak swings: a swing before full charge also costs WEAK_SWING_W x the charge it throws away,
    so the bot waits for the slow axe (20 ticks) as well as the sword (12.5 ticks).
13. Ranged aim lead (br7): while the learner holds a bow or crossbow, the aim lock leads the
    opponent (its last-tick movement x arrow flight time) and aims above it for arrow drop, like
    ActionPack.lookAtLeading in the mod. RangedGuide plays complete shots in guided training
    episodes; HOLD_EXPLORE keeps a randomly started use held long enough to finish a draw/reload.
14. Ranged specialist mode (RangedDuelEnv, train_ranged.py): the learner has only the ranged
    kit (bow, crossbow, 6 arrows, diamond armor) and fights the axe kit (with a shield) from
    8-30 blocks. The fight is the ranged phase only: it ends when the opponent is within NEAR
    blocks (melee takes over), when the learner is out of ammo, or on a death. An arrow that a
    raised shield stops deals 0 damage, uses up one of the 6 arrows and costs BLOCKED_ARROW_COST.
    ArrowShieldOpponent raises its shield like a human when the learner draws a bow or holds a
    loaded crossbow, so shooting into a shield is a real, frequent mistake the bot can learn from.

The scripted opponents keep kit_env's per-tick rules (with the ground push scaling).
"""
import math
import random

import numpy as np
import torch

import kits as K
from demo_env import (DemoBot, GROUND_FRICTION, GROUND_PUSH_SCALE, WASTED_SWING_COST,
                      EXHAUSTION_COST, WASTED_JUMP_COST, CHASE_MIN_COS, COMBO_ESCAPE_TICKS,
                      RETREAT_W, STALL_DIST, STALL_COST, CHASE_W, DEMO_OBS_DIM, DEMO_NUM_ACTIONS,
                      HEALTH_OBS as DEMO_HEALTH_OBS)
from dqn import DQNAgent
from environment import (DuelEnv, _ray_hits, H_FRICTION, GRAVITY, V_DRAG, WALK_IMPULSE, SPRINT_MULTIPLIER,
                         JUMP_VELOCITY, IDLE, ATTACK, JUMP, MAX_HEALTH, GOOD_SWING_W,
                         BASE_KNOCKBACK, SPRINT_KNOCKBACK, FORWARD, SPRINT_FORWARD, LOOK_AT_TARGET,
                         REACH, PLAYER_HEIGHT, EYE_HEIGHT)
from kit_opponents import KitFSM
from kit_env import (KitDuelEnv, KitBot, KIT_OBS_NAMES, KIT_ACTION_NAMES, SPRINT_JUMP_BOOST,
                     SPRINT_HIT_SLOW, HOLD_SWORD, HOLD_AXE, HOLD_BOW, HOLD_CROSSBOW, SWAP_HANDS,
                     USE_START, USE_STOP, HOLD_ITEM, _MOVES, _clip)

KEY_NAMES = ["key_fwd", "key_back", "key_left", "key_right", "key_sprint"]
DEMO_KIT_OBS_NAMES = list(KIT_OBS_NAMES) + KEY_NAMES
DEMO_KIT_OBS_DIM = len(DEMO_KIT_OBS_NAMES)
HEALTH_OBS = [KIT_OBS_NAMES.index("self_health"), KIT_OBS_NAMES.index("opp_health")]

DEMO_KIT_ACTION_NAMES = list(KIT_ACTION_NAMES)     # Java KitAction has the same names

# Learner action index -> kit action. The sword kit has no use for the item actions.
LEARNER_ACTIONS = {
    "sword": list(range(JUMP + 1)),
    "axe": list(range(JUMP + 1)) + list(range(HOLD_SWORD, USE_STOP + 1)),
    "ranged": list(range(JUMP + 1)) + [HOLD_BOW, HOLD_CROSSBOW, USE_START, USE_STOP],
}

# Branching controls (item 11): (group, kit actions), in the order they run each tick.
# Option 0 of every group is IDLE = do nothing. No SWAP_HANDS: the shield stays in the offhand.
BRANCHES = {
    "sword": [("move", [IDLE, *_MOVES]), ("jump", [IDLE, JUMP]), ("click", [IDLE, ATTACK])],
    "axe": [("item", [IDLE, HOLD_SWORD, HOLD_AXE, HOLD_BOW, HOLD_CROSSBOW]),
            ("move", [IDLE, *_MOVES]), ("jump", [IDLE, JUMP]),
            ("click", [IDLE, ATTACK, USE_START, USE_STOP])],
    "ranged": [("item", [IDLE, HOLD_BOW, HOLD_CROSSBOW]),
               ("move", [IDLE, *_MOVES]), ("jump", [IDLE, JUMP]),
               ("click", [IDLE, USE_START, USE_STOP])],
}
BRANCH_ORDER = ("item", "move", "jump", "click")
# Random exploration picks "do nothing" this often per group, so random play does not switch
# items or toggle keys on almost every tick (a bow needs 20 ticks of drawing).
EXPLORE_NOOP = {"item": 0.8, "move": 0.5, "jump": 0.8, "click": 0.5}

# MC FoodData.tick, natural regeneration on, Normal difficulty.
REGEN_FAST_TICKS = 10           # food 20 and saturation > 0: heal min(sat, 6) / 6 HP
REGEN_SLOW_TICKS = 80           # food >= 18: heal 1 HP
REGEN_SLOW_MIN_FOOD = 18
REGEN_EXHAUSTION = 6.0          # exhaustion per HP healed
MAX_EXHAUSTION = 40.0
STARVE_MIN_HEALTH = 1.0         # Normal: starving stops at half a heart

# Random start per fight.
MAX_START_ARROWS = 16           # the arrow input saturates at 16
START_FOOD_RANGE = (16, 20)
MAX_START_SATURATION = 5.0

# Shield shaping (learner only).
SHIELD_BREAK_REWARD = 1.0       # disabling the opponent's shield (was 3.0 up to br4ft: the bot
                                # then took the break even when it gave up a free axe crit)
OFFHAND_COST = 0.02             # per tick with something other than the shield in the offhand

# Ranged and shield-bait shaping (learner only, br6).
RANGED_HIT_REWARD = 1.0         # learner's arrow damages the opponent (on top of the damage reward;
                                # 2.0 in br6 made one arrow worth more than one melee hit)
BAIT_HIT_REWARD = 2.0           # full-charge hit within BAIT_WINDOW ticks after the opponent axed
BAIT_WINDOW = 20                # the learner's raised shield (the bait worked)

WEAK_SWING_W = 1.0              # x charge thrown away by a swing before full charge (item 12)

# One full sword hit ~= 5 reward in both kits, like demo_env. Sword kit: Prot armor, ~0.83 HP per hit.
# Axe kit: unenchanted armor, ~1.9 HP per hit.
DEMO_KIT_DMG_W = {"sword": 6.0, "axe": 2.6, "ranged": 2.6}

# Ranged specialist mode (item 14).
BLOCKED_ARROW_COST = 2.0        # learner's arrow stopped by a raised shield (~1/3 of a full-bow hit)
RANGED_NEAR = 4.0               # the ranged phase ends when the opponent is this close
RANGED_START = (8.0, 30.0)      # start distance range
UNUSED_ARROW_COST = 1.0         # per arrow (or loaded crossbow) left when the ranged phase ends at
                                # `near` or on time (r1: bot walked in with arrows to spare); half
                                # BLOCKED_ARROW_COST, so holding a shot is still better than wasting it


def num_actions(kit):
    return len(LEARNER_ACTIONS[kit])


def branch_sizes(kit):
    return [len(acts) for _, acts in BRANCHES[kit]]


def branch_noop(kit):
    return [EXPLORE_NOOP[name] for name, _ in BRANCHES[kit]]


def _opt(kit, group, action):
    """(branch index, option index) of a kit action in BRANCHES[kit]."""
    for b, (name, acts) in enumerate(BRANCHES[kit]):
        if name == group:
            return b, acts.index(action)
    raise KeyError(group)


def hold_explore(kit):
    """branch_dqn hold-explore spec: a RANDOMLY chosen use_start is kept held for 15-30 ticks (item
    branch frozen so nothing cancels it), then released -- enough for a full bow draw (20) or a
    crossbow reload (25). Only exploration does this; the greedy policy is never overridden."""
    if kit not in ("axe", "ranged"):
        return None
    click, start = _opt(kit, "click", USE_START)
    return {"branch": click, "start": start, "stop": _opt(kit, "click", USE_STOP)[1],
            "freeze": (_opt(kit, "item", HOLD_BOW)[0],),
            "prob": 0.5 if kit == "ranged" else 0.3, "ticks": (15, 30)}


class DemoKitBot(KitBot):
    __slots__ = ("hurt_at", "jump_at", "push_x", "push_z", "mvx", "mvz",
                 "k_fwd", "k_back", "k_left", "k_right", "k_sprint", "attr_item", "pending_heal")

    toggle = DemoBot.toggle

    def reset_kit(self, kit):
        super().reset_kit(kit)
        self.attr_item = self.main_item()    # item whose attributes (damage, speed) apply
        self.pending_heal = 0.0

    def recharge_ticks(self):
        return K.melee_stats(self.attr_item)[1]

    def reset(self, x, z, yaw):
        super().reset(x, z, yaw)
        self.prev_x, self.prev_y, self.prev_z = self.x, self.y, self.z
        self.hurt_at = -10 ** 9
        self.jump_at = -10 ** 9
        self.push_x = self.push_z = 0.0
        self.mvx = self.mvz = 0.0             # last tick's movement (for the ranged aim lead)
        self.k_fwd = self.k_back = self.k_left = self.k_right = self.k_sprint = False


class DemoKitDuelEnv(KitDuelEnv):
    def __init__(self, kit="sword", max_steps=None, seed=0, sticky_bot2=False, branching=False,
                 xbow_preload=0.0):
        # sticky_bot2: bot2 also moves like a mod brain (sticky keys, aim lock), to test against
        # another trained bot. Default: the scripted opponents' per-tick rules.
        # branching: the learner's action is a tuple with one option index per BRANCHES group.
        # xbow_preload: chance per fighter that its crossbow is already loaded at the start
        # (players load it before the fight).
        self.sticky_bot2 = sticky_bot2
        self.xbow_preload = xbow_preload
        self.kit_name = kit
        self.actions = LEARNER_ACTIONS[kit]
        self.branches = BRANCHES[kit] if branching else None
        self._action_cost = 0.0
        self._jump_refund = 0.0
        self._bonus = 0.0
        super().__init__(kit=kit, max_steps=max_steps, seed=seed, time_penalty=0.0,
                         miss_penalty=0.0, dmg_w=DEMO_KIT_DMG_W[kit])

    def reset(self):
        if not isinstance(self.bot1, DemoKitBot):
            self.bot1, self.bot2 = DemoKitBot(), DemoKitBot()
        self._action_cost = 0.0
        self._jump_refund = 0.0
        self._bonus = 0.0
        self._baited_at = -10 ** 9
        super().reset()
        for b in (self.bot1, self.bot2):
            if self.kit.arrows > 0:
                b.arrows = int(self.rng.integers(0, MAX_START_ARROWS + 1))
            b.food = int(self.rng.integers(START_FOOD_RANGE[0], START_FOOD_RANGE[1] + 1))
            b.saturation = float(self.rng.uniform(0.0, MAX_START_SATURATION))
            if self.xbow_preload > 0 and b.has_item(K.CROSSBOW):
                b.xbow_loaded = bool(self.rng.random() < self.xbow_preload)
        return self._observe(self.bot1, self.bot2), self._observe(self.bot2, self.bot1)

    def step_against(self, a1, opponent):
        for b in (self.bot1, self.bot2):       # last tick's natural regen, kept out of the
            if b.pending_heal:                 # damage reward
                b.health = min(MAX_HEALTH, b.health + b.pending_heal)
                b.pending_heal = 0.0
        a = self.decode(a1)
        bonus = 0.0

        obs, r, done, info = super().step_against(a, opponent)
        if self.kit.offhand == K.SHIELD and self.bot1.offhand != K.SHIELD:
            bonus -= OFFHAND_COST
        bonus += self._bonus
        self._bonus = 0.0
        return obs, r + bonus - self._extra_cost(), done, info

    # ------------------------------------------------------------- actions
    def decode(self, a1):
        """Learner action index -> kit action; with branching, a tuple of option indices ->
        (item, move, jump, click) kit actions."""
        if self.branches is None:
            return self.actions[a1]
        chosen = {name: acts[i] for (name, acts), i in zip(self.branches, a1)}
        return tuple(chosen.get(name, IDLE) for name in BRANCH_ORDER)

    def _apply_action(self, bot, opp, a):
        if bot is not self.bot1 and self.sticky_bot2:
            saved = self._action_cost, self._jump_refund
            self._sticky_action(bot, opp, a)
            self._action_cost, self._jump_refund = saved   # costs are for the learner only
            return
        if bot is not self.bot1:
            vx0, vz0 = bot.vx, bot.vz
            super()._apply_action(bot, opp, a)
            if a in _MOVES and bot.ground_start:
                bot.vx = vx0 + (bot.vx - vx0) * GROUND_PUSH_SCALE
                bot.vz = vz0 + (bot.vz - vz0) * GROUND_PUSH_SCALE
            return
        self._sticky_action(bot, opp, a)

    def _sticky_action(self, bot, opp, a):
        # Mod order: executeBotAction (toggle a key / attack / jump / item), then
        # ActionPack.apply() (aim-lock, sprint flag, held keys -> movement input).
        bot.aim_lock = True
        if bot.ground_start:
            self._jump_refund = 0.0           # landed: the last jump's crit chance is over
        was_sprinting = bot.sprinting         # the flag the mod applied last tick
        if isinstance(a, tuple):
            self._multi_action(bot, opp, a, was_sprinting)
        else:
            self._key_action(bot, opp, a, was_sprinting)
        self._snap_aim(bot, opp)
        self._held_keys(bot)

    def _multi_action(self, bot, opp, a, was_sprinting):
        """Branching controls: item, then movement key, then jump, then click, in one tick."""
        item, move, jump, click = a
        old, ticker = bot.main_item(), bot.attack_ticker
        if item in HOLD_ITEM:
            self._hold(bot, HOLD_ITEM[item])  # stops a main-hand use; no-op if not in the hotbar
        elif item == SWAP_HANDS:
            bot.hotbar[bot.selected], bot.offhand = bot.offhand, old
            if bot.use_hand:
                self._stop_use(bot)           # MC: swapping hands always stops using
        changed = bot.main_item() != old
        if changed:
            bot.attack_ticker = ticker        # MC resets the charge next tick (attribute swap)
        for sub in (move, jump):
            if sub != IDLE:
                self._key_action(bot, opp, sub, was_sprinting)
        if click == ATTACK and bot is self.bot1 and not bot.use_hand \
                and bot.strength_scale() > 0.9 and _ray_hits(bot, opp):
            self._bonus += GOOD_SWING_W       # same good-swing shaping as ATTACK
        if click != IDLE:
            self._key_action(bot, opp, click, was_sprinting)
        if changed:
            self._reset_ticker(bot)

    def _key_action(self, bot, opp, a, was_sprinting):
        """One action: toggle a key / attack / jump / item. Held keys move the bot afterwards."""
        if a == ATTACK and (bot.use_hand or bot.strength_scale() <= 0.9
                            or not _ray_hits(bot, opp)):
            self._action_cost += WASTED_SWING_COST
        if a == ATTACK and not bot.use_hand and bot.strength_scale() <= 0.9:
            self._action_cost += WEAK_SWING_W * (1.0 - bot.strength_scale())
        if a in _MOVES:
            bot.toggle(a)
        elif a == JUMP:
            if bot.ground_start:
                yaw = math.radians(bot.yaw)
                bot.jump_at = self.steps
                bot.exhaustion += K.EX_SPRINT_JUMP if was_sprinting else K.EX_JUMP
                self._action_cost += EXHAUSTION_COST * (
                    K.EX_SPRINT_JUMP if was_sprinting else K.EX_JUMP)
                if was_sprinting:
                    bot.push_x += math.cos(yaw) * SPRINT_JUMP_BOOST
                    bot.push_z += math.sin(yaw) * SPRINT_JUMP_BOOST
                bot.vy = JUMP_VELOCITY
                bot.on_ground = False
                dx, dz = opp.x - bot.x, opp.z - bot.z
                d = math.hypot(dx, dz) or 1e-6
                facing = (math.cos(yaw) * dx + math.sin(yaw) * dz) / d
                if not (was_sprinting and d > STALL_DIST and facing > CHASE_MIN_COS):
                    self._action_cost += WASTED_JUMP_COST
                    self._jump_refund = WASTED_JUMP_COST
        else:
            super()._apply_action(bot, opp, a)   # IDLE / ATTACK / item actions

    def _held_keys(self, bot):
        """ActionPack.apply(): sprint flag and movement push from the held keys."""
        using = bot.use_hand != 0
        bot.sprinting = bot.k_sprint and bot.can_sprint() and not using
        fwd = bot.k_fwd - bot.k_back
        side = bot.k_right - bot.k_left
        if fwd or side:
            n = math.hypot(fwd, side)
            if n > 1.0:                       # MC normalizes diagonal input
                fwd, side = fwd / n, side / n
            push = WALK_IMPULSE * (SPRINT_MULTIPLIER if bot.sprinting else 1.0)
            if using:
                push *= K.USE_ITEM_SPEED_MULT
            if bot.ground_start:
                push *= GROUND_PUSH_SCALE
            yaw = math.radians(bot.yaw)
            bot.push_x += push * (fwd * math.cos(yaw) - side * math.sin(yaw))
            bot.push_z += push * (fwd * math.sin(yaw) + side * math.cos(yaw))

    # ------------------------------------------------------------- combat hooks
    def _perform_attack(self, att, dfn):
        """kit_env's attack, but damage and charge come from att.attr_item (attribute swapping)
        and a blocked hit stuns the defender."""
        base, _ = K.melee_stats(att.attr_item)
        scale = att.strength_scale()
        full = scale > 0.9
        crit = full and att.fall_dist > 0.0 and not att.on_ground and not att.sprinting
        att.attack_ticker = 0
        att.charge = 0.0
        if not _ray_hits(att, dfn):
            return
        att.exhaustion += K.EX_ATTACK
        dmg = base * (0.2 + 0.8 * scale * scale)
        if crit:
            dmg *= 1.5
        dx, dz = dfn.x - att.x, dfn.z - att.z
        d = math.hypot(dx, dz) or 1e-6
        nx, nz = dx / d, dz / d
        if dfn.blocking() and self._faces(dfn, att.x, att.z):
            if att.main_item() == K.AXE:          # the item in hand now, not attr_item
                dfn.shield_cd = K.SHIELD_DISABLE_TICKS
                self._stop_use(dfn)
                if att is self.bot1:
                    self._bonus += SHIELD_BREAK_REWARD
                else:
                    self._baited_at = self.steps
            self._stun(dfn)
            self._push(att, -nx, -nz, K.SHIELD_ATTACKER_KNOCKBACK)
            return
        sprint_hit = att.sprinting and full
        kb = BASE_KNOCKBACK + (SPRINT_KNOCKBACK if sprint_hit else 0.0)
        hp = dfn.health
        self._hurt(dfn, dmg, nx, nz, kb)
        if att is self.bot1 and full and dfn.health < hp \
                and self.steps - self._baited_at <= BAIT_WINDOW:
            self._bonus += BAIT_HIT_REWARD
            self._baited_at = -10 ** 9
        if crit and att is self.bot1 and dfn.health < hp:
            self._refund()
        if sprint_hit:
            att.vx *= SPRINT_HIT_SLOW
            att.vz *= SPRINT_HIT_SLOW
            att.sprinting = False

    def _arrow_hit(self, ar, tgt):
        if tgt.blocking() and self._faces(tgt, ar.x, ar.z):
            self._stun(tgt)
            return
        hp = tgt.health
        super()._arrow_hit(ar, tgt)
        if ar.owner is self.bot1 and tgt.health < hp:
            self._bonus += RANGED_HIT_REWARD

    def _snap_aim(self, bot, opp):
        item = bot.main_item() if bot is self.bot1 else None
        if item not in (K.BOW, K.CROSSBOW):
            return super()._snap_aim(bot, opp)
        # Same math as ActionPack.lookAtLeading (Java): lead the target by its last-tick movement
        # x the arrow's flight time (drag 0.99 per tick), aim above its middle for the drop.
        speed = K.CROSSBOW_VELOCITY if item == K.CROSSBOW else K.BOW_VELOCITY
        sy = bot.y + EYE_HEIGHT - K.ARROW_SPAWN_DROP
        tx, tz, t = opp.x, opp.z, 0.0
        for _ in range(3):
            t = _flight_ticks(math.hypot(tx - bot.x, tz - bot.z), speed)
            tx, tz = opp.x + opp.mvx * t, opp.z + opp.mvz * t
        d = math.hypot(tx - bot.x, tz - bot.z)
        dy = opp.y + PLAYER_HEIGHT / 2.0 + K.ARROW_GRAVITY * t * (t + 1.0) / 2.0 - sy
        bot.yaw = math.degrees(math.atan2(tz - bot.z, tx - bot.x))
        bot.pitch = -math.degrees(math.atan2(dy, max(d, 1e-6)))

    @staticmethod
    def _stun(dfn):
        """MC hurtServer with the blocked amount 0: outside the i-frame window it still sets
        invulnerableTime = 20 and lastHurt = 0."""
        if dfn.hurt_timer <= K.HURT_TICKS - K.HURT_IFRAME_WINDOW:
            dfn.hurt_timer = K.HURT_TICKS
            dfn.last_hurt = 0.0

    def _hurt(self, dfn, raw, nx, nz, kb):
        fresh = raw > 0.0 and not dfn.hurt_timer > K.HURT_TICKS - K.HURT_IFRAME_WINDOW
        taken = super()._hurt(dfn, raw, nx, nz, kb)
        if fresh:
            dfn.hurt_at = self.steps
            if dfn is self.bot1 and dfn.jump_at == self.steps:
                self._refund()                # jump reset: the jump was not wasted
        return taken

    def _refund(self):
        self._action_cost -= self._jump_refund
        self._jump_refund = 0.0

    # ------------------------------------------------------------- physics
    def _physics(self, b):
        b.vx += b.push_x
        b.vz += b.push_z
        b.push_x = b.push_z = 0.0
        ox, oy, oz = b.x, b.y, b.z
        fr = GROUND_FRICTION if b.ground_start else H_FRICTION
        b.x += b.vx
        b.y += b.vy
        b.z += b.vz
        b.vx *= fr
        b.vz *= fr
        if b.y <= 0.0:
            b.y = 0.0
            b.vy = 0.0
            b.on_ground = True
        else:
            b.vy = (b.vy - GRAVITY) * V_DRAG
            b.on_ground = False
        if b.on_ground:
            b.fall_dist = 0.0
        elif b.y < oy:
            b.fall_dist += oy - b.y
        b.mvx, b.mvz = b.x - ox, b.z - oz
        if b.sprinting and b.on_ground:
            b.exhaustion += K.EX_SPRINT_PER_BLOCK * math.hypot(b.x - ox, b.z - oz)

    def _timers(self, b):
        b.attr_item = b.main_item()           # MC applies the held item's attributes each tick
        b.attack_ticker += 1
        b.charge = _clip(b.attack_ticker / b.recharge_ticks(), 0.0, 1.0)
        if b.use_hand:
            b.use_ticks += 1
        if b.hurt_timer > 0:
            b.hurt_timer -= 1
        if b.shield_cd > 0:
            b.shield_cd -= 1
        self._food_tick(b)
        if not b.can_sprint():
            b.sprinting = False

    @staticmethod
    def _food_tick(b):
        """MC FoodData.tick (natural regeneration on, Normal). starve_timer is MC's tickTimer."""
        if b.exhaustion > K.EXHAUSTION_PER_FOOD:
            b.exhaustion -= K.EXHAUSTION_PER_FOOD
            if b.saturation > 0.0:
                b.saturation = max(0.0, b.saturation - 1.0)
            else:
                b.food = max(0, b.food - 1)
        hurt = 0.0 < b.health < MAX_HEALTH
        if hurt and b.saturation > 0.0 and b.food >= K.START_FOOD:
            b.starve_timer += 1
            if b.starve_timer >= REGEN_FAST_TICKS:
                f = min(b.saturation, REGEN_EXHAUSTION)
                b.pending_heal += f / REGEN_EXHAUSTION
                b.exhaustion = min(MAX_EXHAUSTION, b.exhaustion + f)
                b.starve_timer = 0
        elif hurt and b.food >= REGEN_SLOW_MIN_FOOD:
            b.starve_timer += 1
            if b.starve_timer >= REGEN_SLOW_TICKS:
                b.pending_heal += 1.0
                b.exhaustion = min(MAX_EXHAUSTION, b.exhaustion + REGEN_EXHAUSTION)
                b.starve_timer = 0
        elif b.food <= 0:
            b.starve_timer += 1
            if b.starve_timer >= K.STARVE_INTERVAL:
                if b.health > STARVE_MIN_HEALTH:
                    b.health -= 1.0
                b.starve_timer = 0
        else:
            b.starve_timer = 0

    # ------------------------------------------------------------- observation / reward
    def _observe(self, me, opp):
        obs = super()._observe(me, opp)
        obs[HEALTH_OBS] = 1.0
        keys = [me.k_fwd, me.k_back, me.k_left, me.k_right, me.k_sprint] \
            if isinstance(me, DemoKitBot) else [False] * 5
        return np.concatenate([obs, np.array(keys, dtype=np.float32)])

    def _extra_cost(self):
        me, opp = self.bot1, self.bot2
        cost = self._action_cost
        self._action_cost = 0.0
        if self.steps - me.hurt_at > COMBO_ESCAPE_TICKS:
            dx, dz = opp.x - me.x, opp.z - me.z
            d = math.hypot(dx, dz) or 1e-6
            toward = (me.vx * dx + me.vz * dz) / d
            cost += RETREAT_W * max(0.0, -toward)
            if d > STALL_DIST:
                cost -= CHASE_W * max(0.0, toward)
                if me.use_item() not in (K.BOW, K.CROSSBOW):   # drawing / loading is not stalling
                    cost += STALL_COST
        return cost


def _flight_ticks(dist, speed):
    """Ticks for an arrow to fly `dist` blocks horizontally (velocity x 0.99 every tick)."""
    x = dist * (1.0 - K.ARROW_DRAG) / speed
    return math.log(1.0 - x) / math.log(K.ARROW_DRAG) if x < 0.9 else dist / speed * 2.0


class RangedGuide:
    """Scripted complete shots for guided training episodes (train_dqn --ranged-guide). While
    the opponent is far it takes over the learner's item and click branches: bow = draw to full
    power and loose; crossbow = fire if loaded, else reload (hold 25 ticks, release) and fire.
    Movement and jumps stay the learner's. The changed action is what is stored in the replay
    buffer, so the learner sees what finished shots are worth (they almost never happen by
    random exploration). One weapon per episode, so both get shown."""
    FAR = 8.0          # start shooting at this distance or more
    NEAR = 4.0         # keep going until the opponent is this close

    def __init__(self, kit="axe", seed=0):
        self.rng = random.Random(seed)
        self.item_b, self.i_bow = _opt(kit, "item", HOLD_BOW)
        self.i_xbow = _opt(kit, "item", HOLD_CROSSBOW)[1]
        self.i_melee = {K.SWORD: _opt(kit, "item", HOLD_SWORD)[1],
                        K.AXE: _opt(kit, "item", HOLD_AXE)[1]}
        self.click_b, self.c_start = _opt(kit, "click", USE_START)
        self.c_stop = _opt(kit, "click", USE_STOP)[1]
        self.reset()

    def reset(self):
        self.weapon = self.rng.choice((K.BOW, K.CROSSBOW))
        self.on = False
        self.melee = self.i_melee[K.AXE]

    def act(self, a, env):
        me, op = env.bot1, env.bot2
        out = list(a)
        main = me.main_item()
        if main in self.i_melee:
            self.melee = self.i_melee[main]
        d = math.hypot(op.x - me.x, op.z - me.z)
        far = d >= self.FAR or (self.on and d >= self.NEAR)
        ammo = me.arrows > 0 or (self.weapon == K.CROSSBOW and me.xbow_loaded)
        if not (far and ammo):
            if self.on:                       # hand back: stop the ranged use, pull the melee item
                self.on = False
                out[self.item_b] = self.melee
                if me.use_held or me.use_hand:
                    out[self.click_b] = self.c_stop
            return tuple(out)
        self.on = True
        out[self.item_b] = 0
        using = me.use_item() if me.use_hand else None
        if me.use_hand == 2:                  # shield raised from the offhand: lower it first
            click = self.c_stop
        elif using == K.BOW:
            click = self.c_stop if me.use_ticks >= K.BOW_FULL_DRAW else 0
        elif using == K.CROSSBOW:
            click = self.c_stop if me.use_ticks >= K.CROSSBOW_LOAD_TICKS else 0
        elif me.use_held:                     # right-click still held (e.g. just fired): reset
            click = self.c_stop
        else:
            if main != self.weapon:
                out[self.item_b] = self.i_xbow if self.weapon == K.CROSSBOW else self.i_bow
            click = self.c_start
        out[self.click_b] = click
        return tuple(out)


class DemoPolicyOpponent:
    """The trained demo bot (the mod's `neural` brain: 18 inputs, 8 actions) as bot2, with a
    little action noise so repeated fights differ. Needs env.sticky_bot2 = True (it plays with
    the mod's sticky keys and aim lock, like in game)."""

    def __init__(self, path, seed=0, noise=0.03):
        self.agent = DQNAgent(DEMO_OBS_DIM, DEMO_NUM_ACTIONS, device=torch.device("cpu"))
        self.agent.load(path)
        self.n_actions = DEMO_NUM_ACTIONS
        self.rng = random.Random(seed)
        self.noise = noise

    def reset(self):
        pass

    def act(self, env, me, opp):
        if self.rng.random() < self.noise:
            return self.rng.randrange(self.n_actions)
        o = DuelEnv._observe(env, me, opp)          # the 13 legacy inputs
        o[list(DEMO_HEALTH_OBS)] = 1.0
        keys = [me.k_fwd, me.k_back, me.k_left, me.k_right, me.k_sprint]
        return self.agent.act(np.concatenate([o, np.array(keys, dtype=np.float32)]), greedy=True)


class ShieldWallOpponent(KitFSM):
    """A human-style shield player (demo only). KitFSM raises its shield for ~6 ticks at a time,
    and a shield only blocks after 5 ticks, so the scripted opponents almost never block. This one
    keeps the shield up whenever the learner is within `wall_range` blocks (4-10, new each fight),
    walks in behind it, and lowers it only to swing a full-charge hit that will land, after waiting
    `patience` ticks (0-30, new each fight), then raises it again. Otherwise (shield disabled, far
    away) it plays like KitFSM.champion."""

    def __init__(self, seed=0):
        base = KitFSM.champion(seed=seed).params
        super().__init__(name="shield_wall", seed=seed, **{**base, "ranged_prob": 0.0})
        self.wall_range = 6.0
        self.patience = 0
        self._ready = 0

    def reset(self):
        super().reset()
        self.wall_range = self.rng.uniform(4.0, 10.0)
        self.patience = self.rng.randint(0, 30)
        self._ready = 0

    def act(self, env, me, opp):
        dist = math.hypot(opp.x - me.x, opp.z - me.z)
        hit_ready = me.charge >= 1.0 and _ray_hits(me, opp)
        self._ready = self._ready + 1 if hit_ready else 0
        want_up = (me.offhand == K.SHIELD and me.shield_cd == 0 and dist <= self.wall_range
                   and self._ready <= self.patience)
        if me.use_item() == K.SHIELD:
            if not want_up:
                return USE_STOP
            if env._aim_error(me, opp) > self.params["aim_tol"]:
                return LOOK_AT_TARGET
            return FORWARD if dist > REACH - 0.5 else IDLE
        if want_up and me.use_item() == K.EMPTY:
            return USE_START
        return super().act(env, me, opp)


class AxeCritOpponent(KitFSM):
    """The human axe-and-shield style (demo only): always holds the axe, keeps the shield up
    while recharging, axes the learner's raised shield (after a `react` delay, 0-6 ticks per
    fight), and lands full-charge hits -- jump crits with chance `crit_prob` (0.5-1.0 per fight)
    -- lowering the shield only for the hit. Like a careful human it only attacks when the learner
    cannot hit back at once (its charge below `punish_below`, 0.6-0.95, or its shield disabled), or
    after `patience` ticks (30-100) of standing off. So waiting it out does not work: a raised
    shield gets disabled, a charged learner just gets blocked, a lowered shield gets crit. Far
    away it plays like KitFSM.champion with the axe."""

    def __init__(self, seed=0):
        base = KitFSM.champion(seed=seed).params
        super().__init__(name="axe_crit", seed=seed,
                         **{**base, "ranged_prob": 0.0, "prefer_axe": True})
        self.react = 2
        self.crit_prob = 0.8
        self._crit = True
        self._seen = 0
        self.punish_below = 0.8
        self.patience = 60
        self._wait = 0

    def reset(self):
        super().reset()
        self.react = self.rng.randint(0, 6)
        self.crit_prob = self.rng.uniform(0.5, 1.0)
        self._crit = self.rng.random() < self.crit_prob
        self._seen = 0
        self.punish_below = self.rng.uniform(0.6, 0.95)
        self.patience = self.rng.randint(30, 100)
        self._wait = 0

    def act(self, env, me, opp):
        dist = math.hypot(opp.x - me.x, opp.z - me.z)
        if dist > REACH + 4.0 or me.use_item() not in (K.EMPTY, K.SHIELD):
            return super().act(env, me, opp)
        if me.main_item() != K.AXE and K.AXE in me.hotbar:
            return HOLD_AXE                           # only stops a main-hand use
        shield_up = me.use_item() == K.SHIELD
        if env._aim_error(me, opp) > self.params["aim_tol"]:
            return LOOK_AT_TARGET
        in_reach = _ray_hits(me, opp)
        opp_blocks = opp.blocking() and env._faces(opp, me.x, me.z)

        # 1. axe a raised shield (any charge disables it)
        self._seen = self._seen + 1 if (opp_blocks and in_reach) else 0
        if self._seen > self.react:
            return USE_STOP if shield_up else self._swing()
        if opp_blocks:
            return USE_START if not shield_up and me.shield_cd == 0 else \
                (FORWARD if dist > REACH - 0.5 else IDLE)

        # 2. full-charge hit, as a jump crit or on the ground -- only when it is safe
        full = me.strength_scale() > 0.9
        soon = (me.attack_ticker + 7.5) / me.recharge_ticks() >= 1.0
        safe = opp.strength_scale() < self.punish_below or opp.shield_cd > 0 or opp.use_hand \
            or self._wait > self.patience
        if soon and me.on_ground and dist <= REACH + 0.5 and not safe:
            self._wait += 1
            if not shield_up and me.offhand == K.SHIELD and me.shield_cd == 0:
                return USE_START
            return FORWARD if dist > REACH - 0.5 else IDLE
        if not me.on_ground:
            if full and me.vy < 0.0 and in_reach:
                return USE_STOP if shield_up else self._swing()
            if shield_up and full and me.vy < 0.15 and dist <= REACH + 0.5:
                return USE_STOP                       # lower at the top, hit on the way down
        else:
            if self._crit and soon and dist <= REACH + 0.5:
                return JUMP
            if not self._crit and full and in_reach:
                return USE_STOP if shield_up else self._swing()

        # 3. otherwise shield up and close in
        if not shield_up and me.offhand == K.SHIELD and me.shield_cd == 0 \
                and not (full and in_reach):
            return USE_START
        return FORWARD if dist > REACH - 0.5 else IDLE

    def _swing(self):
        self._crit = self.rng.random() < self.crit_prob   # style of the next hit
        self._wait = 0
        return ATTACK


class BaitOpponent(AxeCritOpponent):
    """The shield bait (demo only): AxeCritOpponent that holds its shield up while fully charged
    so the learner axes it, then punishes at once. When its shield gets disabled and its own
    charge is full, it sprints in and jump-crits (jumping when within REACH + `lunge`, 0.5-2.0
    blocks per fight) while the learner is still recharging from the axe hit. Faster reactions
    (0-3 ticks) and more crits (0.8-1.0) than AxeCritOpponent."""

    def __init__(self, seed=0):
        super().__init__(seed=seed)
        self.name = "bait"
        self.lunge = 1.0

    def reset(self):
        super().reset()
        self.react = self.rng.randint(0, 3)
        self.crit_prob = self.rng.uniform(0.8, 1.0)
        self._crit = self.rng.random() < self.crit_prob
        self.lunge = self.rng.uniform(0.5, 2.0)

    def act(self, env, me, opp):
        dist = math.hypot(opp.x - me.x, opp.z - me.z)
        if (me.shield_cd > 0 and me.strength_scale() > 0.9 and dist <= REACH + 6.0
                and me.use_item() == K.EMPTY and me.main_item() == K.AXE):
            if env._aim_error(me, opp) > self.params["aim_tol"]:
                return LOOK_AT_TARGET
            if not me.on_ground:
                if me.vy < 0.0 and _ray_hits(me, opp):
                    return self._swing()
                return FORWARD                        # no sprint in the air: the hit can crit
            if dist <= REACH + self.lunge:
                return JUMP
            return SPRINT_FORWARD
        return super().act(env, me, opp)


class KiterOpponent(KitFSM):
    """Opponents that make bow and crossbow worth using (demo only). Each fight is one of:
      archer : keeps `keep` blocks away (8-14 per fight), turning and sprinting off when the
               learner gets closer than 0.6 x keep, and shoots crossbow / bow from range (6-16
               arrows). Out of arrows, or caught in reach, it fights like KitFSM.champion.
      healer : fights like KitFSM.champion, but below `run_below` HP (6-12) it sprints away to
               regenerate while it can (food 18+), until it is back to `resume` HP (16-20).
    A melee-only learner cannot catch a runner at the same speed; a shot can. A run lasts at most
    `run_max` ticks (archer 60-120, healer 200), then it turns to fight for at least `RUN_REST`
    ticks, so a chase never stalls the fight."""
    MODES = ("archer", "healer")
    RUN_REST = 60

    def __init__(self, seed=0):
        base = KitFSM.champion(seed=seed).params
        super().__init__(name="kiter", seed=seed, **{**base, "ranged_prob": 1.0})
        self.mode = "archer"
        self.keep = 10.0
        self.run_below = 8.0
        self.resume = 18.0
        self._armed = False
        self._running = False
        self.run_max = 60
        self._run_t = 0
        self._rest = 0

    def reset(self):
        super().reset()
        self.mode = self.rng.choice(self.MODES)
        self.keep = self.rng.uniform(8.0, 14.0)
        self.params["ranged_range"] = 0.6 * self.keep if self.mode == "archer" else 8.0
        self.params["ranged_prob"] = 1.0 if self.mode == "archer" else 0.3
        self.run_below = self.rng.uniform(6.0, 12.0)
        self.resume = self.rng.uniform(16.0, 20.0)
        self.run_max = self.rng.randint(60, 120) if self.mode == "archer" else 200
        self._armed = False
        self._running = False
        self._run_t = 0
        self._rest = 0

    def act(self, env, me, opp):
        if not self._armed:
            self._armed = True
            if self.mode == "archer" and me.arrows < 6:
                me.arrows = self.rng.randint(6, 16)
        dist = math.hypot(opp.x - me.x, opp.z - me.z)
        if self.mode == "archer":
            drawing = me.use_item() in (K.BOW, K.CROSSBOW)
            has_ammo = me.arrows > 0 or me.xbow_loaded
            run = has_ammo and not drawing and REACH + 0.5 < dist < 0.6 * self.keep
        else:
            can_heal = me.food >= REGEN_SLOW_MIN_FOOD
            if not self._running and me.health < self.run_below and can_heal:
                self._running = True
            elif self._running and (me.health >= self.resume or not can_heal):
                self._running = False
            run = self._running and dist > REACH - 0.5
        if self._rest > 0:
            self._rest -= 1
            run = False
        if run:
            self._run_t += 1
            if self._run_t > self.run_max:
                self._run_t = 0
                self._rest = self.RUN_REST
                run = False
        else:
            self._run_t = 0
        if not run:
            return super().act(env, me, opp)
        if me.use_hand:
            return USE_STOP
        me.aim_lock = False                           # turn away (a mouse flick) and sprint off
        me.yaw = math.degrees(math.atan2(me.z - opp.z, me.x - opp.x))
        if me.ground_start and me.sprinting:
            return JUMP                               # sprint-jumps are faster
        return SPRINT_FORWARD


class MixedKitOpponent:
    """Each fight, one of AxeCritOpponent / BaitOpponent / KiterOpponent (weights `weights`)."""
    KINDS = (AxeCritOpponent, BaitOpponent, KiterOpponent)

    def __init__(self, seed=0, weights=(0.25, 0.35, 0.4)):
        self.opponents = [cls(seed=seed + i) for i, cls in enumerate(self.KINDS)]
        self.weights = weights
        self.rng = random.Random(seed)
        self.cur = self.opponents[0]

    def reset(self):
        self.cur = self.rng.choices(self.opponents, self.weights)[0]
        self.cur.reset()

    def act(self, env, me, opp):
        return self.cur.act(env, me, opp)


class RangedDuelEnv(DemoKitDuelEnv):
    """Ranged specialist mode (item 14). Learner (bot1): the ranged kit -- bow, crossbow, 6 arrows,
    diamond armor; the crossbow starts loaded with chance `xbow_preload` (then 5 arrows are left,
    as loading used one). Opponent (bot2): `opp_kit` (default the axe kit, with a shield) and
    0-16 arrows. Both armors are unenchanted diamond, so the shared kit.damage_multiplier holds.
    Start `start` blocks apart (8-30) in a random direction, both facing random ways.

    Episode end: opponent within `near` blocks (handover to melee), learner out of ammo with no
    arrow of its own still flying, a death, or max_steps (kit: 1200).
    Reward: damage reward + RANGED_HIT_REWARD per hit (as in the axe kit), minus `blocked_cost`
    per arrow a raised shield stops, minus `unused_cost` per arrow still unshot when the phase
    ends at `near` or on time, minus jump costs. No retreat / stall / chase terms: keeping
    distance is part of good ranged play. `stats` counts shots, hits, blocked arrows and damage."""

    def __init__(self, max_steps=None, seed=0, xbow_preload=0.5, start=RANGED_START,
                 near=RANGED_NEAR, blocked_cost=BLOCKED_ARROW_COST, opp_kit="axe",
                 unused_cost=UNUSED_ARROW_COST):
        self.opp_kit = K.KITS[opp_kit]
        self.start = start
        self.near = near
        self.blocked_cost = blocked_cost
        self.unused_cost = unused_cost
        self.stats = {}
        super().__init__(kit="ranged", max_steps=max_steps, seed=seed, branching=True,
                         xbow_preload=xbow_preload)

    def reset(self):
        super().reset()                       # random food / saturation for both
        me, op = self.bot1, self.bot2
        d = self.rng.uniform(*self.start)
        ang = self.rng.uniform(0.0, 2.0 * math.pi)
        me.reset(0.0, 0.0, self.rng.uniform(-180.0, 180.0))
        op.reset(d * math.cos(ang), d * math.sin(ang), self.rng.uniform(-180.0, 180.0))
        for b, kit in ((me, self.kit), (op, self.opp_kit)):
            food, sat = b.food, b.saturation
            b.reset_kit(kit)
            b.food, b.saturation = food, sat
        me.selected = int(self.rng.integers(0, 2))        # bow or crossbow in hand
        me.attr_item = me.main_item()
        if self.rng.random() < self.xbow_preload:
            me.xbow_loaded = True
            me.arrows -= 1
        op.arrows = int(self.rng.integers(0, MAX_START_ARROWS + 1))
        op.xbow_loaded = op.has_item(K.CROSSBOW) and bool(self.rng.random() < self.xbow_preload)
        self.arrows = []
        self.stats = {"shots": 0, "hits": 0, "blocked": 0, "dealt": 0.0, "taken": 0.0,
                      "end": ""}
        self._prev_dist = self._dist()
        self._prev_aim1 = self._aim_error(me, op)
        self._prev_aim2 = self._aim_error(op, me)
        return self._observe(me, op), self._observe(op, me)

    def step_against(self, a1, opponent):
        obs, r, done, info = super().step_against(a1, opponent)
        me, op = self.bot1, self.bot2
        self.stats["dealt"] += info["dmg_dealt"]
        self.stats["taken"] += info["dmg_taken"]
        end = ""
        if me.health <= 0 or op.health <= 0:
            end = "death"
        elif math.hypot(op.x - me.x, op.z - me.z) < self.near:
            end = "near"
        elif not (me.arrows > 0 or me.xbow_loaded) and \
                not any(ar.owner is me for ar in self.arrows):
            end = "ammo"
        elif done:
            end = "time"
        if end:
            done = True
            self.stats["end"] = end
        if end in ("near", "time"):
            r -= self.unused_cost * (me.arrows + me.xbow_loaded)
        info["end"] = end
        return obs, r, done, info

    def _fire(self, b, speed, crit):
        if b is self.bot1:
            self.stats["shots"] += 1
        super()._fire(b, speed, crit)

    def _arrow_hit(self, ar, tgt):
        mine = ar.owner is self.bot1
        if mine and tgt.blocking() and self._faces(tgt, ar.x, ar.z):
            self.stats["blocked"] += 1
            self._bonus -= self.blocked_cost
        hp = tgt.health
        super()._arrow_hit(ar, tgt)
        if mine and tgt.health < hp:
            self.stats["hits"] += 1

    def _extra_cost(self):
        cost = self._action_cost              # jump costs only (no attack in the ranged kit)
        self._action_cost = 0.0
        return cost


class ArrowShieldOpponent(KitFSM):
    """Blocks arrows like a human (ranged mode). It watches the learner: a bow being drawn, or a
    loaded crossbow in hand, is a threat. After `react` ticks of threat (0-8 per fight) it raises
    its shield (switching off its own bow / crossbow first) and keeps it up, facing the learner;
    the shield blocks from 5 ticks after raising. With no threat for `drop_delay` ticks (0-15) it
    lowers it again. After holding it `patience` ticks (40-200) it gives up and charges with the
    shield down for 20-60 ticks. Modes per fight:
      rush   : walks in behind the raised shield (at 0.2x speed), sprints in when it is down.
      turtle : stands behind the raised shield, walks in when it is down.
      plain  : never reacts to bows (KitFSM.champion), shoots back with chance 0-1 per fight.
    rush / turtle shoot back with chance 0-0.5 per fight (their shield is down while drawing).
    Within REACH + 1 it fights like KitFSM.champion. So a learner that shoots into a raised shield
    wastes the arrow; one that holds the draw (or keeps the crossbow loaded) until the shield
    drops, or baits it (switch weapon, then shoot before the shield is up again), lands hits."""
    MODES = ("rush", "turtle", "plain")

    def __init__(self, seed=0, mode=None, weights=(0.4, 0.3, 0.3)):
        base = KitFSM.champion(seed=seed).params
        super().__init__(name="arrow_shield", seed=seed, **base)
        self.fixed_mode = mode
        self.weights = weights
        self.mode = mode or "rush"
        self.react = 4
        self.drop_delay = 5
        self.patience = 100
        self._threat = self._calm = self._held = self._charge = 0

    def reset(self):
        super().reset()
        self.mode = self.fixed_mode or self.rng.choices(self.MODES, self.weights)[0]
        self.react = self.rng.randint(0, 8)
        self.drop_delay = self.rng.randint(0, 15)
        self.patience = self.rng.randint(40, 200)
        self.params["ranged_prob"] = self.rng.uniform(0.0, 1.0 if self.mode == "plain" else 0.5)
        self._threat = self._calm = self._held = self._charge = 0

    def act(self, env, me, opp):
        if self.mode == "plain":
            return super().act(env, me, opp)
        threat = opp.use_item() == K.BOW or (opp.main_item() == K.CROSSBOW and opp.xbow_loaded)
        self._threat = self._threat + 1 if threat else 0
        self._calm = 0 if threat else self._calm + 1
        shield_up = me.use_item() == K.SHIELD
        if math.hypot(opp.x - me.x, opp.z - me.z) <= REACH + 1.0:
            self._held = 0
            return super().act(env, me, opp)
        if self._charge > 0:
            self._charge -= 1
            return USE_STOP if shield_up else super().act(env, me, opp)
        want = me.offhand == K.SHIELD and me.shield_cd == 0 and \
            (self._threat > self.react or (shield_up and self._calm <= self.drop_delay))
        if not want:
            self._held = 0
            return USE_STOP if shield_up else super().act(env, me, opp)
        self._held += 1
        if self._held > self.patience:
            self._held = 0
            self._charge = self.rng.randint(20, 60)
            return USE_STOP
        if me.main_item() in (K.BOW, K.CROSSBOW):
            return HOLD_SWORD                 # cancels its own draw without firing
        if not shield_up:
            return USE_START
        if env._aim_error(me, opp) > self.params["aim_tol"]:
            return LOOK_AT_TARGET
        return FORWARD if self.mode == "rush" else IDLE


if __name__ == "__main__":
    # python demo_kit_env.py <checkpoint.pt> <sword|axe> <policy_kit.json> [noscript]
    # noscript: the policy shoots by itself (train_dqfd students); the mod turns off its scripted ranged layer
    import json
    import sys

    import torch

    from dqn import QNetwork
    from kit_env import kit_spec

    ckpt, kit, out = sys.argv[1], sys.argv[2], sys.argv[3]
    state = torch.load(ckpt, map_location="cpu")
    spec = kit_spec(kit)
    spec["obs_names"] = DEMO_KIT_OBS_NAMES
    if len(sys.argv) > 4 and sys.argv[4] == "noscript":
        spec["ranged_script"] = False
    if "sizes" in state:                     # branching checkpoint (branch_dqn.py)
        from branch_dqn import BranchQNetwork
        if state["sizes"] != branch_sizes(kit):
            sys.exit(f"checkpoint branch sizes {state['sizes']} != {kit} kit {branch_sizes(kit)}")
        net = BranchQNetwork(DEMO_KIT_OBS_DIM, state["sizes"], state["hidden"])
        net.load_state_dict(state["q"])
        lin = [m for m in net.trunk if isinstance(m, torch.nn.Linear)]
        head = net.folded_head()
        spec["action_names"] = [DEMO_KIT_ACTION_NAMES[a] for _, acts in BRANCHES[kit] for a in acts]
        spec["branch_names"] = [name for name, _ in BRANCHES[kit]]
        spec["branch_sizes"] = branch_sizes(kit)
    else:
        net = QNetwork(DEMO_KIT_OBS_DIM, num_actions(kit))
        net.load_state_dict(state["q"])
        lin = [m for m in net.net if isinstance(m, torch.nn.Linear)]
        head = None
        spec["action_names"] = [DEMO_KIT_ACTION_NAMES[a] for a in LEARNER_ACTIONS[kit]]
    with torch.no_grad():                    # health inputs were always 1.0 in training
        for i in HEALTH_OBS:
            lin[0].bias += lin[0].weight[:, i]
            lin[0].weight[:, i] = 0.0
    layers = [{"w": m.weight.detach().tolist(), "b": m.bias.detach().tolist()} for m in lin]
    if head is not None:
        layers.append({"w": head[0].detach().tolist(), "b": head[1].detach().tolist()})
    n_out = len(spec["action_names"])
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"obs_dim": DEMO_KIT_OBS_DIM, "actions": n_out, "layers": layers, **spec}, f)
    print(f"Wrote {out}  (kit={kit}, obs_dim={DEMO_KIT_OBS_DIM}, outputs={n_out}"
          + (f", branches={spec['branch_names']} {spec['branch_sizes']})" if head is not None else ")"))
    print("Copy it to: RL/Bot/src/main/resources/assets/pvp_bot/policy_kit.json")
