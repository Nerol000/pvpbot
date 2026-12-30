"""Kit duel environment: the legacy DuelEnv world (same movement, reach ray, knockback) extended
with a realistic Minecraft kit -- armor + Protection, hunger, item switching, shield, axe shield-
disable, bow, crossbow and arrows. Opt-in only: nothing in environment.py / train_tabular.py /
train.py imports this module, so the tabular H1/H2 results and code paths are untouched.

Both fighters always carry the SAME kit (kits.KITS["sword"] or kits.KITS["axe"]).

Action space = the 15 legacy actions (same indices, so legacy FSM opponents still work) + 7 kit
actions. One action per tick:
    15 HOLD_SWORD  16 HOLD_AXE  17 HOLD_BOW  18 HOLD_CROSSBOW   (select that item's hotbar slot)
    19 SWAP_HANDS  (main hand <-> offhand)
    20 USE_START   (hold right-click: raise shield / draw bow / load or fire crossbow)
    21 USE_STOP    (release right-click: lower shield / loose the arrow / finish crossbow load)

Deliberate differences from the legacy env (kit env only), chosen to match what the deployed
Java bot actually does in game:
  * sprint is PER TICK: you are sprinting only on ticks you choose SPRINT_FORWARD (the Java
    executor clears movement every tick). A swing uses LAST tick's sprint state, like MC.
  * attack strength uses MC's getAttackStrengthScale: (ticker + 0.5) / recharge, full > 0.9.
  * a sprint-knockback hit slows the attacker (x0.6) and ends the sprint; a sprint-jump adds
    MC's 0.2 forward boost.
  * hurt i-frames: for 10 ticks after a hit only a BIGGER hit lands (the difference, no knockback).

Observation: KIT_OBS_NAMES (66 floats) built by encode_kit_obs(raw). The Java mod mirrors the
same function in KitObservation.java; kit_obs_parity.py writes a fixture both sides can check.
"""

import math

import numpy as np

import kits as K
from environment import (
    DuelEnv, Bot, _ray_hits, _look_vec,
    IDLE, FORWARD, SPRINT_FORWARD, BACK, STRAFE_LEFT, STRAFE_RIGHT, ATTACK, JUMP,
    LOOK_AT_TARGET,
    WALK_IMPULSE, SPRINT_MULTIPLIER, JUMP_VELOCITY, BASE_KNOCKBACK, SPRINT_KNOCKBACK,
    EYE_HEIGHT, PLAYER_WIDTH, PLAYER_HEIGHT, MAX_HEALTH,
    AIM_SHAPE_W, DIST_SHAPE_W, GOOD_SWING_W, MISS_PENALTY, TERMINAL, DMG_TAKEN_W,
)

# ------------------------------------------------------------------------------- actions
HOLD_SWORD, HOLD_AXE, HOLD_BOW, HOLD_CROSSBOW, SWAP_HANDS, USE_START, USE_STOP = range(15, 22)
KIT_NUM_ACTIONS = 22
KIT_ACTION_NAMES = [
    "idle", "forward", "sprint_forward", "back", "strafe_left", "strafe_right", "attack", "jump",
    "yaw_l", "yaw_r", "yaw_l_fine", "yaw_r_fine", "pitch_up", "pitch_down", "look_at_target",
    "hold_sword", "hold_axe", "hold_bow", "hold_crossbow", "swap_hands", "use_start", "use_stop",
]
HOLD_ITEM = {HOLD_SWORD: K.SWORD, HOLD_AXE: K.AXE, HOLD_BOW: K.BOW, HOLD_CROSSBOW: K.CROSSBOW}
_MOVES = (FORWARD, SPRINT_FORWARD, BACK, STRAFE_LEFT, STRAFE_RIGHT)

SPRINT_JUMP_BOOST = 0.2         # MC: sprint-jump adds 0.2 blocks/tick along the facing
SPRINT_HIT_SLOW = 0.6           # MC: a sprint-knockback hit multiplies the attacker's x/z velocity
ARROW_HIT_INFLATE = 0.3         # MC: arrows test the target box inflated by 0.3
ARROW_SENSE_RANGE = 30.0        # observation only reports arrows within this distance

# ------------------------------------------------------------------------------- reward
KIT_DMG_W = 3.0           # kit hits deal ~0.8 HP (vs 2.5 HP legacy) -> scale damage reward up
KIT_TIME_PENALTY = 0.002  # episodes are 4x longer (4800 ticks) -> smaller per-tick drain


# ------------------------------------------------------------------------------- observation
def _item_names(prefix):
    return [f"{prefix}_{n}" for n in K.ITEM_NAMES]


KIT_OBS_NAMES = (
    ["self_fwd_v", "self_strafe_v", "self_vy", "self_on_ground", "self_fall_dist", "self_pitch",
     "self_health", "self_food", "self_saturation", "self_can_sprint", "self_sprinting"]
    + _item_names("self_main") + _item_names("self_off")
    + ["self_charge", "self_using", "self_blocking", "self_shield_disabled", "self_bow_draw",
       "self_xbow_load", "self_xbow_loaded", "self_arrows"]
    + ["dist", "dy", "rel_yaw_sin", "rel_yaw_cos", "rel_pitch_sin", "rel_pitch_cos", "can_hit",
       "opp_facing_me", "opp_fwd_v", "opp_strafe_v"]
    + ["opp_health", "opp_sprinting", "opp_on_ground"]
    + _item_names("opp_main") + _item_names("opp_off")
    + ["opp_using", "opp_blocking", "opp_shield_disabled", "opp_bow_draw", "opp_xbow_loaded"]
    + ["arrow_incoming", "arrow_dist", "arrow_bearing_sin", "arrow_bearing_cos", "arrow_closing"]
)
KIT_OBS_DIM = len(KIT_OBS_NAMES)

# Raw world quantities the encoder needs. Yaws are radians in the atan2(z, x) frame (the sim's
# frame; Java converts MC yaw to it). Positions/velocities are blocks and blocks/tick.
RAW_KEYS = (
    "sdx", "sdy", "sdz", "look_yaw", "pitch_deg", "on_ground", "fall_dist", "health", "food",
    "saturation", "sprinting", "main", "off", "charge", "use_item", "use_ticks", "blocking",
    "shield_cd_frac", "xbow_loaded", "arrows",
    "rx", "ry", "rz", "can_hit",
    "odx", "odz", "o_look_yaw", "o_health", "o_sprinting", "o_on_ground", "o_main", "o_off",
    "o_use_item", "o_use_ticks", "o_blocking", "o_shield_cd_frac", "o_xbow_loaded",
    "has_arrow", "arx", "ary", "arz", "avx", "avy", "avz",
)


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _onehot(item):
    v = [0.0] * K.NUM_ITEMS
    v[int(item)] = 1.0
    return v


def encode_kit_obs(r):
    """Pure function raw-dict -> KIT_OBS_DIM floats. Mirrored 1:1 by KitObservation.encode()."""
    ly = r["look_yaw"]
    c, s = math.cos(ly), math.sin(ly)
    fwd = r["sdx"] * c + r["sdz"] * s
    strafe = -r["sdx"] * s + r["sdz"] * c

    rx, ry, rz = r["rx"], r["ry"], r["rz"]
    dist = math.hypot(rx, rz)
    rel_yaw = math.atan2(rz, rx) - ly
    desired_pitch = -math.degrees(math.atan2(ry, max(dist, 1e-6)))
    rel_pitch = math.radians(desired_pitch - r["pitch_deg"])
    if dist > 1e-6:
        ol = r["o_look_yaw"]
        facing = (math.cos(ol) * -rx + math.sin(ol) * -rz) / dist
    else:
        facing = 0.0
    o_fwd = r["odx"] * c + r["odz"] * s
    o_strafe = -r["odx"] * s + r["odz"] * c

    ui, ut = int(r["use_item"]), r["use_ticks"]
    bow_draw = min(1.0, ut / K.BOW_FULL_DRAW) if ui == K.BOW else 0.0
    xbow_load = min(1.0, ut / K.CROSSBOW_LOAD_TICKS) if ui == K.CROSSBOW else 0.0
    oui = int(r["o_use_item"])
    o_bow_draw = min(1.0, r["o_use_ticks"] / K.BOW_FULL_DRAW) if oui == K.BOW else 0.0

    if r["has_arrow"]:
        ax, ay, az = r["arx"], r["ary"], r["arz"]
        ad = math.sqrt(ax * ax + ay * ay + az * az)
        ab = math.atan2(az, ax) - ly
        closing = -(ax * r["avx"] + ay * r["avy"] + az * r["avz"]) / max(ad, 1e-6)
        arrow = [1.0, min(ad / ARROW_SENSE_RANGE, 1.0), math.sin(ab), math.cos(ab),
                 _clip(closing / 3.0, -1.0, 1.0)]
    else:
        arrow = [0.0, 0.0, 0.0, 0.0, 0.0]

    out = (
        [fwd, strafe, r["sdy"], float(r["on_ground"]), min(r["fall_dist"] / 4.0, 1.0),
         r["pitch_deg"] / 90.0, r["health"] / MAX_HEALTH, r["food"] / 20.0,
         r["saturation"] / 20.0, 1.0 if r["food"] >= K.SPRINT_MIN_FOOD else 0.0,
         float(r["sprinting"])]
        + _onehot(r["main"]) + _onehot(r["off"])
        + [r["charge"], 1.0 if ui != K.EMPTY else 0.0, float(r["blocking"]),
           r["shield_cd_frac"], bow_draw, xbow_load, float(r["xbow_loaded"]),
           min(r["arrows"] / 16.0, 1.0)]
        + [min(dist / 10.0, 3.0), _clip(ry, -5.0, 5.0), math.sin(rel_yaw), math.cos(rel_yaw),
           math.sin(rel_pitch), math.cos(rel_pitch), float(r["can_hit"]), facing, o_fwd, o_strafe]
        + [r["o_health"] / MAX_HEALTH, float(r["o_sprinting"]), float(r["o_on_ground"])]
        + _onehot(r["o_main"]) + _onehot(r["o_off"])
        + [1.0 if oui != K.EMPTY else 0.0, float(r["o_blocking"]), r["o_shield_cd_frac"],
           o_bow_draw, float(r["o_xbow_loaded"])]
        + arrow
    )
    return np.asarray(out, dtype=np.float32)


# ------------------------------------------------------------------------------- entities
class KitBot(Bot):
    __slots__ = ("prev_x", "prev_y", "prev_z", "hotbar", "selected", "offhand", "arrows",
                 "use_held", "use_hand", "use_ticks", "xbow_loaded", "shield_cd",
                 "food", "saturation", "exhaustion", "starve_timer", "fall_dist",
                 "hurt_timer", "last_hurt", "attack_ticker")

    def reset_kit(self, kit):
        self.prev_x, self.prev_y, self.prev_z = self.x, self.y, self.z
        self.hotbar = list(kit.hotbar)
        self.selected = 0
        self.offhand = kit.offhand
        self.arrows = kit.arrows
        self.use_held = False
        self.use_hand = 0            # 0 = not using, 1 = main hand, 2 = offhand
        self.use_ticks = 0
        self.xbow_loaded = False
        self.shield_cd = 0
        self.food = K.START_FOOD
        self.saturation = K.START_SATURATION
        self.exhaustion = 0.0
        self.starve_timer = 0
        self.fall_dist = 0.0
        self.hurt_timer = 0
        self.last_hurt = 0.0
        self.attack_ticker = 1000    # spawned long ago -> fully charged
        self.charge = 1.0

    def main_item(self):
        return self.hotbar[self.selected]

    def use_item(self):
        if self.use_hand == 1:
            return self.hotbar[self.selected]
        if self.use_hand == 2:
            return self.offhand
        return K.EMPTY

    def blocking(self):
        return self.use_item() == K.SHIELD and self.use_ticks >= K.SHIELD_BLOCK_DELAY

    def recharge_ticks(self):
        return K.melee_stats(self.hotbar[self.selected])[1]

    def strength_scale(self):
        """MC getAttackStrengthScale(0.5): what a swing THIS tick would hit with."""
        return _clip((self.attack_ticker + 0.5) / self.recharge_ticks(), 0.0, 1.0)

    def can_sprint(self):
        return self.food >= K.SPRINT_MIN_FOOD

    def has_item(self, item):
        return item in self.hotbar or self.offhand == item


class Arrow:
    __slots__ = ("x", "y", "z", "vx", "vy", "vz", "owner", "crit", "age")


def _segment_hits_box(x, y, z, dx, dy, dz, box):
    tmin, tmax = 0.0, 1.0
    for o, d, (lo, hi) in ((x, dx, box[0]), (y, dy, box[1]), (z, dz, box[2])):
        if abs(d) < 1e-9:
            if o < lo or o > hi:
                return False
        else:
            t1, t2 = (lo - o) / d, (hi - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
            if tmin > tmax:
                return False
    return True


# ------------------------------------------------------------------------------- env
class KitDuelEnv(DuelEnv):
    NUM_ACTIONS = KIT_NUM_ACTIONS
    OBS_DIM = KIT_OBS_DIM

    def __init__(self, kit="sword", max_steps=None, seed=0, time_penalty=KIT_TIME_PENALTY,
                 miss_penalty=MISS_PENALTY, dmg_w=KIT_DMG_W):
        self.kit = K.KITS[kit] if isinstance(kit, str) else kit
        self.dmg_w = dmg_w
        self.arrows = []
        self.bot1 = self.bot2 = None
        super().__init__(max_steps=max_steps or self.kit.max_steps, seed=seed,
                         time_penalty=time_penalty, reward_mode="continuous",
                         miss_penalty=miss_penalty)

    # ------------------------------------------------------------- episode
    def reset(self):
        if not isinstance(self.bot1, KitBot):
            self.bot1, self.bot2 = KitBot(), KitBot()
        self.bot1.reset(0.0, 0.0, 0.0)
        self.bot2.reset(10.0, 0.0, 180.0)
        self.bot1.reset_kit(self.kit)
        self.bot2.reset_kit(self.kit)
        self.arrows = []
        self.steps = 0
        self._prev_dist = self._dist()
        self._prev_aim1 = self._aim_error(self.bot1, self.bot2)
        self._prev_aim2 = self._aim_error(self.bot2, self.bot1)
        return self._observe(self.bot1, self.bot2), self._observe(self.bot2, self.bot1)

    def step(self, a1, a2):
        raise NotImplementedError("KitDuelEnv has no self-play step; use step_against()")

    def step_eval(self, a1):
        raise NotImplementedError("KitDuelEnv evaluates via step_against(a, eval_opponent)")

    def step_against(self, a1, opponent):
        b1, b2 = self.bot1, self.bot2
        for b in (b1, b2):
            b.was_hit = False
            b.ground_start = b.on_ground
            b.prev_x, b.prev_y, b.prev_z = b.x, b.y, b.z
        hp1, hp2 = b1.health, b2.health
        rdy1 = b1.strength_scale() > 0.9 and not b1.use_hand
        ch1 = rdy1 and _ray_hits(b1, b2)

        a2 = opponent.act(self, b2, b1)
        self._apply_action(b1, b2, a1)
        self._apply_action(b2, b1, a2)
        self._use_tick(b1)
        self._use_tick(b2)
        self._physics(b1)
        self._physics(b2)
        self._arrows_tick()
        self._timers(b1)
        self._timers(b2)
        self.steps += 1

        d2 = max(0.0, hp2 - b2.health)
        d1 = max(0.0, hp1 - b1.health)
        done = b1.health <= 0 or b2.health <= 0 or self.steps >= self.max_steps

        dist = self._dist()
        aim1 = self._aim_error(b1, b2)
        r1 = self.dmg_w * (d2 - DMG_TAKEN_W * d1)
        r1 += AIM_SHAPE_W * (self._prev_aim1 - aim1)
        if b1.main_item() in (K.SWORD, K.AXE):
            r1 += DIST_SHAPE_W * (self._prev_dist - dist)
        if a1 == ATTACK:
            if ch1:
                r1 += GOOD_SWING_W
            elif rdy1:
                r1 -= self.miss_penalty
        r1 -= self.time_penalty
        if b2.health <= 0:
            r1 += TERMINAL
        if b1.health <= 0:
            r1 -= TERMINAL
        self._prev_dist, self._prev_aim1 = dist, aim1

        info = {"dmg_dealt": d2, "dmg_taken": d1, "opp_action": a2}
        return self._observe(b1, b2), r1, done, info

    # ------------------------------------------------------------- actions
    def _apply_action(self, bot, opp, a):
        was_sprinting = bot.sprinting      # a swing / jump this tick uses LAST tick's sprint
        if a in _MOVES:
            self._move(bot, a)
        else:
            bot.sprinting = False
            if a == ATTACK:
                bot.sprinting = was_sprinting
                if not bot.use_hand:       # MC: no attacking while using an item
                    self._perform_attack(bot, opp)
                bot.sprinting = False
            elif a == JUMP:
                if bot.ground_start:
                    bot.exhaustion += K.EX_SPRINT_JUMP if was_sprinting else K.EX_JUMP
                    if was_sprinting:
                        yaw = math.radians(bot.yaw)
                        bot.vx += math.cos(yaw) * SPRINT_JUMP_BOOST
                        bot.vz += math.sin(yaw) * SPRINT_JUMP_BOOST
                    bot.vy = JUMP_VELOCITY
                    bot.on_ground = False
            elif a in HOLD_ITEM:
                self._hold(bot, HOLD_ITEM[a])
            elif a == SWAP_HANDS:
                old = bot.main_item()
                bot.hotbar[bot.selected], bot.offhand = bot.offhand, old
                if bot.use_hand:
                    self._stop_use(bot)    # MC: swapping hands always stops using
                if bot.main_item() != old:
                    self._reset_ticker(bot)
            elif a == USE_START:
                bot.use_held = True        # the actual use starts in _use_tick()
            elif a == USE_STOP:
                bot.use_held = False
                if bot.use_hand:
                    self._release_use(bot)
            else:
                # IDLE / rotations / LOOK_AT_TARGET: legacy handling (also re-snaps aim lock)
                super()._apply_action(bot, opp, a)
                return
        if bot.aim_lock:
            self._snap_aim(bot, opp)

    def _move(self, bot, a):
        using = bot.use_hand != 0
        slow = K.USE_ITEM_SPEED_MULT if using else 1.0
        yaw = math.radians(bot.yaw)
        if a == SPRINT_FORWARD and not using and bot.can_sprint():
            bot.sprinting = True
            mult = SPRINT_MULTIPLIER
        else:
            bot.sprinting = False
            mult = 1.0
        imp = WALK_IMPULSE * mult * slow
        if a in (FORWARD, SPRINT_FORWARD):
            bot.vx += math.cos(yaw) * imp
            bot.vz += math.sin(yaw) * imp
        elif a == BACK:
            bot.vx -= math.cos(yaw) * imp
            bot.vz -= math.sin(yaw) * imp
        elif a == STRAFE_LEFT:
            bot.vx += math.cos(yaw - math.pi / 2) * imp
            bot.vz += math.sin(yaw - math.pi / 2) * imp
        elif a == STRAFE_RIGHT:
            bot.vx += math.cos(yaw + math.pi / 2) * imp
            bot.vz += math.sin(yaw + math.pi / 2) * imp

    def _hold(self, bot, item):
        if bot.main_item() == item:
            return
        for i, it in enumerate(bot.hotbar):
            if it == item:
                bot.selected = i
                if bot.use_hand == 1:      # MC: changing slot stops a MAIN-hand use only
                    self._stop_use(bot)
                self._reset_ticker(bot)
                return
        # item not in the hotbar (e.g. swapped into the offhand) -> no-op

    @staticmethod
    def _reset_ticker(bot):
        # MC resets the attack ticker on the NEXT tick when the main-hand item changed; -1 here
        # makes it read 0 at the next decision, the same as the Java bot.   VERIFY(26.2)
        bot.attack_ticker = -1
        bot.charge = 0.0

    # ------------------------------------------------------------- item use
    def _use_tick(self, b):
        """Sticky right-click: while use is held and nothing is in use, try main hand then
        offhand (MC order), exactly like ActionPack.apply() -> applyRightClick() every tick."""
        if b.use_hand or not b.use_held:
            return
        for hand, item in ((1, b.main_item()), (2, b.offhand)):
            if item == K.BOW and b.arrows > 0:
                self._start_use(b, hand)
                return
            if item == K.CROSSBOW:
                if b.xbow_loaded:
                    b.xbow_loaded = False
                    self._fire(b, K.CROSSBOW_VELOCITY, K.CROSSBOW_ALWAYS_CRIT)
                    return
                if b.arrows > 0:
                    self._start_use(b, hand)
                    return
            if item == K.SHIELD and b.shield_cd == 0:
                self._start_use(b, hand)
                return

    @staticmethod
    def _start_use(b, hand):
        b.use_hand = hand
        b.use_ticks = 0
        b.sprinting = False

    @staticmethod
    def _stop_use(b):
        b.use_hand = 0
        b.use_ticks = 0

    def _release_use(self, b):
        item = b.use_item()
        if item == K.BOW and b.arrows > 0:
            power = K.bow_power(b.use_ticks)
            if power >= K.BOW_MIN_POWER:
                b.arrows -= 1
                self._fire(b, power * K.BOW_VELOCITY, power >= 1.0)
        elif item == K.CROSSBOW and not b.xbow_loaded and b.arrows > 0 \
                and b.use_ticks >= K.CROSSBOW_LOAD_TICKS:
            b.arrows -= 1
            b.xbow_loaded = True
        self._stop_use(b)

    def _fire(self, b, speed, crit):
        lx, ly, lz = _look_vec(b.yaw, b.pitch)
        lx += self.rng.normal() * K.ARROW_DIVERGENCE
        ly += self.rng.normal() * K.ARROW_DIVERGENCE
        lz += self.rng.normal() * K.ARROW_DIVERGENCE
        n = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
        ar = Arrow()
        ar.x, ar.y, ar.z = b.x, b.y + EYE_HEIGHT - K.ARROW_SPAWN_DROP, b.z
        ar.vx = lx / n * speed + b.vx
        ar.vy = ly / n * speed + (0.0 if b.on_ground else b.vy)
        ar.vz = lz / n * speed + b.vz
        ar.owner, ar.crit, ar.age = b, crit, 0
        self.arrows.append(ar)

    # ------------------------------------------------------------- combat
    @staticmethod
    def _faces(dfn, sx, sz):
        """Is a damage source at (sx, sz) inside the defender's shield arc?"""
        ux, uz = sx - dfn.x, sz - dfn.z
        d = math.hypot(ux, uz)
        if d < 1e-6:
            return True
        yaw = math.radians(dfn.yaw)
        cos_angle = (math.cos(yaw) * ux + math.sin(yaw) * uz) / d
        return cos_angle >= math.cos(math.radians(K.SHIELD_BLOCK_ANGLE))

    @staticmethod
    def _push(b, nx, nz, strength):
        b.vx = b.vx / 2.0 + nx * strength
        b.vz = b.vz / 2.0 + nz * strength
        if b.on_ground:
            b.vy = min(0.4, b.vy / 2.0 + strength)
            b.on_ground = False

    def _hurt(self, dfn, raw, nx, nz, kb):
        """Apply `raw` (pre-armor) damage with MC hurt i-frames; returns HP actually lost."""
        if raw <= 0.0:
            return 0.0
        if dfn.hurt_timer > K.HURT_TICKS - K.HURT_IFRAME_WINDOW:
            if raw <= dfn.last_hurt:
                return 0.0
            amount, knock = raw - dfn.last_hurt, False
        else:
            amount, knock = raw, True
            dfn.hurt_timer = K.HURT_TICKS
        dfn.last_hurt = raw
        taken = amount * self.kit.damage_multiplier(amount)
        dfn.health -= taken
        dfn.exhaustion += K.EX_DAMAGE
        if knock:
            self._push(dfn, nx, nz, kb)
            dfn.was_hit = True
        return taken

    def _perform_attack(self, att, dfn):
        base, _ = K.melee_stats(att.main_item())
        scale = att.strength_scale()
        att.attack_ticker = 0
        att.charge = 0.0
        if not _ray_hits(att, dfn):
            return
        att.exhaustion += K.EX_ATTACK
        full = scale > 0.9
        dmg = base * (0.2 + 0.8 * scale * scale)
        if full and att.fall_dist > 0.0 and not att.on_ground and not att.sprinting:
            dmg *= 1.5
        dx, dz = dfn.x - att.x, dfn.z - att.z
        d = math.hypot(dx, dz) or 1e-6
        nx, nz = dx / d, dz / d
        if dfn.blocking() and self._faces(dfn, att.x, att.z):
            if att.main_item() == K.AXE:
                dfn.shield_cd = K.SHIELD_DISABLE_TICKS
                self._stop_use(dfn)
            self._push(att, -nx, -nz, K.SHIELD_ATTACKER_KNOCKBACK)
            return
        sprint_hit = att.sprinting and full
        kb = BASE_KNOCKBACK + (SPRINT_KNOCKBACK if sprint_hit else 0.0)
        self._hurt(dfn, dmg, nx, nz, kb)
        if sprint_hit:
            att.vx *= SPRINT_HIT_SLOW
            att.vz *= SPRINT_HIT_SLOW
            att.sprinting = False

    def _arrows_tick(self):
        keep = []
        half = PLAYER_WIDTH / 2.0 + ARROW_HIT_INFLATE
        for ar in self.arrows:
            hit = None
            for tgt in (self.bot1, self.bot2):
                if tgt is ar.owner:
                    continue
                box = ((tgt.x - half, tgt.x + half),
                       (tgt.y - ARROW_HIT_INFLATE, tgt.y + PLAYER_HEIGHT + ARROW_HIT_INFLATE),
                       (tgt.z - half, tgt.z + half))
                if _segment_hits_box(ar.x, ar.y, ar.z, ar.vx, ar.vy, ar.vz, box):
                    hit = tgt
                    break
            if hit is not None:
                self._arrow_hit(ar, hit)
                continue
            ar.x += ar.vx
            ar.y += ar.vy
            ar.z += ar.vz
            ar.vx *= K.ARROW_DRAG
            ar.vy = ar.vy * K.ARROW_DRAG - K.ARROW_GRAVITY
            ar.vz *= K.ARROW_DRAG
            ar.age += 1
            if ar.y > 0.0 and ar.age < K.ARROW_MAX_TICKS:
                keep.append(ar)
        self.arrows = keep

    def _arrow_hit(self, ar, tgt):
        if tgt.blocking() and self._faces(tgt, ar.x, ar.z):
            return                                   # shield eats the arrow
        speed = math.sqrt(ar.vx * ar.vx + ar.vy * ar.vy + ar.vz * ar.vz)
        dmg = K.arrow_damage(speed, ar.crit, self.rng)
        h = math.hypot(ar.vx, ar.vz) or 1e-6
        self._hurt(tgt, dmg, ar.vx / h, ar.vz / h, K.ARROW_KNOCKBACK)

    # ------------------------------------------------------------- per-tick upkeep
    def _physics(self, b):
        ox, oy, oz = b.x, b.y, b.z
        super()._physics(b)
        if b.on_ground:
            b.fall_dist = 0.0
        elif b.y < oy:
            b.fall_dist += oy - b.y
        if b.sprinting and b.on_ground:
            b.exhaustion += K.EX_SPRINT_PER_BLOCK * math.hypot(b.x - ox, b.z - oz)

    def _timers(self, b):
        b.attack_ticker += 1
        b.charge = _clip(b.attack_ticker / b.recharge_ticks(), 0.0, 1.0)
        if b.use_hand:
            b.use_ticks += 1
        if b.hurt_timer > 0:
            b.hurt_timer -= 1
        if b.shield_cd > 0:
            b.shield_cd -= 1
        if b.exhaustion > K.EXHAUSTION_PER_FOOD:
            b.exhaustion -= K.EXHAUSTION_PER_FOOD
            if b.saturation > 0.0:
                b.saturation = max(0.0, b.saturation - 1.0)
            else:
                b.food = max(0, b.food - 1)
        if not b.can_sprint():
            b.sprinting = False
        if b.food <= 0:
            b.starve_timer += 1
            if b.starve_timer >= K.STARVE_INTERVAL:
                b.starve_timer = 0
                if b.health > K.STARVE_MIN_HEALTH:
                    b.health -= 1.0
        else:
            b.starve_timer = 0

    # ------------------------------------------------------------- observation
    def _nearest_incoming_arrow(self, me):
        best, best_d = None, ARROW_SENSE_RANGE
        for ar in self.arrows:
            if ar.owner is me:
                continue
            rx, ry, rz = ar.x - me.x, ar.y - me.y, ar.z - me.z
            d = math.sqrt(rx * rx + ry * ry + rz * rz)
            if d <= best_d and (rx * ar.vx + ry * ar.vy + rz * ar.vz) < 0.0:
                best, best_d = ar, d
        return best

    def raw_obs(self, me, opp):
        ar = self._nearest_incoming_arrow(me)
        o_main, o_off = opp.main_item(), opp.offhand
        return {
            "sdx": me.x - me.prev_x, "sdy": me.y - me.prev_y, "sdz": me.z - me.prev_z,
            "look_yaw": math.radians(me.yaw), "pitch_deg": me.pitch,
            "on_ground": me.on_ground, "fall_dist": me.fall_dist, "health": me.health,
            "food": me.food, "saturation": me.saturation, "sprinting": me.sprinting,
            "main": me.main_item(), "off": me.offhand, "charge": me.charge,
            "use_item": me.use_item(), "use_ticks": me.use_ticks, "blocking": me.blocking(),
            "shield_cd_frac": me.shield_cd / K.SHIELD_DISABLE_TICKS,
            "xbow_loaded": me.xbow_loaded, "arrows": me.arrows,
            "rx": opp.x - me.x, "ry": opp.y - me.y, "rz": opp.z - me.z,
            "can_hit": _ray_hits(me, opp),
            "odx": opp.x - opp.prev_x, "odz": opp.z - opp.prev_z,
            "o_look_yaw": math.radians(opp.yaw), "o_health": opp.health,
            "o_sprinting": opp.sprinting, "o_on_ground": opp.on_ground,
            "o_main": o_main, "o_off": o_off,
            "o_use_item": opp.use_item(), "o_use_ticks": opp.use_ticks,
            "o_blocking": opp.blocking(),
            "o_shield_cd_frac": opp.shield_cd / K.SHIELD_DISABLE_TICKS,
            "o_xbow_loaded": opp.xbow_loaded and K.CROSSBOW in (o_main, o_off),
            "has_arrow": ar is not None,
            "arx": ar.x - me.x if ar else 0.0, "ary": ar.y - me.y if ar else 0.0,
            "arz": ar.z - me.z if ar else 0.0,
            "avx": ar.vx if ar else 0.0, "avy": ar.vy if ar else 0.0,
            "avz": ar.vz if ar else 0.0,
        }

    def _observe(self, me, opp):
        return encode_kit_obs(self.raw_obs(me, opp))


def kit_spec(kit_name):
    """Metadata written next to an exported kit policy so the Java side can validate it."""
    kit = K.KITS[kit_name]
    return {
        "kit": kit_name,
        "obs_names": list(KIT_OBS_NAMES),
        "action_names": list(KIT_ACTION_NAMES),
        "item_names": list(K.ITEM_NAMES),
        "max_steps": kit.max_steps,
    }
