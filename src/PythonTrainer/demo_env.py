"""Demo-only simulator: DuelEnv plus the Minecraft details the paper simulator leaves out.

Used only to train the science-fair demo bot (train_dqn.py --demo-mechanics). The paper
experiments still use environment.DuelEnv unchanged.

1. Invulnerability frames. After a hit lands, the victim cannot be hurt normally for the next
   IFRAME_TICKS ticks. A stronger hit inside that window deals only the extra damage
   (new - previous), with no knockback, so the window always applies the largest hit. This is
   Minecraft's LivingEntity.hurt rule, and it makes spam-clicking useless.
2. Minecraft ground movement. On the ground, Minecraft uses friction 0.546 and a 5x stronger push
   (0.1 * 0.98 per tick); in the air, friction 0.91 and the small push the paper sim uses
   everywhere. Top speeds are unchanged (walk 4.3 m/s, sprint 5.6 m/s), but on the ground speed
   now follows the current key, as in the game: one walk tick really slows you down.
3. Sprint-jump boost. Jumping while sprinting adds 0.2 speed along the facing direction
   (Minecraft's jumpFromGround). With 2. this gives about 7 m/s when sprint-jumping.
4. Sticky movement keys, like the mod (ActionPack.executeBotAction). For the learner, FORWARD,
   SPRINT_FORWARD, BACK, STRAFE_LEFT and STRAFE_RIGHT toggle a held key on or off (same rules as
   the ActionPack setters), and every tick the held keys push the bot, so it can attack, jump or
   turn while still moving. ATTACK and JUMP see the sprint flag from the previous tick, and a
   landed hit drops sprint only until the next tick, as in the mod. The held keys are added to
   the learner's observation (DEMO_OBS_DIM = 18). (The scripted opponents keep the paper rules.)
5. Jump costs. Each jump costs the learner a little reward, in proportion to Minecraft's food
   exhaustion (jump 0.05, sprint-jump 0.2). A jump that is not a sprint-jump towards a far
   opponent also costs WASTED_JUMP_COST, given back if a critical hit lands before the bot is
   on the ground again. So crits and sprint-jump chasing stay cheap, other jumps do not.
6. Anti-stalling reward. The learner is charged for moving away from the opponent and for staying
   out of reach, and rewarded for moving towards it while out of reach, except right after it
   was hit (backing out of a combo is allowed).
7. Always facing the opponent. The learner's aim is locked on the opponent and it only has the
   first DEMO_NUM_ACTIONS = 8 actions (IDLE .. JUMP, no manual turning), so it can never lose
   sight of the opponent. A swing that is not charged or would not hit costs WASTED_SWING_COST.
8. No health inputs. The learner's own and the opponent's health inputs are always 1.0, so it
   cannot learn to back off when its health is low (the discounted death penalty makes delaying
   death look good). The export folds these constant inputs into the first layer, so the mod's
   real health values are ignored.
9. Minecraft order for knockback. The learner's movement push and sprint-jump boost are added
   after the opponent's hit in the same tick (the mod moves the bot in its own tick, after the
   hit), so moving or jumping into a hit really blunts it. A jump on the tick a hit lands (a jump
   reset) gets its wasted-jump cost back; a jump one tick early makes the knockback worse.
"""
import math
import random

import numpy as np

from environment import (DuelEnv, Bot, _ray_hits, ATTACK_DAMAGE, PROTECTION_MULT, H_FRICTION,
                         GRAVITY, V_DRAG, REACH, WALK_IMPULSE, SPRINT_MULTIPLIER, IDLE, FORWARD,
                         SPRINT_FORWARD, BACK, STRAFE_LEFT, STRAFE_RIGHT, ATTACK, JUMP,
                         LOOK_AT_TARGET, OBS_DIM)

IFRAME_TICKS = 10                 # Minecraft: invulnerableTime 20, normal damage only once <= 10
GROUND_FRICTION = 0.6 * 0.91      # Minecraft block friction 0.6 times air drag 0.91
GROUND_PUSH_SCALE = 0.1 * 0.98 / WALK_IMPULSE   # Minecraft ground push vs the sim (air) push
SPRINT_JUMP_BOOST = 0.2           # Minecraft jumpFromGround sprint impulse
MOVE_ACTIONS = (FORWARD, SPRINT_FORWARD, BACK, STRAFE_LEFT, STRAFE_RIGHT)

DEMO_OBS_DIM = OBS_DIM + 5        # + held W, S, A, D, sprint
DEMO_NUM_ACTIONS = JUMP + 1       # IDLE, FORWARD, SPRINT_FORWARD, BACK, STRAFE_L/R, ATTACK, JUMP

WASTED_SWING_COST = 0.1           # swing that is not charged or would not hit
SWING_MIN_CHARGE = 0.9

EXHAUSTION_COST = 0.1             # reward cost per point of Minecraft food exhaustion
JUMP_EXHAUSTION = 0.05
SPRINT_JUMP_EXHAUSTION = 0.2
WASTED_JUMP_COST = 0.5            # extra cost of a jump that is neither a chase nor a crit
CHASE_MIN_COS = math.cos(math.radians(30))   # chase jump: facing within 30 deg of the opponent

COMBO_ESCAPE_TICKS = 20           # retreating within 1 s of being hit is not stalling
RETREAT_W = 0.5                   # cost per block/tick of the learner's own speed away from the opponent
STALL_DIST = REACH + 0.5          # out-of-reach distance that counts as stalling
STALL_COST = 0.01                 # cost per tick spent beyond STALL_DIST
CHASE_W = 0.25                    # reward per block/tick of own speed towards an out-of-reach opponent

HEALTH_OBS = (9, 10)              # own / opponent health inputs, fixed at 1.0 for the learner
JUMP_RESET_TICKS = 0              # a full hit on the jump's own tick (a jump reset) refunds its cost


class DemoBot(Bot):
    __slots__ = ("hurt_at", "last_hurt", "last_action", "jump_at", "push_x", "push_z",
                 "k_fwd", "k_back", "k_left", "k_right", "k_sprint")

    def reset(self, x, z, yaw):
        super().reset(x, z, yaw)
        self.hurt_at = -10 ** 9       # step of the last full (non-i-frame) hit taken
        self.last_hurt = 0.0          # raw damage of the strongest hit in the current window
        self.last_action = IDLE
        self.jump_at = -10 ** 9       # step of the last jump from the ground
        self.push_x = self.push_z = 0.0   # own movement, added in _physics (after any hit)
        self.k_fwd = self.k_back = self.k_left = self.k_right = self.k_sprint = False

    def toggle(self, a):
        """Same rules as ActionPack's setWalking/setSprinting/setBackward/setStrafe*."""
        if a == FORWARD:
            self.k_fwd = not self.k_fwd
            if self.k_fwd:
                self.k_back = False
            self.k_sprint = False
        elif a == SPRINT_FORWARD:
            self.k_sprint = not self.k_sprint
            self.k_fwd = self.k_sprint
            if self.k_sprint:
                self.k_back = False
        elif a == BACK:
            self.k_back = not self.k_back
            if self.k_back:
                self.k_fwd = False
                self.k_sprint = False
        elif a == STRAFE_LEFT:
            self.k_left = not self.k_left
            if self.k_left:
                self.k_right = False
        elif a == STRAFE_RIGHT:
            self.k_right = not self.k_right
            if self.k_right:
                self.k_left = False


class DemoDuelEnv(DuelEnv):
    def __init__(self, *args, sticky_bot2=False, lock_aim1=True, **kwargs):
        # sticky_bot2: bot2 also moves with the mod's sticky keys (to simulate another mod brain,
        # e.g. the Q-table bot, as the opponent). Default: the paper's per-tick rules.
        # lock_aim1: bot1's aim is always locked (the demo bot). False to test other brains as bot1.
        self.sticky_bot2 = sticky_bot2
        self.lock_aim1 = lock_aim1
        super().__init__(*args, **kwargs)
        self.bot1 = DemoBot()
        self.bot2 = DemoBot()
        self.reset()

    def reset(self):
        self._action_cost = 0.0
        self._jump_refund = 0.0
        return super().reset()

    def _observe(self, me, opp):
        obs = super()._observe(me, opp)
        if not isinstance(me, DemoBot):   # only during DuelEnv.__init__
            return np.concatenate([obs, np.zeros(5, dtype=np.float32)])
        obs[list(HEALTH_OBS)] = 1.0
        keys = [me.k_fwd, me.k_back, me.k_left, me.k_right, me.k_sprint]
        return np.concatenate([obs, np.array(keys, dtype=np.float32)])

    def _perform_attack(self, att, dfn):
        if not _ray_hits(att, dfn):
            att.charge = 0.0
            return
        scale = max(0.0, min(1.0, att.charge))
        dmg = ATTACK_DAMAGE * (0.2 + 0.8 * scale * scale)
        full_strength = scale >= 1.0
        crit = full_strength and (not att.on_ground) and att.vy < 0.0 and not att.sprinting
        if crit:
            dmg *= 1.5
        att.charge = 0.0
        if self.steps - dfn.hurt_at < IFRAME_TICKS:
            if dmg > dfn.last_hurt:
                dfn.health -= (dmg - dfn.last_hurt) * PROTECTION_MULT
                dfn.last_hurt = dmg
                if crit:
                    self._crit_refund(att)
            return
        if crit:
            self._crit_refund(att)
        if dfn is self.bot1 and self.steps - dfn.jump_at <= JUMP_RESET_TICKS:
            self._crit_refund(dfn)            # jump reset: the jump was not wasted
        dfn.health -= dmg * PROTECTION_MULT
        dfn.last_hurt = dmg
        dfn.hurt_at = self.steps
        self._knockback(att, dfn, full_strength)
        att.sprinting = False

    def _crit_refund(self, att):
        if att is self.bot1:
            self._action_cost -= self._jump_refund
            self._jump_refund = 0.0

    def _apply_action(self, bot, opp, a):
        learner = bot is self.bot1
        if not learner and not self.sticky_bot2:
            if a == JUMP and bot.ground_start and bot.sprinting:
                yaw = math.radians(bot.yaw)
                bot.vx += math.cos(yaw) * SPRINT_JUMP_BOOST
                bot.vz += math.sin(yaw) * SPRINT_JUMP_BOOST
            vx0, vz0 = bot.vx, bot.vz
            super()._apply_action(bot, opp, a)
            if a in MOVE_ACTIONS and bot.ground_start:
                bot.vx = vx0 + (bot.vx - vx0) * GROUND_PUSH_SCALE
                bot.vz = vz0 + (bot.vz - vz0) * GROUND_PUSH_SCALE
            bot.last_action = a
            return

        # Mod order: executeBotAction (toggle a key / attack / jump / turn), then
        # ActionPack.apply() (aim-lock, sprint flag, held keys -> movement input).
        if learner:
            if self.lock_aim1:
                bot.aim_lock = True           # the demo bot always faces its opponent
            if bot.ground_start:
                self._jump_refund = 0.0       # landed: the last jump's crit chance is over
            if a == ATTACK and (bot.charge < SWING_MIN_CHARGE or not _ray_hits(bot, opp)):
                self._action_cost += WASTED_SWING_COST
        if a in MOVE_ACTIONS:
            bot.toggle(a)
        if a == JUMP and bot.ground_start:
            # bot.sprinting still holds the flag the mod applied last tick.
            yaw = math.radians(bot.yaw)
            bot.jump_at = self.steps
            if bot.sprinting:
                bot.push_x += math.cos(yaw) * SPRINT_JUMP_BOOST
                bot.push_z += math.sin(yaw) * SPRINT_JUMP_BOOST
            if learner:
                self._action_cost += EXHAUSTION_COST * (
                    SPRINT_JUMP_EXHAUSTION if bot.sprinting else JUMP_EXHAUSTION)
                dx, dz = opp.x - bot.x, opp.z - bot.z
                d = math.hypot(dx, dz) or 1e-6
                facing = (math.cos(yaw) * dx + math.sin(yaw) * dz) / d
                if not (bot.sprinting and d > STALL_DIST and facing > CHASE_MIN_COS):
                    self._action_cost += WASTED_JUMP_COST
                    self._jump_refund = WASTED_JUMP_COST
        super()._apply_action(bot, opp, IDLE if a in MOVE_ACTIONS else a)
        bot.sprinting = bot.k_sprint
        fwd = bot.k_fwd - bot.k_back
        side = bot.k_right - bot.k_left
        if fwd or side:
            n = math.hypot(fwd, side)
            if n > 1.0:                       # MC normalizes diagonal input
                fwd, side = fwd / n, side / n
            push = WALK_IMPULSE * (SPRINT_MULTIPLIER if bot.sprinting else 1.0)
            if bot.ground_start:
                push *= GROUND_PUSH_SCALE
            yaw = math.radians(bot.yaw)       # after the aim-lock snap, as in the mod
            bot.push_x += push * (fwd * math.cos(yaw) - side * math.sin(yaw))
            bot.push_z += push * (fwd * math.sin(yaw) + side * math.cos(yaw))
        bot.last_action = a

    def _opponent_ai(self):
        b2 = self.bot2
        vx0, vz0 = b2.vx, b2.vz
        super()._opponent_ai()
        if b2.ground_start:
            b2.vx = vx0 + (b2.vx - vx0) * GROUND_PUSH_SCALE
            b2.vz = vz0 + (b2.vz - vz0) * GROUND_PUSH_SCALE

    def _physics(self, b):
        fr = GROUND_FRICTION if b.ground_start else H_FRICTION
        b.vx += b.push_x
        b.vz += b.push_z
        b.push_x = b.push_z = 0.0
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

    def _extra_cost(self, me, opp):
        cost = 0.0
        if me is self.bot1:
            cost += self._action_cost
            self._action_cost = 0.0
        if self.steps - me.hurt_at > COMBO_ESCAPE_TICKS:
            dx, dz = opp.x - me.x, opp.z - me.z
            d = math.hypot(dx, dz) or 1e-6
            toward = (me.vx * dx + me.vz * dz) / d
            cost += RETREAT_W * max(0.0, -toward)
            if d > STALL_DIST:
                cost += STALL_COST - CHASE_W * max(0.0, toward)
        return cost

    def _reward(self, me, opp, *args):
        return super()._reward(me, opp, *args) - self._extra_cost(me, opp)

    def _reward_discrete(self, me, opp, *args):
        return super()._reward_discrete(me, opp, *args) - self._extra_cost(me, opp)


class HitAndRunOpponent:
    """A human-like hit-and-run player: fights (sprints in, strafes, swings when charged after a
    4-10 tick reaction delay) until it has swung 1-3 times or 2-6 s have passed, then runs away
    for 1.5-5 s, sprint-jumping in a zigzag (+-35 deg, switching every 0.4-1 s), then comes back."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def reset(self):
        self._fight()

    def _fight(self):
        self.fleeing = False
        self.t = self.rng.randint(40, 120)
        self.swings_left = self.rng.randint(1, 3)
        self.react = self.rng.randint(4, 10)
        self.in_reach = 0
        self.dir = self.rng.choice((STRAFE_LEFT, STRAFE_RIGHT))

    def _flee(self):
        self.fleeing = True
        self.t = self.rng.randint(30, 100)
        self.zig = self.rng.choice((-1, 1))
        self.zig_t = self.rng.randint(8, 20)

    def act(self, env, me, opp):
        self.t -= 1
        if not self.fleeing and (self.t <= 0 or self.swings_left <= 0):
            self._flee()
        elif self.fleeing and self.t <= 0:
            self._fight()
        if self.fleeing:
            self.zig_t -= 1
            if self.zig_t <= 0:
                self.zig = -self.zig
                self.zig_t = self.rng.randint(8, 20)
            me.aim_lock = False
            me.yaw = math.degrees(math.atan2(me.z - opp.z, me.x - opp.x)) + 35.0 * self.zig
            me.pitch = 0.0
            if me.on_ground and me.sprinting and self.rng.random() < 0.5:
                return JUMP
            return SPRINT_FORWARD
        hits = _ray_hits(me, opp)
        self.in_reach = self.in_reach + 1 if hits else 0
        if hits and self.in_reach > self.react and me.charge >= 0.9:
            self.swings_left -= 1
            return ATTACK
        if env._aim_error(me, opp) > 0.15:
            return LOOK_AT_TARGET
        if math.hypot(opp.x - me.x, opp.z - me.z) > 2.8:
            return SPRINT_FORWARD
        return self.dir


class MixedOpponent:
    """Each episode, picks one of `opponents` (with `weights`) and plays it."""

    def __init__(self, opponents, weights, seed=0):
        self.opponents = opponents
        self.weights = weights
        self.rng = random.Random(seed)
        self.cur = opponents[0]

    def reset(self):
        self.cur = self.rng.choices(self.opponents, self.weights)[0]
        self.cur.reset()

    def act(self, env, me, opp):
        return self.cur.act(env, me, opp)


if __name__ == "__main__":
    # python demo_env.py <checkpoint.pt> <policy.json>: export_weights.py for the 18-input demo bot.
    import json
    import sys

    import torch

    from dqn import QNetwork

    net = QNetwork(DEMO_OBS_DIM, DEMO_NUM_ACTIONS)
    net.load_state_dict(torch.load(sys.argv[1], map_location="cpu")["q"])
    lin = [m for m in net.net if isinstance(m, torch.nn.Linear)]
    if "--keep-health" not in sys.argv:       # demo6+: health inputs were always 1.0 in training
        with torch.no_grad():
            for i in HEALTH_OBS:
                lin[0].bias += lin[0].weight[:, i]
                lin[0].weight[:, i] = 0.0
    layers = [{"w": m.weight.detach().tolist(), "b": m.bias.detach().tolist()} for m in lin]
    with open(sys.argv[2], "w") as f:
        json.dump({"obs_dim": DEMO_OBS_DIM, "actions": DEMO_NUM_ACTIONS, "layers": layers}, f)
    print(f"Wrote {sys.argv[2]}  ({len(layers)} linear layers, obs_dim={DEMO_OBS_DIM}, "
          f"actions={DEMO_NUM_ACTIONS})")
