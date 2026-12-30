"""Realistic weapon/armor kits for the kit duel env (kit_env.py). Opt-in only: the legacy
environment.py / train_tabular.py path never imports this module.

Every gameplay constant below is marked with its source. Values tagged VERIFY(26.2) are vanilla
values from recent Java Edition versions that should be re-measured in the 26.2 test world
(Phase 2) before trusting long training runs -- change them HERE and both the trainer and the
exported policy metadata pick them up.
"""

import math

# ----------------------------------------------------------------------------- items
# Item ids (also used in the observation one-hots, in this order). The Java side
# (KitObservation.java) maps real ItemStacks onto the same ids.
EMPTY, SWORD, AXE, BOW, CROSSBOW, SHIELD = range(6)
ITEM_NAMES = ["empty", "sword", "axe", "bow", "crossbow", "shield"]
NUM_ITEMS = len(ITEM_NAMES)

# Melee stats per main-hand item: (attack damage, attack speed). Recharge ticks = 20 / speed.
# Anything that isn't a weapon swings like a fist: 1 damage, speed 4.0 (5-tick recharge).
MELEE = {
    SWORD: (7.0, 1.6),    # diamond sword                              VERIFY(26.2)
    AXE: (9.0, 1.0),      # diamond axe                                VERIFY(26.2)
}
FIST = (1.0, 4.0)         # empty hand / bow / crossbow / shield       VERIFY(26.2)


def melee_stats(item):
    """(damage, recharge_ticks) for a swing with `item` in the main hand."""
    dmg, speed = MELEE.get(item, FIST)
    return dmg, 20.0 / speed


# ----------------------------------------------------------------------------- armor
# Vanilla damage formula (Java Edition):
#   armor:      dmg * (1 - min(20, max(armor/5, armor - 4*dmg/(toughness+8))) / 25)
#   protection: dmg * (1 - min(20, EPF) / 25),  EPF = sum of Protection levels (1 per level)
DIAMOND_ARMOR = 20.0       # 3 + 8 + 6 + 3                              VERIFY(26.2)
DIAMOND_TOUGHNESS = 8.0    # 2 per piece                                VERIFY(26.2)


def armor_multiplier(dmg, armor, toughness):
    if armor <= 0.0:
        return 1.0
    eff = min(20.0, max(armor / 5.0, armor - 4.0 * dmg / (toughness + 8.0)))
    return 1.0 - eff / 25.0


def protection_multiplier(epf):
    return 1.0 - min(20.0, float(epf)) / 25.0


# ----------------------------------------------------------------------------- shield
SHIELD_BLOCK_DELAY = 5          # ticks of use before the shield actually blocks (0.25 s)  VERIFY(26.2)
SHIELD_DISABLE_TICKS = 100      # an axe hit on a raised shield disables it for 5 s       VERIFY(26.2)
SHIELD_BLOCK_ANGLE = 90.0       # blocks hits whose source is within this many degrees of the look  VERIFY(26.2)
SHIELD_ATTACKER_KNOCKBACK = 0.5 # a blocked melee hit knocks the ATTACKER back            VERIFY(26.2)
USE_ITEM_SPEED_MULT = 0.2       # movement while using an item (shield/bow/crossbow)      VERIFY(26.2)

# ----------------------------------------------------------------------------- ranged
BOW_FULL_DRAW = 20              # ticks to full power                                     VERIFY(26.2)
BOW_MIN_POWER = 0.1             # releasing below this power fires nothing
BOW_VELOCITY = 3.0              # blocks/tick at full power
CROSSBOW_LOAD_TICKS = 25        # quick-charge 0                                          VERIFY(26.2)
CROSSBOW_VELOCITY = 3.15        # blocks/tick
CROSSBOW_ALWAYS_CRIT = True     # player-fired crossbow arrows are critical               VERIFY(26.2)
ARROW_BASE_DAMAGE = 2.0         # damage = ceil(speed * base); crit adds randint(0, dmg/2+1)
ARROW_GRAVITY = 0.05
ARROW_DRAG = 0.99
ARROW_DIVERGENCE = 0.0075       # per-axis Gaussian stddev on the unit direction (inaccuracy 1.0)
ARROW_KNOCKBACK = 0.4
ARROW_MAX_TICKS = 100           # despawn arrows that are still flying after this many ticks
ARROW_SPAWN_DROP = 0.1          # arrows spawn 0.1 below eye height


def bow_power(draw_ticks):
    """Vanilla BowItem.getPowerForTime."""
    f = draw_ticks / float(BOW_FULL_DRAW)
    f = (f * f + 2.0 * f) / 3.0
    return min(1.0, f)


def arrow_damage(speed, crit, rng):
    dmg = int(math.ceil(max(0.0, speed * ARROW_BASE_DAMAGE)))
    if crit:
        dmg += int(rng.integers(0, dmg // 2 + 2))
    return float(dmg)


# ----------------------------------------------------------------------------- hunger
# No natural regeneration (gamerule off) but food still drains; sprint is blocked at food <= 6.
START_FOOD = 20
START_SATURATION = 5.0
EXHAUSTION_PER_FOOD = 4.0
EX_SPRINT_PER_BLOCK = 0.1       # VERIFY(26.2)
EX_JUMP = 0.05
EX_SPRINT_JUMP = 0.2
EX_ATTACK = 0.1
EX_DAMAGE = 0.1
SPRINT_MIN_FOOD = 7             # food must be > 6 to sprint
STARVE_INTERVAL = 80            # ticks between starvation hits at food 0
STARVE_MIN_HEALTH = 10.0        # normal difficulty: starvation stops at 5 hearts  VERIFY(difficulty)

# ----------------------------------------------------------------------------- invulnerability
HURT_TICKS = 20                 # invulnerableTime after a hit
HURT_IFRAME_WINDOW = 10         # during the first 10 ticks only a BIGGER hit gets through (the difference)


# ----------------------------------------------------------------------------- kits
class Kit:
    def __init__(self, name, hotbar, offhand, arrows, armor, toughness, epf, max_steps):
        self.name = name
        self.hotbar = list(hotbar) + [EMPTY] * (9 - len(hotbar))
        self.offhand = offhand
        self.arrows = arrows
        self.armor = armor
        self.toughness = toughness
        self.epf = epf
        self.max_steps = max_steps

    def damage_multiplier(self, dmg):
        return armor_multiplier(dmg, self.armor, self.toughness) * protection_multiplier(self.epf)


KITS = {
    # Diamond helmet + chestplate Protection IV / Unbreaking III, leggings + boots Protection III /
    # Unbreaking III (EPF 4+4+3+3 = 14), diamond sword Unbreaking III. Durability is ignored
    # (Unbreaking III makes it irrelevant over one fight).
    "sword": Kit("sword", hotbar=[SWORD], offhand=EMPTY, arrows=0,
                 armor=DIAMOND_ARMOR, toughness=DIAMOND_TOUGHNESS, epf=14, max_steps=4800),
    # Unenchanted diamond armor, shield in the offhand, diamond sword + axe, bow, crossbow, 6 arrows.
    "axe": Kit("axe", hotbar=[SWORD, AXE, BOW, CROSSBOW], offhand=SHIELD, arrows=6,
               armor=DIAMOND_ARMOR, toughness=DIAMOND_TOUGHNESS, epf=0, max_steps=4800),
    # Ranged specialist (demo_kit_env.RangedDuelEnv, train_ranged.py): bow, crossbow, 6 arrows,
    # unenchanted diamond armor (same damage multiplier as the axe kit). Fights the axe kit.
    "ranged": Kit("ranged", hotbar=[BOW, CROSSBOW], offhand=EMPTY, arrows=6,
                  armor=DIAMOND_ARMOR, toughness=DIAMOND_TOUGHNESS, epf=0, max_steps=1200),
}
