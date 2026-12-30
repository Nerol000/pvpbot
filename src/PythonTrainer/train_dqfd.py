"""Demo kit bot only: turn the hybrid (br5 s4 network + scripted ranged layer) into ONE network.

The hybrid's ranged part is a hand-written script (Java KitRangedScript). Here the script and the
br5 s4 network together act as a TEACHER, and a single branching network (the student, started
from the br5 s4 weights) learns to make every decision itself, ranged ones included:

1. Demonstrations: the teacher plays fights; every (state, teacher action, reward, next state)
   goes into a demo buffer.
2. Pretraining on the demo buffer with DQfD's loss (Hester et al. 2018): Double-DQN TD loss plus
   a large-margin loss that makes the teacher's option the best one in every branch by `margin`.
3. Online training: the student plays (sometimes the teacher does, --beta), every state is
   labelled with what the teacher would do (DAgger, Ross et al. 2011), and each batch mixes demo
   and own transitions. --lam-end < --lam lets the margin loss fade so RL can improve on the
   teacher.

The paper code is not used or changed. Evaluation uses the same 10 opponents and start rules as
the hybrid's sim test (%TEMP%\\ranged_force.py), but the env's built-in aim lead.

    python train_dqfd.py --eval teacher --games 40           # hybrid baseline
    python train_dqfd.py --eval runs/demo/dqfd/<tag>_best.pt --games 40
    python train_dqfd.py --seed 1                            # demos + pretrain + online
"""
import argparse
import math
import os
import random
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kits as K
from branch_dqn import BranchDQNAgent
from demo_kit_env import (DemoKitDuelEnv, DemoPolicyOpponent, DEMO_KIT_OBS_DIM, branch_sizes,
                          ShieldWallOpponent, AxeCritOpponent, BaitOpponent, KiterOpponent,
                          ArrowShieldOpponent)
from kit_opponents import KitFSM
from environment import _ray_hits, REACH
from train_dqn import PassiveOpponent, random_start

TEACHER_CKPT = ("runs/demo/dqn_kit_axe_br5/"
                "dqn_axe_p30_rsp_demo_rival_br_blkmix_xp50_ft_teacher_s4_ep8000_best.pt")
DEMO6_CKPT = "runs/demo/dqn_demo6/dqn_mt_p30_rsp_demo_champion_s3_ep20000_best.pt"
OPPS = ("champ", "still", "demo6", "wall", "axecrit", "bait", "archer", "healer", "rush", "turtle")
SIZES = branch_sizes("axe")

# Option indices in demo_kit_env.BRANCHES["axe"].
I_IDLE, I_SWORD, I_AXE, I_BOW, I_XBOW = range(5)
C_IDLE, C_ATTACK, C_START, C_STOP = range(4)
FAR, NEAR = 8.0, 4.0                     # KitRangedScript: start shooting / hand back to melee


# ----------------------------------------------------------------- teacher
def ranged_override(a, me, op):
    """KitRangedScript ("patient"): while the opponent is far and there is ammo, take over the
    item and click branches -- draw the bow to full power (or fire a loaded crossbow), and hold
    the shot while the opponent's shield is up. Movement and jump stay the network's.
    Stateless (the layer counts as on while a bow/crossbow is in hand), so it can label any
    state the student reaches."""
    d = math.hypot(op.x - me.x, op.z - me.z)
    main = me.main_item()
    on = main in (K.BOW, K.CROSSBOW)
    far = d >= FAR or (on and d >= NEAR)
    if not (far and (me.xbow_loaded or me.arrows > 0)):
        if not on:
            return a
        item = a[0] if a[0] in (I_SWORD, I_AXE) else I_AXE     # hand back to melee
        click = C_STOP if (me.use_held or me.use_hand) else a[3]
        return item, a[1], a[2], click
    wait = op.use_item() == K.SHIELD and op.shield_cd == 0
    item = I_IDLE
    using = me.use_item() if me.use_hand else None
    if me.use_hand == 2:                              # own shield up: lower it first
        click = C_STOP
    elif using == K.BOW:
        click = C_STOP if me.use_ticks >= K.BOW_FULL_DRAW and not wait else C_IDLE
    elif using == K.CROSSBOW:
        click = C_STOP if me.use_ticks >= K.CROSSBOW_LOAD_TICKS else C_IDLE
    elif me.use_held:                                 # right-click still held: reset it
        click = C_STOP
    else:
        want = K.CROSSBOW if me.xbow_loaded else K.BOW
        if main != want:
            item = I_XBOW if want == K.CROSSBOW else I_BOW
        click = C_IDLE if (want == K.CROSSBOW and wait) else C_START
    return item, a[1], a[2], click


def ranged_threat(env, op):
    """Something the learner can see that a raised shield would stop: the opponent drawing a
    bow / loading or holding a loaded crossbow, or one of its arrows in the air."""
    return (op.use_item() in (K.BOW, K.CROSSBOW)
            or (op.main_item() == K.CROSSBOW and op.xbow_loaded)
            or any(ar.owner is op for ar in env.arrows))


SHIELD_FAR = 6.0                         # "at range" for the shield rule and the eval stat


def melee_override(a, env, mode):
    """Round-2 teacher rules (son's feedback), applied when the ranged script is not shooting.
    'sw': the sword by default, the axe while the opponent's shield is raised -- and swing it
          in reach to disable the shield (Champion's rule; any axe hit on a raised shield
          disables it for 5 s, and the sword has the higher damage per second otherwise).
    'sd': the sword while the opponent's shield is disabled or missing, else the teacher's item.
    'sh': lower the own shield at >= SHIELD_FAR blocks when no shot is coming."""
    me, op = env.bot1, env.bot2
    item, mv, jp, click = a
    if me.main_item() in (K.BOW, K.CROSSBOW) or item in (I_BOW, I_XBOW):
        return a
    d = math.hypot(op.x - me.x, op.z - me.z)
    raised = op.use_item() == K.SHIELD
    want = None
    if "sw" in mode:
        want = K.AXE if raised else K.SWORD
    elif "sd" in mode and (op.offhand != K.SHIELD or op.shield_cd > 0):
        want = K.SWORD
    if want is not None:
        cur = me.main_item()
        item = I_IDLE if cur == want else (I_SWORD if want == K.SWORD else I_AXE)
        if want == K.AXE and cur == K.AXE and raised and d <= 3.0 and me.use_hand != 2:
            click = C_ATTACK
    if "sh" in mode and d >= SHIELD_FAR and not ranged_threat(env, op):
        if me.use_hand == 2:
            click = C_STOP
        elif click == C_START:
            click = C_IDLE
    if ("ac" in mode or "am" in mode) and d <= REACH + 3.0:
        item, mv, jp, click = shield_duel(env, d, item, mv, jp, click, mirror_only="am" in mode)
    return item, mv, jp, click


M_FORWARD = 1                            # move option: toggles W and clears sprint


def shield_duel(env, d, item, mv, jp, click, mirror_only=False):
    """'ac' (son's rule, 2026-11-28): axe in hand. While the opponent's shield is up, raise the
    own shield too and wait. When the own shield gets disabled or the opponent lowers its shield,
    go for a full-charge axe jump crit at once (any axe hit on a still-raised shield disables it).
    'am': only the mirror part (shield up while the opponent's is up); otherwise the policy plays."""
    me, op = env.bot1, env.bot2
    if mirror_only:
        if op.use_item() == K.SHIELD and me.offhand == K.SHIELD and me.shield_cd == 0:
            return item, mv, 0, C_IDLE if me.use_hand == 2 else C_START
        return item, mv, jp, click
    if me.main_item() != K.AXE:
        return I_AXE, mv, 0, C_STOP if me.use_hand else C_IDLE
    item = I_IDLE
    my_up = me.use_hand == 2
    can_shield = me.offhand == K.SHIELD and me.shield_cd == 0
    if op.use_item() == K.SHIELD and can_shield:          # mirror: both shields up
        return item, mv, 0, C_IDLE if my_up else C_START
    full = me.strength_scale() > 0.9
    soon = (me.attack_ticker + 7.5) / me.recharge_ticks() >= 1.0
    if not me.on_ground:
        if full and me.vy < 0.0 and _ray_hits(me, op):
            return item, mv, 0, C_STOP if my_up else C_ATTACK
        if my_up and full and me.vy < 0.15:
            return item, mv, 0, C_STOP                   # lower at the top, hit on the way down
        return item, mv, 0, C_IDLE
    if soon and d <= REACH + 0.5:
        if me.k_sprint:                                  # a sprinting hit cannot crit
            mv = M_FORWARD
        return item, mv, 1, C_IDLE
    if can_shield and not my_up:                         # recharging: shield up
        return item, mv, 0, C_START
    return item, mv, jp, click


class Teacher:
    def __init__(self, ckpt=TEACHER_CKPT, mode=""):
        self.agent = BranchDQNAgent(DEMO_KIT_OBS_DIM, SIZES, device=torch.device("cpu"))
        self.agent.load(ckpt)
        self.mode = mode

    def act(self, obs, env):
        a = tuple(int(v) for v in self.agent.act(obs, greedy=True))
        a = ranged_override(a, env.bot1, env.bot2)
        return melee_override(a, env, self.mode) if self.mode else a


def shaping(env, info, sword_bonus, far_shield_cost):
    """Round-2 demo-only rewards, added in this trainer (the env is unchanged): a bonus for a
    landed sword hit, a cost per tick with the shield up at range when no shot is coming."""
    me, op = env.bot1, env.bot2
    r = 0.0
    if sword_bonus and info["dmg_dealt"] > 0 and me.main_item() == K.SWORD:
        r += sword_bonus
    if far_shield_cost and me.use_hand == 2 and \
            math.hypot(op.x - me.x, op.z - me.z) >= SHIELD_FAR and not ranged_threat(env, op):
        r -= far_shield_cost
    return r


# ----------------------------------------------------------------- opponents / starts
def make_opp(name, seed, fixed=True):
    """(opponent, sticky_bot2). fixed=True: the eval versions (as in ranged_force.py)."""
    if name == "champ":
        return KitFSM.champion(seed=seed), False
    if name == "still":
        return PassiveOpponent(seed=seed, mode="still" if fixed else None, react=8 if fixed else None), False
    if name == "wall":
        return ShieldWallOpponent(seed=seed), False
    if name == "axecrit":
        return AxeCritOpponent(seed=seed), False
    if name == "bait":
        return BaitOpponent(seed=seed), False
    if name in ("rush", "turtle"):
        return ArrowShieldOpponent(seed=seed, mode=name), False
    if name in ("archer", "healer"):
        o = KiterOpponent(seed=seed)
        o.MODES = (name,)
        return o, False
    return DemoPolicyOpponent(DEMO6_CKPT, seed=seed), True


def far_start(env, rng):
    return random_start(env, rng, 15.0, 30.0)


def train_start(env, rng):
    obs, _ = env.reset()
    u = rng.random()
    if u < 0.5:
        return far_start(env, rng)
    if u < 0.75:
        return random_start(env, rng)
    return obs


# ----------------------------------------------------------------- evaluation
def _eval_job(args):
    policy, oname, start, games = args
    torch.set_num_threads(1)
    teacher = Teacher(mode=policy.partition(":")[2]) if policy.startswith("teacher") else None
    student = None
    if teacher is None:
        student = BranchDQNAgent(DEMO_KIT_OBS_DIM, SIZES, device=torch.device("cpu"))
        student.load(policy)
    opp, sticky = make_opp(oname, 101)
    env = DemoKitDuelEnv("axe", seed=201, sticky_bot2=sticky, branching=True)
    rng = random.Random(301)
    c = Counter()
    for g in range(games):
        obs, _ = env.reset()
        if start == "far":
            obs = far_start(env, rng)
        elif g % 2:
            obs = random_start(env, rng)
        opp.reset()
        done = False
        while not done:
            me, op = env.bot1, env.bot2
            arrows, xl = me.arrows, me.xbow_loaded
            a = teacher.act(obs, env) if teacher else student.act(obs, greedy=True)
            if me.main_item() not in (K.BOW, K.CROSSBOW):
                c["melee_t"] += 1
                c["sword_t"] += me.main_item() == K.SWORD
                c["axe_t"] += me.main_item() == K.AXE
                far = math.hypot(op.x - me.x, op.z - me.z) >= SHIELD_FAR
                c["far_t"] += far
                c["shield_far"] += far and me.use_hand == 2
                calm = far and not ranged_threat(env, op)
                c["calm_t"] += calm
                c["shield_calm"] += calm and me.use_hand == 2
            obs, _, done, info = env.step_against(a, opp)
            c["dealt"] += info["dmg_dealt"]
            if me.arrows < arrows and me.main_item() == K.BOW:
                c["bow"] += 1
            if xl and not me.xbow_loaded:
                c["xbow"] += 1
        h1, h2 = max(0.0, env.bot1.health), max(0.0, env.bot2.health)
        c["w"] += h2 <= 0 < h1
        c["hd"] += h1 - h2
        c["n"] += 1
    return start, oname, c


def evaluate(policy, games, starts=("far", "mix"), opps=OPPS, procs=16, quiet=False):
    """Win rate / HP margin per start kind (and per opponent). Returns {start: (win, hd)}."""
    jobs = [(policy, o, s, games) for s in starts for o in opps]
    with Pool(min(procs, len(jobs))) as p:
        res = {(s, o): c for s, o, c in p.imap_unordered(_eval_job, jobs)}
    out = {}
    for s in starts:
        tot = Counter()
        for o in opps:
            tot.update(res[(s, o)])
        n = tot["n"]
        out[s] = (tot["w"] / n, tot["hd"] / n)
        if quiet:
            continue
        line = " | ".join(f"{o} {res[(s, o)]['w'] / games:4.0%} ({res[(s, o)]['hd'] / games:+5.1f})"
                          for o in opps)
        print(f"{s:4s} win {tot['w'] / n:4.0%} hd {tot['hd'] / n:+5.1f} | {line}")
        mt = max(1, tot["melee_t"])
        print(f"     shots/game bow {tot['bow'] / n:.1f} xbow {tot['xbow'] / n:.1f} | melee ticks "
              f"sword {tot['sword_t'] / mt:.0%} axe {tot['axe_t'] / mt:.0%} | shield up at >= 6 "
              f"blocks (not shooting) {tot['shield_far'] / max(1, tot['far_t']):.0%}, "
              f"with no shot coming {tot['shield_calm'] / max(1, tot['calm_t']):.0%}")
    return out


# ----------------------------------------------------------------- data
class Buffer:
    """Ring buffer of (s, a taken, a teacher, r, s2, done)."""

    def __init__(self, cap):
        nb = len(SIZES)
        self.s = np.zeros((cap, DEMO_KIT_OBS_DIM), np.float32)
        self.s2 = np.zeros((cap, DEMO_KIT_OBS_DIM), np.float32)
        self.a = np.zeros((cap, nb), np.int64)
        self.ae = np.zeros((cap, nb), np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def push(self, s, a, ae, r, s2, d):
        i = self.i
        self.s[i], self.a[i], self.ae[i], self.r[i], self.s2[i], self.d[i] = s, a, ae, r, s2, d
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def extend(self, arrs):
        for row in zip(*arrs):
            self.push(*row)

    def sample(self, k):
        idx = np.random.randint(0, self.n, k)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]),
                torch.from_numpy(self.ae[idx]), torch.from_numpy(self.r[idx]).unsqueeze(1),
                torch.from_numpy(self.s2[idx]), torch.from_numpy(self.d[idx]).unsqueeze(1))


def _demo_job(args):
    seed, episodes, xp, mode, sb, fsc = args
    torch.set_num_threads(1)
    random.seed(seed)
    teacher = Teacher(mode=mode)
    env = DemoKitDuelEnv("axe", seed=seed, branching=True, xbow_preload=xp)
    rng = random.Random(seed + 1)
    opps = {o: make_opp(o, seed + 2 + i, fixed=False) for i, o in enumerate(OPPS)}
    rows = []
    for _ in range(episodes):
        opp, sticky = opps[rng.choice(OPPS)]
        env.sticky_bot2 = sticky
        obs = train_start(env, rng)
        opp.reset()
        done = False
        while not done:
            a = teacher.act(obs, env)
            obs2, r, done, info = env.step_against(a, opp)
            r += shaping(env, info, sb, fsc)
            rows.append((obs, a, a, r, obs2, float(done)))
            obs = obs2
    s, a, ae, r, s2, d = zip(*rows)
    return (np.array(s, np.float32), np.array(a, np.int64), np.array(ae, np.int64),
            np.array(r, np.float32), np.array(s2, np.float32), np.array(d, np.float32))


def collect_demos(episodes, seed, xp, path, procs=16, mode="", sb=0.0, fsc=0.0):
    if path and os.path.exists(path):
        z = np.load(path)
        print(f"[demos] loaded {path}: {len(z['r'])} transitions")
        return [z[k] for k in ("s", "a", "ae", "r", "s2", "d")]
    per = math.ceil(episodes / procs)
    t0 = time.time()
    with Pool(procs) as p:
        parts = p.map(_demo_job, [(seed * 1000 + i, per, xp, mode, sb, fsc) for i in range(procs)])
    arrs = [np.concatenate([p_[k] for p_ in parts]) for k in range(6)]
    print(f"[demos] {per * procs} teacher episodes, {len(arrs[3])} transitions, "
          f"{time.time() - t0:.0f}s")
    if path:
        np.savez(path, s=arrs[0], a=arrs[1], ae=arrs[2], r=arrs[3], s2=arrs[4], d=arrs[5])
    return arrs


# ----------------------------------------------------------------- learning
def dqfd_step(agent, batch, lam, margin):
    """One update: Double-DQN TD loss on the taken action + lam x large-margin loss toward the
    teacher's option in every branch. Returns (loss, share of states where the student's
    greedy action equals the teacher's in all branches)."""
    s, a, ae, r, s2, d = batch
    qs = agent.q(s)
    q_sa = torch.cat([q.gather(1, a[:, i:i + 1]) for i, q in enumerate(qs)], dim=1)
    with torch.no_grad():
        target = agent._targets(s2, r, d)
    loss = F.smooth_l1_loss(q_sa, target.expand_as(q_sa))
    agree = torch.ones(len(s), dtype=torch.bool)
    if lam > 0:
        m = 0.0
        for i, q in enumerate(qs):
            e = ae[:, i:i + 1]
            pad = torch.full_like(q, margin).scatter_(1, e, 0.0)
            m = m + ((q + pad).max(dim=1).values - q.gather(1, e).squeeze(1)).mean()
            agree &= q.argmax(dim=1) == e.squeeze(1)
        loss = loss + lam * m / len(qs)
    agent.opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(agent.q.parameters(), 10.0)
    agent.opt.step()
    agent.learn_steps += 1
    if agent.learn_steps % agent.target_sync == 0:
        agent.target.load_state_dict(agent.q.state_dict())
    return float(loss.item()), float(agree.float().mean())


def mixed_batch(demo, own, size, demo_ratio):
    k = size if own.n == 0 else int(round(size * demo_ratio))
    parts = [demo.sample(k)]
    if size - k > 0:
        parts.append(own.sample(size - k))
    return tuple(torch.cat(x) for x in zip(*parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=None, help="'teacher' or a student checkpoint: evaluate only")
    ap.add_argument("--games", type=int, default=40, help="eval games per opponent and start kind")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="runs/demo/dqfd")
    ap.add_argument("--init", default=TEACHER_CKPT, help="student starting weights")
    ap.add_argument("--demo-episodes", type=int, default=480)
    ap.add_argument("--demo-cache", default="runs/demo/dqfd/demos.npz")
    ap.add_argument("--xbow-preload", type=float, default=0.25)
    ap.add_argument("--pretrain-steps", type=int, default=50000)
    ap.add_argument("--episodes", type=int, default=1500, help="online episodes")
    ap.add_argument("--beta", type=float, default=0.2, help="share of online episodes the teacher plays")
    ap.add_argument("--eps", type=float, default=0.05, help="student exploration rate online")
    ap.add_argument("--lam", type=float, default=1.0, help="margin loss weight at the start")
    ap.add_argument("--lam-end", type=float, default=1.0, help="margin loss weight at the end")
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--demo-ratio", type=float, default=0.5, help="demo share of each online batch")
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--train-every", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-games", type=int, default=6)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--teacher-mode", default="",
                    help="round-2 teacher rules, e.g. 'sd,sh' (see melee_override)")
    ap.add_argument("--sword-bonus", type=float, default=0.0, help="reward per landed sword hit")
    ap.add_argument("--far-shield-cost", type=float, default=0.0,
                    help="cost per tick with the shield up at range and no shot coming")
    args = ap.parse_args()

    if args.eval:
        print(f"policy={args.eval} games={args.games} per opponent and start")
        evaluate(args.eval, args.games, procs=args.procs)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or (f"dqfd_s{args.seed}_lam{args.lam:g}-{args.lam_end:g}_b{args.beta:g}"
                       f"_ep{args.episodes}")
    ckpt = os.path.join(args.out_dir, f"{tag}.pt")
    ckpt_best = os.path.join(args.out_dir, f"{tag}_best.pt")
    log_path = os.path.join(args.out_dir, f"{tag}_eval.csv")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("episode,far_win,far_hd,mix_win,mix_hd,agree\n")

    demo = Buffer(1_000_000)
    demo.extend(collect_demos(args.demo_episodes, args.seed, args.xbow_preload, args.demo_cache,
                              args.procs, args.teacher_mode, args.sword_bonus,
                              args.far_shield_cost))
    own = Buffer(300_000)
    agent = BranchDQNAgent(DEMO_KIT_OBS_DIM, SIZES, lr=args.lr, device=torch.device("cpu"))
    agent.load(args.init)
    teacher = Teacher(mode=args.teacher_mode)

    def run_eval(label, agree):
        nonlocal best
        r = evaluate(ckpt, args.eval_games, procs=args.procs, quiet=True)
        score = (r["far"][1] + r["mix"][1]) / 2.0
        print(f"  [eval {label}] far win {r['far'][0]:.0%} hd {r['far'][1]:+.1f} | "
              f"mix win {r['mix'][0]:.0%} hd {r['mix'][1]:+.1f}", flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{label},{r['far'][0]:.4f},{r['far'][1]:.3f},{r['mix'][0]:.4f},"
                    f"{r['mix'][1]:.3f},{agree:.4f}\n")
        if score > best:
            best = score
            agent.save(ckpt_best)
            print(f"  new best {score:+.2f}", flush=True)

    best = -1e9
    t0 = time.time()
    agree_sum = agree_n = 0
    pre_agree = 0.0
    for step in range(1, args.pretrain_steps + 1):
        loss, agree = dqfd_step(agent, demo.sample(args.batch), args.lam, args.margin)
        agree_sum += agree
        agree_n += 1
        if step % 5000 == 0:
            pre_agree = agree_sum / agree_n
            print(f"pretrain {step:6d}  loss {loss:.3f}  agree {pre_agree:.1%}  "
                  f"{time.time() - t0:.0f}s", flush=True)
            agree_sum = agree_n = 0
    agent.save(ckpt)
    run_eval("pretrain", pre_agree)
    t0 = time.time()

    env = DemoKitDuelEnv("axe", seed=args.seed, branching=True, xbow_preload=args.xbow_preload)
    rng = random.Random(args.seed + 1)
    opps = {o: make_opp(o, args.seed * 100 + i, fixed=False) for i, o in enumerate(OPPS)}
    tick = 0
    agree_sum = agree_n = 0
    for ep in range(args.episodes):
        lam = args.lam + (args.lam_end - args.lam) * ep / max(1, args.episodes - 1)
        opp, sticky = opps[rng.choice(OPPS)]
        env.sticky_bot2 = sticky
        obs = train_start(env, rng)
        opp.reset()
        by_teacher = rng.random() < args.beta
        done = False
        while not done:
            ae = teacher.act(obs, env)
            if by_teacher:
                a = ae
            else:
                a = tuple(int(v) for v in agent.act(obs, greedy=True))
                agree_sum += a == ae
                agree_n += 1
                if rng.random() < args.eps:
                    b = rng.randrange(len(SIZES))
                    a = a[:b] + (rng.randrange(SIZES[b]),) + a[b + 1:]
            obs2, r, done, info = env.step_against(a, opp)
            r += shaping(env, info, args.sword_bonus, args.far_shield_cost)
            own.push(obs, a, ae, r, obs2, float(done))
            tick += 1
            if tick % args.train_every == 0:
                dqfd_step(agent, mixed_batch(demo, own, args.batch, args.demo_ratio), lam,
                          args.margin)
            obs = obs2
        if (ep + 1) % 50 == 0:
            print(f"ep {ep + 1:5d}  lam {lam:.2f}  student agrees with teacher "
                  f"{agree_sum / max(1, agree_n):.1%}  {(ep + 1) / (time.time() - t0):.2f} ep/s",
                  flush=True)
        if (ep + 1) % args.eval_every == 0:
            agent.save(ckpt)
            run_eval(ep + 1, agree_sum / max(1, agree_n))
            agree_sum = agree_n = 0
    agent.save(ckpt)
    print(f"Done. {ckpt} (best {ckpt_best}, log {log_path})")


if __name__ == "__main__":
    main()
