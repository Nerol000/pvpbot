"""Observation parity fixture for the kit policy (Phase 4).

Python (kit_env.encode_kit_obs) and Java (KitObservation.encode) must turn the same raw world
quantities into the same floats, in the same order. This script:
  1) samples raw states from real kit_env rollouts (both kits) plus random edge cases,
  2) writes them with the expected encoding to kit_obs_fixture.json,
  3) re-checks the encoder against itself and against KIT_OBS_NAMES length.

The Java mod runs the same fixture through KitObservation.encode() when the kit brain loads (if the
fixture is on the classpath) and logs the max abs difference -- it must be ~1e-6.

    python kit_obs_parity.py [out.json]
Copy the output to RL/Bot/src/main/resources/assets/pvp_bot/kit_obs_fixture.json.
"""

import json
import random
import sys

import numpy as np

import kits as K
from kit_env import KitDuelEnv, KIT_OBS_DIM, KIT_OBS_NAMES, RAW_KEYS, encode_kit_obs
from kit_opponents import KitFSM


def _jsonable(raw):
    out = {}
    for k in RAW_KEYS:
        v = raw[k]
        out[k] = float(v) if not isinstance(v, (bool, np.bool_)) else (1.0 if v else 0.0)
    return out


def sample_rollout_raws(kit, n, seed):
    env = KitDuelEnv(kit=kit, seed=seed)
    me_opp = KitFSM.champion(seed=seed)
    them = KitFSM.champion(seed=seed + 1)
    rng = random.Random(seed)
    env.reset()
    raws = []
    while len(raws) < n:
        # bot1 is driven by a KitFSM too (plus random kit actions) so states cover items/arrows.
        a = me_opp.act(env, env.bot1, env.bot2) if rng.random() < 0.8 else rng.randrange(22)
        _, _, done, _ = env.step_against(a, them)
        if rng.random() < 0.1:
            raws.append(env.raw_obs(env.bot1, env.bot2))
        if done:
            env.reset()
            me_opp.reset()
            them.reset()
    return raws


def random_raw(rng):
    item = lambda: rng.randrange(K.NUM_ITEMS)
    raw = {k: rng.uniform(-3.0, 3.0) for k in RAW_KEYS}
    raw.update({
        "look_yaw": rng.uniform(-3.2, 3.2), "o_look_yaw": rng.uniform(-3.2, 3.2),
        "pitch_deg": rng.uniform(-90, 90), "on_ground": rng.random() < 0.5,
        "fall_dist": rng.uniform(0, 6), "health": rng.uniform(0, 20), "food": rng.randrange(21),
        "saturation": rng.uniform(0, 5), "sprinting": rng.random() < 0.5, "main": item(),
        "off": item(), "charge": rng.random(), "use_item": item(), "use_ticks": rng.randrange(40),
        "blocking": rng.random() < 0.5, "shield_cd_frac": rng.random(),
        "xbow_loaded": rng.random() < 0.5, "arrows": rng.randrange(20),
        "rx": rng.uniform(-30, 30), "ry": rng.uniform(-8, 8), "rz": rng.uniform(-30, 30),
        "can_hit": rng.random() < 0.5, "o_health": rng.uniform(0, 20),
        "o_sprinting": rng.random() < 0.5, "o_on_ground": rng.random() < 0.5,
        "o_main": item(), "o_off": item(), "o_use_item": item(), "o_use_ticks": rng.randrange(40),
        "o_blocking": rng.random() < 0.5, "o_shield_cd_frac": rng.random(),
        "o_xbow_loaded": rng.random() < 0.5, "has_arrow": rng.random() < 0.5,
    })
    return raw


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "kit_obs_fixture.json"
    rng = random.Random(0)
    raws = sample_rollout_raws("sword", 40, 1) + sample_rollout_raws("axe", 80, 2)
    raws += [random_raw(rng) for _ in range(40)]
    cases = []
    for raw in raws:
        j = _jsonable(raw)
        obs = encode_kit_obs(j)
        assert obs.shape == (KIT_OBS_DIM,), obs.shape
        assert np.all(np.isfinite(obs))
        # encoding from the original (bool / int typed) raw must match the JSON-typed one
        assert np.allclose(obs, encode_kit_obs(raw), atol=1e-6)
        cases.append({"raw": j, "obs": [float(x) for x in obs]})
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"obs_names": KIT_OBS_NAMES, "raw_keys": list(RAW_KEYS), "cases": cases}, f)
    print(f"Wrote {out_path}: {len(cases)} cases, obs_dim={KIT_OBS_DIM}")


if __name__ == "__main__":
    main()
