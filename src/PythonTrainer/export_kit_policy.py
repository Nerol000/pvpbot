"""Export a kit DQN checkpoint (train_dqn.py --kit sword|axe) to the JSON the Java mod loads
(KitNeuralBrain). Same layer format as export_weights.py plus the kit spec (obs/action names) so
the mod can refuse a policy whose inputs don't match its KitObservation.

    python export_kit_policy.py runs/study1/dqn_early/dqn_sword_champion_s0_ep5000_best.pt sword [policy_kit.json]

Copy the result to RL/Bot/src/main/resources/assets/pvp_bot/policy_kit.json.
"""

import json
import sys

import torch

from dqn import QNetwork
from kit_env import KIT_OBS_DIM, KIT_NUM_ACTIONS, kit_spec


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ckpt_path, kit_name = sys.argv[1], sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else "policy_kit.json"

    net = QNetwork(KIT_OBS_DIM, KIT_NUM_ACTIONS)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu")["q"])
    net.eval()
    layers = [{"w": m.weight.detach().tolist(), "b": m.bias.detach().tolist()}
              for m in net.net if isinstance(m, torch.nn.Linear)]
    payload = {"obs_dim": KIT_OBS_DIM, "actions": KIT_NUM_ACTIONS, "layers": layers,
               **kit_spec(kit_name)}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Wrote {out_path}  (kit={kit_name}, obs_dim={KIT_OBS_DIM}, actions={KIT_NUM_ACTIONS})")
    print("Copy it to: RL/Bot/src/main/resources/assets/pvp_bot/policy_kit.json")


if __name__ == "__main__":
    main()
