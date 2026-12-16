"""How often each role crosses its own pool from the original start, over many short episodes.

Usage: python evaluate_pools.py CHECKPOINT [EPISODES] [OUT.json]
Episodes stop once both roles crossed, someone died, or after 150 joint steps. Sixty full episodes
cannot tell a 95% crossing rate from an 88% one; a few hundred of these can.
"""
import json
import sys

import torch

from features import REWARD_V5, ROLES
from ippo_core import IndependentPPO
from workflow_utils import game_environment, reset_episode

STEPS = 150


def main():
    checkpoint = sys.argv[1]
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    crossed = {role: 0 for role in ROLES}
    both = died = 0
    torch.manual_seed(3000)
    pair, _ = IndependentPPO.load(checkpoint)
    with game_environment(max_steps=2000, action_repeat=8, on_error=lambda e, d: None, headless=True,
                          reward_condition=REWARD_V5) as env:
        for number in range(episodes):
            observation, _ = reset_episode(env, seed=3000 + number)
            for _ in range(STEPS):
                observation, _, terminated, truncated, info = env.step(pair.act(observation)[0])
                done = [bool(info[f]) for f in ('fireboy_water_crossed', 'watergirl_lava_crossed')]
                if terminated or truncated or all(done):
                    break
            for role, value in zip(ROLES, done):
                crossed[role] += value
            both += all(done)
            died += bool(terminated) and not all(done)
    result = {'checkpoint': checkpoint, 'episodes': episodes, 'max_steps': STEPS, 'crossed': crossed,
              'both_crossed': both, 'died_before_both_crossed': died}
    print(json.dumps(result))
    if len(sys.argv) > 3:
        with open(sys.argv[3], 'w', encoding='utf-8', newline='\n') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
