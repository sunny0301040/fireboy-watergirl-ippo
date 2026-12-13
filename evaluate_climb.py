"""How often the lift operator also gets up to the 480 level, from the end of each lift demonstration.

Usage: python evaluate_climb.py CHECKPOINT [EPISODES_PER_START] OUT.json

Starts: the end of each lift demonstration (rider on the raised platform 33, operator on the 640 floor),
and the end of climb_demo.py stage A (rider stepped off onto the 480 floor). An episode counts as climbed
when both roles stand on the 480 level (y < 470) at the same time; each start allows at most 400 steps.
Policies are sampled (torch seed 13026).
"""
import json
import sys

import torch

from features import REWARD_V5, ExitRoute, ROLES
from ippo_core import IndependentPPO
from workflow_utils import game_environment, reset_episode

CLIMB_DEMOS = ('demonstrations/climb_fireboy_operator.json', 'demonstrations/climb_watergirl_operator.json')


def main():
    checkpoint, per, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    torch.manual_seed(13026)
    route = ExitRoute(json.load(open('parsed_level/level_map.json', encoding='utf-8')))
    pair, _ = IndependentPPO.load(checkpoint)
    rows, summary = [], {}
    with game_environment(max_steps=1200, action_repeat=8, on_error=lambda e, d: None, headless=True,
                          reward_condition=REWARD_V5) as env:
        for path in CLIMB_DEMOS:
            demo = json.load(open(path, encoding='utf-8'))
            lift_end = len(json.load(open(demo['lift_demo'], encoding='utf-8'))['fireboy'])
            for label, cut in (('lift_end', lift_end), ('rider_off', demo['stages'][0]['steps'])):
                key = f"{demo['operator']}_operator@{label}"
                group = summary.setdefault(key, {'episodes': 0, 'climbed': 0, 'operator_up': 0, 'died': 0})
                for _ in range(per):
                    observation, _ = reset_episode(env, start_actions=(demo['fireboy'][:cut], demo['watergirl'][:cut]))
                    climbed = operator_up = False
                    while True:
                        observation, _, terminated, truncated, info = env.step(pair.act(observation)[0])
                        snapshot = info['snapshot'];devices = {d['id']: d for d in snapshot['devices']}
                        up = {r: route.standing_y(snapshot['actors'][r], devices) is not None
                              and snapshot['actors'][r]['body']['position']['y'] < 470. for r in ROLES}
                        operator_up |= up[demo['operator']];climbed |= all(up.values())
                        if terminated or truncated:
                            break
                    group['episodes'] += 1;group['climbed'] += climbed;group['operator_up'] += operator_up
                    group['died'] += bool(terminated and not info.get('success'))
                    rows.append({'start': key, 'climbed': climbed, 'operator_up': operator_up, 'terminated': bool(terminated),
                                 'last': {r: [round(snapshot['actors'][r]['body']['position'][q]) for q in 'xy'] for r in ROLES}})
                    print(rows[-1], flush=True)
    print(json.dumps(summary, indent=1))
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'checkpoint': checkpoint, 'summary': summary, 'rows': rows}, f, indent=1)


if __name__ == '__main__':
    main()
