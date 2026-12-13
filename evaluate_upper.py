"""How far the policies get from the later-stage Go-Explore starts (384 level, the 252 tunnel, the top-left ledge).

Usage: python evaluate_upper.py CHECKPOINT EPISODES_PER_START OUT.json ARCHIVE [ARCHIVE ...]

For every selected start of each go_explore.py archive the policies play at most 400 steps (sampled,
torch seed 13026). Recorded per episode: the start's height, each role's best standing height, whether
a role stood on the ledge (y < 200), on the door floor (y < 200 and x > 384), and a level success.
"""
import json
import sys

import torch

from features import REWARD_V5, ExitRoute, ROLES
from ippo_core import IndependentPPO
from workflow_utils import game_environment, reset_episode

LEDGE_Y = 200.
DOOR_FLOOR_X = 384.


def main():
    checkpoint, per, out, archives = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    torch.manual_seed(13026)
    route = ExitRoute(json.load(open('parsed_level/level_map.json', encoding='utf-8')))
    pair, _ = IndependentPPO.load(checkpoint)
    rows, summary = [], {}
    with game_environment(max_steps=1200, action_repeat=8, on_error=lambda e, d: None, headless=True,
                          reward_condition=REWARD_V5) as env:
        for path in archives:
            starts = json.load(open(path, encoding='utf-8'))['starts']
            group = summary.setdefault(path, {'episodes': 0, 'died': 0, 'success': 0, 'gained_height': 0,
                                              'on_ledge': 0, 'on_door_floor': 0})
            for number, start in enumerate(starts):
                start_y = {r: start['info'][r]['y'] for r in ROLES}
                for _ in range(per):
                    observation, _ = reset_episode(env, start_actions=(start['fireboy'], start['watergirl']))
                    best = dict(start_y);ledge = door_floor = False
                    while True:
                        observation, _, terminated, truncated, info = env.step(pair.act(observation)[0])
                        snapshot = info['snapshot'];devices = {d['id']: d for d in snapshot['devices']}
                        for r in ROLES:
                            p = snapshot['actors'][r]['body']['position']
                            if route.standing_y(snapshot['actors'][r], devices) is not None:
                                best[r] = min(best[r], p['y'])
                                ledge |= p['y'] < LEDGE_Y;door_floor |= p['y'] < LEDGE_Y and p['x'] > DOOR_FLOOR_X
                        if terminated or truncated:
                            break
                    success = bool(info.get('success'))
                    gained = any(best[r] < start_y[r] - 40. for r in ROLES)
                    group['episodes'] += 1;group['died'] += bool(terminated and not success);group['success'] += success
                    group['gained_height'] += gained;group['on_ledge'] += ledge;group['on_door_floor'] += door_floor
                    rows.append({'archive': path, 'start': number, 'start_y': start_y, 'best_y': {r: round(best[r]) for r in ROLES},
                                 'gained_height': gained, 'on_ledge': ledge, 'on_door_floor': door_floor, 'success': success,
                                 'terminated': bool(terminated)})
                    print(rows[-1], flush=True)
    print(json.dumps(summary, indent=1))
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'checkpoint': checkpoint, 'summary': summary, 'rows': rows}, f, indent=1)


if __name__ == '__main__':
    main()
