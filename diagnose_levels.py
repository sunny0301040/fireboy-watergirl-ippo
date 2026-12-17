"""Record where a checkpoint's roles go on chosen levels, to see where and why they stall.

Usage: python diagnose_levels.py CHECKPOINT EPISODES OUT.json [--argmax] LEVEL_FILE|train|validation ...

Plays like evaluate_levels.py (2,000 steps, action_repeat 8, sampled actions unless --argmax, torch seed 13026)
and stores, per episode, both roles' body positions after every step, whether the episode ended in death, and the
map context needed to read the trace: the walking-distance map's reachable tiles and the level's devices.
summarize() turns a trace into: closest walking distance and where it was reached, the step of the last
improvement, tiles visited afterwards, and devices within three tiles of the closest point.
"""
import json
import sys

from features import ROLES, egocentric_names, level_grid
from workflow_utils import game_environment

SET_NAMES = ('train', 'validation', 'test', 'heldout')
MAX_STEPS = 2000
DEVICE_TYPES = ('lever', 'pusher', 'platform', 'box', 'lift', 'balance', 'rope', 'ball')


def summarize(grid, level, positions, role):
    """Stall statistics for one role's trace of (x, y) body centres."""
    best = float('inf');best_step = 0;best_point = positions[0] if positions else None
    for step, (x, y) in enumerate(positions):
        d = grid.door_distance(role, x, y)
        if d < best - 1e-9:best, best_step, best_point = d, step, (x, y)
    start = grid.door_distance(role, *positions[0]) if positions else float('inf')
    after = {grid.cell(x, y) for x, y in positions[best_step:]}
    r, c = grid.cell(*best_point) if best_point else (0, 0)
    near = sorted({e['type'] for e in level['entities'] if e['type'] in DEVICE_TYPES
                   and abs(e['authored_center']['x'] / grid.tile - c) <= 3 and abs(e['authored_center']['y'] / grid.tile - r) <= 3})
    return {'start_tiles': start, 'best_tiles': best, 'best_step': best_step, 'steps': len(positions),
            'best_cell': [r, c], 'best_on_model_route': bool(grid.reachable[role][r, c]),
            'cells_after_best': len(after), 'devices_near_best': near}


def main():
    args = [a for a in sys.argv[1:] if a != '--argmax'];argmax = '--argmax' in sys.argv
    source, episodes, out, names = args[0], int(args[1]), args[2], args[3:]
    sets = json.load(open('level_sets.json', encoding='utf-8'))
    files = [f for n in names for f in (sets[n] if n in SET_NAMES else [n])]
    import torch
    from ippo_core import IndependentPPO
    torch.manual_seed(13026)
    pair, _ = IndependentPPO.load(source)
    if list(pair.feature_names) != egocentric_names():raise SystemExit('diagnose_levels.py needs an ego-observation checkpoint.')
    results = []
    for file in files:
        entry = {'level': file, 'episodes': []}
        try:
            with game_environment(max_steps=MAX_STEPS, action_repeat=8, on_error=lambda e, d: None, headless=True,
                                  level_file=file, observation='ego') as env:
                grid = level_grid(env.level)
                for _ in range(episodes):
                    obs, info = env.reset();trace = {r: [] for r in ROLES}
                    def record(snapshot):
                        for r in ROLES:
                            p = snapshot['actors'][r]['body']['position'];trace[r].append((round(p['x'], 1), round(p['y'], 1)))
                    record(info['snapshot'])
                    while True:
                        obs, _, terminated, truncated, info = env.step(pair.act(obs, deterministic=argmax)[0])
                        record(info['snapshot'])
                        if terminated or truncated:break
                    success = info.get('success') is True
                    entry['episodes'].append({'success': success, 'died': bool(terminated and not success),
                        'roles': {r: summarize(grid, env.level, trace[r], r) for r in ROLES}, 'trace': trace})
        except Exception as error:
            entry['error'] = f'{type(error).__name__}: {error}'
        results.append(entry)
        print(file, len(entry['episodes']), 'episodes', entry.get('error', ''), flush=True)
        with open(out, 'w', encoding='utf-8', newline='\n') as f:
            json.dump({'source': source, 'argmax': argmax, 'episodes_per_level': episodes, 'max_steps': MAX_STEPS,
                       'levels': results}, f)


if __name__ == '__main__':
    main()
