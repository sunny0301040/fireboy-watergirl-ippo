"""Record where a checkpoint's roles go on chosen levels, to see where and why they stall.

Usage: python diagnose_levels.py CHECKPOINT EPISODES OUT.json [--argmax] [--no-trace] LEVEL_FILE|train|validation|variants/NAME ...

Plays like evaluate_levels.py (the checkpoint's own observation and step limit, else 2,000; action_repeat 8,
sampled actions unless --argmax, torch seed 13026)
and stores, per episode, both roles' body positions after every step, whether the episode ended in death, and the
map context needed to read the trace: the walking-distance map's reachable tiles and the level's devices.
summarize() turns a trace into: closest walking distance and where it was reached, the step of the last
improvement, tiles visited afterwards, devices within three tiles of the closest point, and the lever/pusher ->
platform groups within STALL_TILES tiles of it, each marked with whether the episode ever switched it on
(cooperation.CooperationTracker). A role that died also gets the cell where it died. --no-trace drops the
per-step positions from OUT.json (the summaries stay).
"""
import json
import sys

from cooperation import CooperationTracker
from features import ROLES, level_grid, observation_of
from workflow_utils import expand_levels, game_environment

MAX_STEPS = 2000
DEVICE_TYPES = ('lever', 'pusher', 'platform', 'box', 'lift', 'balance', 'rope', 'ball', 'pulley', 'hanging', 'window', 'fan')
STALL_TILES = 5


def groups_near(grid, level, cell, activated):
    """Lever/pusher -> platform groups with a member within STALL_TILES of cell: {group: switched on?}."""
    r, c = cell;out = {}
    for e in level['entities']:
        g = (e.get('properties') or {}).get('group')
        if g is None or e['type'] not in ('lever', 'pusher', 'platform'):continue
        if abs(e['authored_center']['x'] / grid.tile - c) <= STALL_TILES and abs(e['authored_center']['y'] / grid.tile - r) <= STALL_TILES:
            out[str(g)] = str(g) in activated
    return out


def summarize(grid, level, positions, role, activated=()):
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
            'cells_after_best': len(after), 'devices_near_best': near,
            'groups_near_best': groups_near(grid, level, (r, c), {str(g) for g in activated})}


def main():
    flags = {'--argmax', '--no-trace'};args = [a for a in sys.argv[1:] if a not in flags]
    argmax = '--argmax' in sys.argv;keep_trace = '--no-trace' not in sys.argv
    source, episodes, out, files = args[0], int(args[1]), args[2], expand_levels(args[3:])
    import torch
    from ippo_core import IndependentPPO
    torch.manual_seed(13026);torch.set_num_threads(1)
    pair, data = IndependentPPO.load(source)
    observation = observation_of(pair.feature_names)
    max_steps = int((data.get('run_config') or {}).get('max_steps') or MAX_STEPS)
    results = []
    for file in files:
        entry = {'level': file, 'episodes': []}
        try:
            with game_environment(max_steps=max_steps, action_repeat=8, on_error=lambda e, d: None, headless=True,
                                  level_file=file, observation=observation) as env:
                grid = level_grid(env.level)
                tracker_groups = CooperationTracker(env.level).groups
                entry['groups'] = {str(g): {'controllers': len(v['controllers']), 'platforms': len(v['platforms'])}
                                   for g, v in tracker_groups.items()}
                entry['devices'] = sorted({e['type'] for e in env.level['entities'] if e['type'] in DEVICE_TYPES})
                for _ in range(episodes):
                    obs, info = env.reset();trace = {r: [] for r in ROLES};tracker = CooperationTracker(env.level)
                    dead = {r: None for r in ROLES}
                    def record(snapshot):
                        for r in ROLES:
                            a = snapshot['actors'][r];p = a['body']['position']
                            trace[r].append((round(p['x'], 1), round(p['y'], 1)))
                            if a.get('alive') is False and dead[r] is None:dead[r] = list(grid.cell(p['x'], p['y']))
                    record(info['snapshot'])
                    while True:
                        obs, _, terminated, truncated, info = env.step(pair.act(obs, deterministic=argmax)[0])
                        record(info['snapshot']);tracker.observe(info['snapshot'])
                        if terminated or truncated:break
                    success = info.get('success') is True
                    coop = tracker.summary(success, {r: None for r in ROLES})
                    episode = {'success': success, 'died': bool(terminated and not success), 'steps': len(trace['fireboy']) - 1,
                               'groups_activated': [str(g) for g in coop['groups_activated']],
                               'assists': coop['assists'], 'death_cell': dead,
                               'roles': {r: summarize(grid, env.level, trace[r], r, coop['groups_activated']) for r in ROLES}}
                    if keep_trace:episode['trace'] = trace
                    entry['episodes'].append(episode)
        except Exception as error:
            entry['error'] = f'{type(error).__name__}: {error}'
        results.append(entry)
        print(file, len(entry['episodes']), 'episodes', entry.get('error', ''), flush=True)
        with open(out, 'w', encoding='utf-8', newline='\n') as f:
            json.dump({'source': source, 'observation': observation, 'argmax': argmax, 'episodes_per_level': episodes,
                       'max_steps': max_steps, 'levels': results}, f)


if __name__ == '__main__':
    main()
