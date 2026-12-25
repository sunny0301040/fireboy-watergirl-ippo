"""Play each device room's own plan and measure it with cooperation.py: what the cooperation measures read on play that
does cooperate, as a reference for the pusher-room models. Evaluation only: nothing here is used in training.

Usage (from the repository root):
  python level_evaluation/pushers/plan_control.py OUT.json [LEVELS ...] [--workers N]

LEVELS default to variants/probe_pushers and variants/train_pushers (make_sets.py); any device room or set of them works.
Every device room was generated together with a plan (device_rooms.py) and kept only when that plan, played by
device_rooms.PlanPlayer, cleared it in the game. This plays the plan again the same way (closed loop on the game state,
as device_rooms.play_plan: it stops when the plan is finished, the episode ends, or a plan step takes over 110 steps),
from a fresh reset at action_repeat 8 with a 1,200-step limit, and records per room the fields evaluate_levels.py
records (success, death, steps, door distances, the V8 return, cooperation.CooperationTracker's summary) plus the plan
step it stopped at and why. OUT.json has evaluate_levels.py's format, one episode per room, so summary.py reads it.
--workers N plays the rooms in N browsers (default 2).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0, str(ROOT))

DEFAULT = ['variants/probe_pushers', 'variants/train_pushers']
MAX_STEPS = 1200
STALL = 110  # device_rooms.play_plan's limit on one plan step


def door_px(snapshot, level, role):
    door = next(e['goal_anchor'] for e in level['entities'] if e['type'] == 'door' and e['role'] == role)
    p = snapshot['actors'][role]['body']['position']
    return math.hypot(p['x'] - door['x'], p['y'] - (door['y'] - 32))


def play(env, doc):
    from cooperation import CooperationTracker
    from device_rooms import PlanPlayer
    from features import ROLES, level_grid
    grid = level_grid(env.level)
    path = lambda s, r: grid.door_distance(r, s['actors'][r]['body']['position']['x'], s['actors'][r]['body']['position']['y'])
    _, info = env.reset();snapshot = info['snapshot']
    player = PlanPlayer(doc['plan'], doc['tiled']);tracker = CooperationTracker(env.level)
    start = {r: door_px(snapshot, env.level, r) for r in ROLES};closest = dict(start)
    path_start = {r: path(snapshot, r) for r in ROLES};path_best = dict(path_start)
    steps, episode_return, terminated, stopped = 0, 0., False, None
    while True:
        actions = player.actions(snapshot)
        if actions is None:stopped = 'plan finished without a clear';break
        _, reward, terminated, truncated, info = env.step(actions);snapshot = info['snapshot'];steps += 1
        episode_return += reward;tracker.observe(snapshot)
        for r in ROLES:
            closest[r] = min(closest[r], door_px(snapshot, env.level, r));path_best[r] = min(path_best[r], path(snapshot, r))
        if terminated:
            stopped = None if info.get('success') is True else f'died at plan step {player.k}';break
        if truncated:stopped = f'time limit at plan step {player.k}';break
        if player.age > STALL:stopped = f'stuck at plan step {player.k}';break
    success = info.get('success') is True
    actors = (snapshot or {}).get('actors') or {}
    return {'success': success, 'died': bool(terminated and not success), 'steps': steps, 'gems': info.get('gems_collected'),
            'start_door_px': {r: round(start[r]) for r in ROLES}, 'closest_door_px': {r: round(closest[r]) for r in ROLES},
            'start_path_tiles': path_start, 'closest_path_tiles': path_best, 'return': round(episode_return, 3),
            'plan_steps': len(doc['plan']), 'plan_step_reached': player.k, 'stopped': stopped,
            'cooperation': tracker.summary(success, {r: (actors.get(r) or {}).get('collected_diamonds') for r in ROLES})}


def worker(files, queue):
    from features import REWARD_V8
    from workflow_utils import game_environment, switch_level, variant_document
    left = list(files)
    while left:
        try:
            with game_environment(max_steps=MAX_STEPS, action_repeat=8, on_error=lambda *_: None, headless=True,
                                  reward_condition=REWARD_V8, level_file=left[0], observation='ego') as env:
                while left:
                    file = left[0];switch_level(env, file)
                    episode = play(env, variant_document(file))
                    queue.put((file, episode, None));left.pop(0)
        except Exception as error:
            queue.put((left.pop(0), None, f'{type(error).__name__}: {str(error)[:300]}'))


def main():
    from workflow_utils import expand_levels
    argv = sys.argv[1:];workers = 2
    if '--workers' in argv:
        i = argv.index('--workers');workers = int(argv[i + 1]);del argv[i:i + 2]
    if not argv:raise SystemExit(__doc__)
    out, files = Path(argv[0]), expand_levels(argv[1:] or DEFAULT)
    files = [f for f in files if '/droom_' in f]
    if not files:raise SystemExit('No device rooms given.')
    queue = mp.Queue();procs = [mp.Process(target=worker, args=(files[i::workers], queue)) for i in range(workers) if files[i::workers]]
    for p in procs:p.start()
    done = {}
    for n in range(len(files)):
        file, episode, error = queue.get();done[file] = (episode, error)
        e = episode or {}
        print(f'{n + 1}/{len(files)} {file}', error or
              f"cleared={e['success']} steps={e['steps']} stopped={e['stopped']} activations={e['cooperation']['activations']} "
              f"assists={e['cooperation']['assists']}", flush=True)
    for p in procs:p.join()
    levels = []
    for file in files:
        episode, error = done[file]
        entry = {'level': file, 'episodes': [episode] if episode else []}
        if error:entry['error'] = error
        levels.append(entry)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'source': 'plan', 'watergirl_source': 'plan', 'observation': None, 'episodes_per_level': 1,
                               'max_steps': MAX_STEPS, 'levels': levels}, indent=1), encoding='utf-8')
    played = [l['episodes'][0] for l in levels if l['episodes']]
    print(f'{len(played)}/{len(files)} rooms played, {sum(e["success"] for e in played)} cleared, '
          f'{sum("error" in l for l in levels)} errors; written to {out}', flush=True)


if __name__ == '__main__':
    main()
