"""Replay the recorded demonstrations and measure them with cooperation.py: a reference for what the cooperation
metrics report on play that does cooperate. Evaluation only: nothing here is used in training.

Usage (from the repository root): python level_evaluation/coop_diag/demo_control.py OUT_DIR [NPZ_FILE ...]

Default files: demonstrations/levels/*.npz (record_demo.py demonstrations: both roles' actions per step at
action_repeat 8, played on the keyboard or replayed from an action file). Each file is replayed from the spawn in a
fresh page with the same environment, cooperation tracker and per-episode fields as evaluate_levels.py, until its
actions run out or the episode ends. A replay can drift from the recording on levels whose physics do not replay
exactly (forest_04 differed by 5-13 px in frontier_ippo.check_replay), so each entry records whether the replay
reproduced the recorded outcome. Writes OUT_DIR/demos.json (evaluate_levels.py's format, one level entry per file)
and OUT_DIR/summary.json (per file and overall: success, lever/pusher groups, activations, assists).
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from cooperation import CooperationTracker  # noqa: E402
from features import REWARD_V8, ROLES, level_grid  # noqa: E402
from workflow_utils import game_environment  # noqa: E402


def meta_of(data):
    meta = data['meta']
    meta = meta.item() if getattr(meta, 'shape', None) == () else meta
    return json.loads(meta) if isinstance(meta, (str, bytes)) else meta


def door_distance(snapshot, level, role):
    door = next(e['goal_anchor'] for e in level['entities'] if e['type'] == 'door' and e['role'] == role)
    p = snapshot['actors'][role]['body']['position']
    return ((p['x'] - door['x']) ** 2 + (p['y'] - (door['y'] - 32)) ** 2) ** .5


def replay(path):
    data = np.load(path, allow_pickle=True)
    meta = meta_of(data)
    actions = list(zip(data['fireboy_actions'].tolist(), data['watergirl_actions'].tolist()))
    if meta.get('action_repeat', 8) != 8:
        raise ValueError(f'{path}: recorded with action_repeat {meta.get("action_repeat")}')
    with game_environment(max_steps=max(2000, len(actions) + 1), action_repeat=8, on_error=lambda e, d: None, headless=True,
                          level_file=meta['level_file'], observation='ego', reward_condition=REWARD_V8) as env:
        grid = level_grid(env.level)
        obs, info = env.reset()
        start_px = {r: door_distance(info['snapshot'], env.level, r) for r in ROLES}
        closest_px = dict(start_px)
        tile = lambda s, r: grid.door_distance(r, s['actors'][r]['body']['position']['x'], s['actors'][r]['body']['position']['y'])
        start_tiles = {r: tile(info['snapshot'], r) for r in ROLES}
        best_tiles = dict(start_tiles)
        tracker = CooperationTracker(env.level)
        steps, terminated, episode_return = 0, False, 0.
        for joint in actions:
            obs, reward, terminated, truncated, info = env.step((int(joint[0]), int(joint[1])))
            steps += 1
            episode_return += reward
            tracker.observe(info['snapshot'])
            for r in ROLES:
                closest_px[r] = min(closest_px[r], door_distance(info['snapshot'], env.level, r))
                best_tiles[r] = min(best_tiles[r], tile(info['snapshot'], r))
            if terminated or truncated:
                break
        success = info.get('success') is True
        actors = (info['snapshot'] or {}).get('actors') or {}
        episode = {'success': success, 'died': bool(terminated and not success), 'steps': steps, 'gems': info.get('gems_collected'),
                   'start_door_px': {r: round(start_px[r]) for r in ROLES}, 'closest_door_px': {r: round(closest_px[r]) for r in ROLES},
                   'start_path_tiles': start_tiles, 'closest_path_tiles': best_tiles, 'return': round(episode_return, 3),
                   'cooperation': tracker.summary(success, {r: (actors.get(r) or {}).get('collected_diamonds') for r in ROLES})}
        return meta, len(actions), episode


def main():
    out = Path(sys.argv[1])
    files = [Path(f) for f in sys.argv[2:]] or sorted((ROOT/'demonstrations'/'levels').glob('*.npz'))
    out.mkdir(parents=True, exist_ok=True)
    levels, rows = [], []
    for path in files:
        try:
            meta, recorded_steps, episode = replay(path)
        except Exception as error:
            rows.append(dict(file=path.name, error=f'{type(error).__name__}: {error}'))
            print(path.name, 'failed:', rows[-1]['error'], flush=True)
            continue
        c = episode['cooperation']
        levels.append({'level': meta['level_file'], 'demo_file': path.name, 'demo_source': meta.get('source'),
                       'episodes': [episode]})
        rows.append(dict(file=path.name, level=Path(meta['level_file']).stem, source=meta.get('source'),
                         recorded_success=meta.get('success'), recorded_steps=recorded_steps, replay_success=episode['success'],
                         replay_steps=episode['steps'], reproduced=episode['success'] == bool(meta.get('success')),
                         groups=c['device_groups'], activations=c['activations'], activations_by_role=c['activations_by_role'],
                         assists=c['assists'], assists_by_operator=c['assists_by_operator'], response_steps=c['response_steps'],
                         premature_releases=c['premature_releases'], door_arrival_gap=c['door_arrival_gap']))
        print(rows[-1], flush=True)
    good = [r for r in rows if 'error' not in r]
    with_groups = [r for r in good if r['groups']]
    overall = dict(files=len(rows), replayed=len(good), reproduced=sum(r['reproduced'] for r in good),
                   files_with_groups=len(with_groups), activations=sum(r['activations'] for r in with_groups),
                   assists=sum(r['assists'] for r in with_groups),
                   files_with_assist=sum(r['assists'] > 0 for r in with_groups))
    (out/'demos.json').write_text(json.dumps({'source': 'demonstrations', 'watergirl_source': 'demonstrations',
                                              'observation': 'ego', 'episodes_per_level': 1, 'levels': levels}, indent=1),
                                  encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(dict(overall=overall, files=rows), indent=1), encoding='utf-8')
    print('overall', overall, flush=True)
    if not good:
        raise SystemExit('No demonstration could be replayed.')


if __name__ == '__main__':
    main()
