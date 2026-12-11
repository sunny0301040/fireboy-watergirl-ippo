"""Behaviour cloning and practice starts from lift_demo.py demonstrations (lever 25 and platform 33).

A demonstration is replayed through the environment from the original start. It moves one role at a
time, so each step belongs to a block led by the role whose action is not idle. Both roles learn
the stair approach, the moving role's actions in every later block, and the rider's waiting on the
platform during the final block (while the operator works the lever back).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from features import ROLES
from firewater_env import STAIR_APPROACH_ACTIONS
from pool_demonstrations import fit_crossing_actions

IDLE = 0
STAIR_STEPS = len(STAIR_APPROACH_ACTIONS[0])


def load_demo(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 'firewater.lift_demo.v1' or not data.get('complete'):
        raise ValueError(f'{path} is not a complete lift_demo.py demonstration.')
    return data


def blocks(demo):
    """Return the mover (role index or None for the shared stair approach) of every step."""
    joint = list(zip(demo['fireboy'], demo['watergirl']))
    movers, current = [], None
    for step, (a, b) in enumerate(joint):
        if step < STAIR_STEPS:
            movers.append(None);continue
        active = [i for i, action in enumerate((int(a), int(b))) if action != IDLE]
        if len(active) == 1:
            current = active[0]
        elif len(active) == 2:
            raise ValueError('Lift demonstrations move one role at a time.')
        movers.append(current)
    return movers


def collect(env, demo):
    """Replay a demonstration from the original start and return {role: [(observation, action), ...]}."""
    observation, info = env.reset()
    if info.get('start_mode') != 'normal':
        raise RuntimeError('Lift demonstrations replay from the original start.')
    movers = blocks(demo)
    last_block_start = max(i for i, m in enumerate(movers) if i == 0 or m != movers[i - 1])
    rider = ROLES.index(demo['rider'])
    transitions = {role: [] for role in ROLES}
    for step, actions in enumerate(zip(demo['fireboy'], demo['watergirl'])):
        actions = tuple(int(a) for a in actions)
        for index, role in enumerate(ROLES):
            keep = movers[step] is None or movers[step] == index or (index == rider and step >= last_block_start)
            if keep:
                transitions[role].append((np.array(observation[role], dtype=np.float32, copy=True), actions[index]))
        observation, _, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            raise RuntimeError(f'Demonstration replay ended at step {step + 1}.')
    snapshot = info['snapshot']
    devices = {d['id']: d['raw_state'] for d in snapshot['devices']}
    rider_y = snapshot['actors'][demo['rider']]['body']['position']['y']
    if devices[25] != 0 or rider_y > 470:
        raise RuntimeError(f'Demonstration replay did not finish on the raised lift (lever {devices[25]}, rider y {rider_y:.0f}).')
    return transitions


def pretrain_lift(pair, env, demo_paths, goo_path=None):
    """Clone both roles' actions from every demonstration, plus goo_demonstrations.py jumps when goo_path is given."""
    started = time.perf_counter()
    pooled = {role: [] for role in ROLES}
    demos = []
    for path in demo_paths:
        demo = load_demo(path)
        transitions = collect(env, demo)
        for role in ROLES:
            pooled[role].extend(transitions[role])
        demos.append({'path': str(path), 'operator': demo['operator'], 'rider': demo['rider'], 'steps': len(demo['fireboy']),
                      'transitions': {role: len(transitions[role]) for role in ROLES}})
    goo = None
    if goo_path:
        from goo_demonstrations import goo_transitions
        transitions = goo_transitions(env, goo_path)
        for role in ROLES:
            pooled[role].extend(transitions[role])
        goo = {'path': str(goo_path), 'transitions': {role: len(transitions[role]) for role in ROLES}}
    fitting_started = time.perf_counter()
    metrics = {}
    for role in ROLES:
        print(f'{role} lift demonstrations: fitting {len(pooled[role])} actions.', flush=True)
        metrics[role] = fit_crossing_actions(pair, pooled[role], role=role)
    return {'method': 'behavior_cloning', 'task': 'lift_lever_25', 'demonstrations': demos, 'goo_demonstrations': goo,
            'collection_seconds': fitting_started - started, 'fitting_seconds': time.perf_counter() - fitting_started,
            'metrics': metrics}


def practice_starts(demo_paths, every=None):
    """Starts at each block boundary after the stair approach (operator at the lever, rider on the lowered
    lift); with every, also every that many steps along the route (mid-route starts)."""
    starts = []
    for path in demo_paths:
        demo = load_demo(path)
        movers = blocks(demo)
        cuts = {i for i in range(STAIR_STEPS + 1, len(movers)) if movers[i] != movers[i - 1]}
        if every:
            cuts |= set(range(STAIR_STEPS + every, len(movers) - 1, every))
        for cut in sorted(cuts):
            starts.append({'demo': str(path), 'steps': cut, 'fireboy': demo['fireboy'][:cut], 'watergirl': demo['watergirl'][:cut]})
    return starts


def main():
    """Write verified mid-route practice starts as a Go-Explore-style starts file for --explore-archive."""
    import argparse
    from features import ExitRoute
    from go_explore import fast_step, play, safe
    from workflow_utils import game_environment
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('demos', type=Path, nargs='+')
    parser.add_argument('--every', type=int, default=24, help='Steps between mid-route starts.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    kept = []
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        for start in practice_starts(args.demos, args.every):
            snapshot, ended, _ = play(env, [(int(a), int(b)) for a, b in zip(start['fireboy'], start['watergirl'])])
            for _ in range(10):
                if ended or not safe(snapshot, route):
                    break
                snapshot, ended, _ = fast_step(env, (IDLE, IDLE))
            ok = not ended and safe(snapshot, route)
            positions = {role: [round(snapshot['actors'][role]['body']['position'][k], 1) for k in ('x', 'y')] for role in ROLES}
            print(start['demo'], start['steps'], 'kept' if ok else 'dropped', positions, flush=True)
            if ok:
                kept.append({**start, 'info': positions})
    args.out.write_text(json.dumps({'schema_version': 'firewater.go_explore.v1', 'source': 'lift_demonstrations',
        'every': args.every, 'demos': [str(d) for d in args.demos], 'starts': kept}, indent=1), encoding='utf-8')
    print('Starts:', len(kept), args.out.resolve(), flush=True)


if __name__ == '__main__':
    main()
