"""Green-goo jump demonstrations on the 704 corridor, for behaviour cloning and practice starts.

The green goo (x 768-928) kills both roles. Policies trained so far mostly walk straight left into
it; the lift demonstrations jump over it once per role. This script varies that moment: it replays a
lift demonstration up to where one role stands on the corridor right of the goo, walks that role
to a random spot (x 985-1045), optionally lets it stop, then crosses with a scripted controller
(walk left, left-jump at a random x in 935-985, keep moving left in the air) while the other role
waits. Only crossings that land safely left of the goo are kept.

Output (schema firewater.goo_demo.v1): every sample holds the joint action strings of the whole
replay, the step its crossing starts and the crossing role. The start states before each crossing
are also written as a Go-Explore-style starts file for --explore-archive.

Usage: python goo_demonstrations.py DEMO.json... --per-point 16 --out demonstrations/goo_jumps.json
       --starts-out demonstrations/goo_practice_starts.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from features import ExitRoute, ROLES
from lift_demonstrations import blocks, load_demo

IDLE, LEFT, RIGHT, LEFT_JUMP = 0, 1, 2, 4
GOO_X = (768., 928.)
CORRIDOR_Y = (640., 700.)   # standing on the corridor gives y ~669
LANDED_X = 760.
WALK_RANGE = (985., 1045.)   # the corridor slopes down to the stairs past x ~1060
JUMP_RANGE = (935., 985.)
CROSSING_STEPS = 24


def load_goo(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 'firewater.goo_demo.v1' or not data.get('samples'):
        raise ValueError(f'{path} is not a goo_demonstrations.py file.')
    return data


def position(snapshot, role):
    p = snapshot['actors'][role]['body']['position']
    return p['x'], p['y']


def on_corridor(snapshot, role, route):
    devices = {d['id']: d for d in snapshot['devices']}
    x, y = position(snapshot, role)
    return CORRIDOR_Y[0] < y < CORRIDOR_Y[1] and route.standing_y(snapshot['actors'][role], devices) is not None


def approach_points(env, demo, route):
    """Steps where a role, while it is the one moving, first stands on the corridor right of the goo."""
    from go_explore import fast_step
    movers = blocks(demo)
    env.reset()
    points, done = [], set()
    for step, (a, b) in enumerate(zip(demo['fireboy'], demo['watergirl'])):
        if step and movers[step] is not None and movers[step] not in done:
            role = ROLES[movers[step]]
            if on_corridor(snapshot, role, route) and position(snapshot, role)[0] > WALK_RANGE[0]:
                points.append((step, role));done.add(movers[step])
        snapshot, ended, _ = fast_step(env, (int(a), int(b)))
        if ended:
            raise RuntimeError(f'Demonstration replay ended at step {step + 1}.')
    return points


def joint(role, action):
    return (action, IDLE) if role == 'fireboy' else (IDLE, action)


def cross(env, role, route, jump_x, observation, snapshot, record=None):
    """Run the scripted crossing; return its actions if the role lands left of the goo, else None."""
    actions, airborne = [], 0
    for _ in range(CROSSING_STEPS):
        x, _ = position(snapshot, role)
        standing = on_corridor(snapshot, role, route)
        if standing and x < LANDED_X:
            return actions
        if standing:
            action, airborne = (LEFT if x > jump_x else LEFT_JUMP), 0
        else:
            airborne += 1
            action = LEFT_JUMP if airborne <= 3 else LEFT
        if record is not None:
            record.append((np.array(observation[role], dtype=np.float32, copy=True), action))
        actions.append(action)
        observation, _, terminated, truncated, info = env.step(joint(role, action))
        snapshot = info['snapshot']
        if terminated or truncated:
            return None
    return None


def generate(env, route, demo_path, demo, step, role, rng):
    """One perturbed approach plus scripted crossing, or None if it fails."""
    from workflow_utils import reset_episode
    prefix = list(zip(demo['fireboy'][:step], demo['watergirl'][:step]))
    observation, _ = reset_episode(env, start_actions=(demo['fireboy'][:step], demo['watergirl'][:step]))
    snapshot = env._last_live
    target = rng.uniform(*WALK_RANGE)
    approach = []
    for _ in range(16):
        x, _ = position(snapshot, role)
        if abs(x - target) < 12:
            break
        action = LEFT if x > target else RIGHT
        approach.append(action)
        observation, _, terminated, truncated, info = env.step(joint(role, action))
        snapshot = info['snapshot']
        if terminated or truncated:
            return None
    # Stop for a while half of the time, so crossings start both still and moving.
    waits = rng.randint(1, 4) if rng.random() < .5 else 0
    for _ in range(waits):
        approach.append(IDLE)
        observation, _, terminated, truncated, info = env.step((IDLE, IDLE))
        snapshot = info['snapshot']
        if terminated or truncated:
            return None
    if not on_corridor(snapshot, role, route) or position(snapshot, role)[0] < WALK_RANGE[0] - 20:
        return None
    jump_x = rng.uniform(*JUMP_RANGE)
    crossing = cross(env, role, route, jump_x, observation, snapshot)
    if crossing is None:
        return None
    full = prefix + [joint(role, a) for a in approach + crossing]
    return {'demo': str(demo_path), 'role': role, 'prefix_steps': step, 'record_from': step + len(approach),
            'jump_x': round(jump_x, 1), 'start_x': round(position(snapshot, role)[0], 1),
            'fireboy': ''.join(str(a) for a, _ in full), 'watergirl': ''.join(str(b) for _, b in full)}


def collect(env, sample, route):
    """Replay a sample up to its crossing and return the crossing role's (observation, action) pairs."""
    from workflow_utils import reset_episode
    cut = sample['record_from']
    observation, _ = reset_episode(env, start_actions=(sample['fireboy'][:cut], sample['watergirl'][:cut]))
    snapshot = env._last_live
    role = sample['role'];index = ROLES.index(role)
    record = []
    crossing = cross(env, role, route, sample['jump_x'], observation, snapshot, record)
    expected = [int(a) for a in (sample['fireboy'], sample['watergirl'])[index][cut:]]
    if crossing != expected:
        raise RuntimeError(f'Goo sample replay differs ({sample["demo"]} step {cut}).')
    return record


def goo_transitions(env, path):
    """Each role's (observation, action) pairs from one or more goo_demonstrations.py or goo_takeover.py files."""
    if isinstance(path, (list, tuple)):
        files = [goo_transitions(env, p) for p in path]
        return {role: [pair for f in files for pair in f[role]] for role in ROLES}
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') == 'firewater.goo_demo.v2':
        from goo_takeover import takeover_transitions
        return takeover_transitions(env, data)
    route = ExitRoute(env.level)
    pooled = {role: [] for role in ROLES}
    for sample in load_goo(path)['samples']:
        pooled[sample['role']].extend(collect(env, sample, route))
    return pooled


def main():
    from workflow_utils import game_environment
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('demos', type=Path, nargs='+', help='lift_demo.py demo.json files.')
    parser.add_argument('--per-point', type=int, default=16, help='Kept crossings per role per demonstration.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--starts-out', type=Path, help='Also write the pre-crossing states as practice starts.')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    samples, tried, started = [], 0, time.perf_counter()
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        for path in args.demos:
            demo = load_demo(path)
            for step, role in approach_points(env, demo, route):
                kept = 0
                while kept < args.per_point:
                    tried += 1
                    if tried > 6 * args.per_point * 2 * len(args.demos):
                        raise RuntimeError('Too many failed goo crossings.')
                    sample = generate(env, route, path, demo, step, role, rng)
                    print(path.name, role, step, 'kept' if sample else 'failed',
                          sample and {k: sample[k] for k in ('start_x', 'jump_x', 'record_from')}, flush=True)
                    if sample:
                        samples.append(sample);kept += 1
        for sample in samples[:2]:
            collect(env, sample, route)   # replay check
    args.out.write_text(json.dumps({'schema_version': 'firewater.goo_demo.v1', 'seed': args.seed,
        'demos': [str(d) for d in args.demos], 'attempts': tried, 'seconds': round(time.perf_counter() - started),
        'samples': samples}, indent=1), encoding='utf-8')
    print(f'Samples: {len(samples)} of {tried} attempts ->', args.out.resolve(), flush=True)
    if args.starts_out:
        starts = [{'demo': s['demo'], 'role': s['role'], 'steps': s['record_from'],
                   'fireboy': s['fireboy'][:s['record_from']], 'watergirl': s['watergirl'][:s['record_from']]} for s in samples]
        args.starts_out.write_text(json.dumps({'schema_version': 'firewater.go_explore.v1', 'source': 'goo_demonstrations',
            'starts': starts}, indent=1), encoding='utf-8')
        print('Starts:', len(starts), args.starts_out.resolve(), flush=True)


if __name__ == '__main__':
    main()
