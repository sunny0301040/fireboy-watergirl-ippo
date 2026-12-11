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


def pretrain_lift(pair, env, demo_paths):
    """Clone both roles' actions from every demonstration."""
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
    fitting_started = time.perf_counter()
    metrics = {}
    for role in ROLES:
        print(f'{role} lift demonstrations: fitting {len(pooled[role])} actions.', flush=True)
        metrics[role] = fit_crossing_actions(pair, pooled[role], role=role)
    return {'method': 'behavior_cloning', 'task': 'lift_lever_25', 'demonstrations': demos,
            'collection_seconds': fitting_started - started, 'fitting_seconds': time.perf_counter() - fitting_started,
            'metrics': metrics}


def practice_starts(demo_paths):
    """Starts at each block boundary after the stair approach: operator at the lever, rider on the lowered lift."""
    starts = []
    for path in demo_paths:
        demo = load_demo(path)
        movers = blocks(demo)
        cuts = [i for i in range(STAIR_STEPS + 1, len(movers)) if movers[i] != movers[i - 1]]
        for cut in cuts:
            starts.append({'demo': str(path), 'steps': cut, 'fireboy': demo['fireboy'][:cut], 'watergirl': demo['watergirl'][:cut]})
    return starts
