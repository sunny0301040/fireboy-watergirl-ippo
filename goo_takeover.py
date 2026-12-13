"""Goo-jump demonstrations from the places a trained policy actually reaches.

goo_demonstrations.py jumps at a random x from a standing start, so the same state is sometimes
labelled "walk" and sometimes "jump", and arrivals by hopping up from the stairs are missing. Here the
policy plays from the stair start; whenever a role enters the corridor right of the green goo, a fixed
rule that depends only on that role's position and velocity takes over until it lands on the far side.
The partner keeps following the policy. Only safe crossings are kept.

Output (schema firewater.goo_demo.v2): each episode holds the joint action strings from the original
start and its crossings as role, first step and end step. --starts-out writes the states where the
rule took over as a Go-Explore-style starts file.

--turn-back instead corrects roles that wander back toward the goo after crossing it: on the left bank
the fixed action is "walk left" until the role has left the bank. Half of those episodes begin at the
original start and half on the stairs; each kept entry is one walk away from the goo.

--pool-back does the same for the bottom lane: once a role has crossed its own pool, it walks right
whenever it is back between its pool and the stairs (x < 1060), until it is at the stairs again.
Fireboy used to fall back into the water there, and Watergirl to walk back over the water into the fire.

Usage: python goo_takeover.py CHECKPOINT --episodes 40 --out demonstrations/goo_takeover.json
       python goo_takeover.py CHECKPOINT --turn-back --episodes 60 --out demonstrations/goo_turn_back.json
       python goo_takeover.py CHECKPOINT --pool-back --episodes 80 --out demonstrations/pool_back.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from features import ExitRoute, REWARD_V5, ROLES
from firewater_env import STAIR_APPROACH_ACTIONS

LEFT, RIGHT, LEFT_JUMP = 1, 2, 4
ENTRY_X, ENTRY_Y = (928., 1060.), (640., 700.)
TAKEOFF_X = 985.        # a running jump from further right lands in the goo
LAST_WALK_X = 925.      # walking past this point leaves the ledge
STEP_SECONDS = 8 / 60
CORRIDOR_Y = 669.       # a role standing on the corridor
GRAVITY = 1000.
MAX_CROSSING_STEPS = 30
BANK_X, BANK_Y = (600., 800.), (555., 682.)    # left bank of the goo, and just over its edge
MAX_STARTS = 60
STAIRS_X = 1060.                                    # foot of the stairs, right of both pools
POOL_BACK_X = {'fireboy': 992., 'watergirl': 736.}  # right edge of each role's own pool
LOWER_LANE_Y = 740.


def motion(snapshot, role, route):
    actor = snapshot['actors'][role]
    p, v = actor['body']['position'], actor['body']['velocity']
    devices = {d['id']: d for d in snapshot['devices']}
    return p['x'], p['y'], v['x'], v['y'], route.standing_y(actor, devices) is not None


def entered(x, y):
    return ENTRY_X[0] < x < ENTRY_X[1] and ENTRY_Y[0] < y < ENTRY_Y[1]


def landed(x, y):
    return x < 760. and y < 672.


def lands_at(x, y, vx, vy):
    """Ballistic x at which an airborne role comes down to corridor height."""
    return x + vx * (-vy + math.sqrt(vy * vy + 2. * GRAVITY * max(0., CORRIDOR_Y - y))) / GRAVITY


def rule(x, y, vx, vy, standing):
    """Walk left, take off in the last safe stretch, hold jump while rising, then keep moving left.
    A hop from the stairs that would come down in the goo is braked to land on the corridor."""
    walked_x = x + max(-285., vx - 90.) * STEP_SECONDS
    last_chance = walked_x < LAST_WALK_X
    if standing:
        return LEFT_JUMP if last_chance or (x <= TAKEOFF_X and vx < -200.) else LEFT
    if x > LAST_WALK_X + 10. and 765. < lands_at(x, y, vx, vy) < LAST_WALK_X:
        return RIGHT
    if vy < 0. and x < TAKEOFF_X and y < 640.:
        return LEFT_JUMP
    # About to touch down with no room for another walking step: jump on landing.
    return LEFT_JUMP if y > 650. and x > 900. and last_chance else LEFT


def play_episode(pair, env, route, max_steps):
    from workflow_utils import reset_episode
    observation, _ = reset_episode(env, start_on_stairs=True)
    snapshot = env._last_live
    joint = [(int(a), int(b)) for a, b in zip(*STAIR_APPROACH_ACTIONS)]
    active, crossings, failed = {}, [], []
    for _ in range(max_steps):
        actions = list(pair.act(observation)[0])
        for index, role in enumerate(ROLES):
            state = motion(snapshot, role, route)
            if role not in active and entered(*state[:2]):
                active[role] = {'role': role, 'start': len(joint), 'entry': [round(v) for v in state[:4]]}
            if role in active:
                actions[index] = rule(*state)
        joint.append(tuple(actions))
        observation, _, terminated, truncated, info = env.step(tuple(actions))
        snapshot = info['snapshot']
        for role in list(active):
            x, y = motion(snapshot, role, route)[:2]
            actor = snapshot['actors'][role]
            if terminated and (actor.get('alive') is not True or actor.get('is_dead')):
                failed.append({**active.pop(role), 'end_x': round(x)})
            elif landed(x, y):
                crossings.append({**active.pop(role), 'end': len(joint)})
            elif len(joint) - active[role]['start'] > MAX_CROSSING_STEPS:
                failed.append({**active.pop(role), 'end_x': round(x)})
        if terminated or truncated or len({c['role'] for c in crossings}) == 2:
            break
    end = max((c['end'] for c in crossings), default=0)
    return {'fireboy': ''.join(str(a) for a, _ in joint[:end]), 'watergirl': ''.join(str(b) for _, b in joint[:end]),
            'crossings': crossings}, failed


def on_bank(x, y):
    return BANK_X[0] < x < BANK_X[1] and BANK_Y[0] < y < BANK_Y[1]


def near_pools(role, x, y):
    return POOL_BACK_X[role] < x < STAIRS_X and y > LOWER_LANE_Y


def walked_off(kind, x, y):
    """Where a turn-back walk ends."""
    return x >= STAIRS_X if kind == 'pool_back' else x <= BANK_X[0]


def play_turn_back(pair, env, route, max_steps, from_stairs, kind='turn_back'):
    """Like play_episode, but a fixed rule walks a role away from a hazard it has already passed:
    left off the goo's left bank (kind 'turn_back'), or right back to the stairs once its own pool is crossed ('pool_back')."""
    from workflow_utils import reset_episode
    observation, _ = reset_episode(env, start_on_stairs=from_stairs)
    snapshot = env._last_live
    joint = [(int(a), int(b)) for a, b in zip(*STAIR_APPROACH_ACTIONS)] if from_stairs else []
    active, walks, failed, crossed = {}, [], [], set()
    for _ in range(max_steps):
        actions = list(pair.act(observation)[0])
        for index, role in enumerate(ROLES):
            state = motion(snapshot, role, route)
            if kind == 'pool_back':
                start = role in crossed and near_pools(role, *state[:2])
            else:
                # A role still flying over from the right is the crossing rule's business until it is past the goo.
                start = on_bank(*state[:2]) and (state[0] < 760. or state[2] > 0.)
            if role not in active and start:
                active[role] = {'role': role, 'start': len(joint), 'entry': [round(v) for v in state[:4]]}
            if role in active:
                actions[index] = RIGHT if kind == 'pool_back' else LEFT
        joint.append(tuple(actions))
        observation, _, terminated, truncated, info = env.step(tuple(actions))
        snapshot = info['snapshot']
        crossed |= {role for role, flag in zip(ROLES, ('fireboy_water_crossed', 'watergirl_lava_crossed')) if info.get(flag)}
        for role in list(active):
            x, y = motion(snapshot, role, route)[:2]
            actor = snapshot['actors'][role]
            if terminated and (actor.get('alive') is not True or actor.get('is_dead')):
                failed.append({**active.pop(role), 'end_x': round(x)})
            elif walked_off(kind, x, y):
                walks.append({**active.pop(role), 'end': len(joint)})
            elif len(joint) - active[role]['start'] > MAX_CROSSING_STEPS:
                failed.append({**active.pop(role), 'end_x': round(x)})
        if terminated or truncated:
            break
    dead = [r for r in ROLES if terminated and (snapshot['actors'][r].get('alive') is not True or snapshot['actors'][r].get('is_dead'))]
    print('   ends', len(joint), [(r, *(round(v) for v in motion(snapshot, r, route)[:2])) for r in ROLES], 'dead', dead, flush=True)
    end = max((c['end'] for c in walks), default=0)
    return {'fireboy': ''.join(str(a) for a, _ in joint[:end]), 'watergirl': ''.join(str(b) for _, b in joint[:end]),
            'crossings': walks}, failed


def takeover_transitions(env, data):
    """Replay every episode and return {role: [(observation, action), ...]} of its crossings."""
    import numpy as np
    pooled = {role: [] for role in ROLES}
    for number, episode in enumerate(data['episodes']):
        first = min(c['start'] for c in episode['crossings'])
        from workflow_utils import reset_episode
        observation, _ = reset_episode(env, start_actions=(episode['fireboy'][:first], episode['watergirl'][:first]))
        if len(episode['fireboy']) - first >= env._episode_step_limit:    # replayed starts are capped at 400 steps
            env._episode_step_limit = env.max_steps
        for step in range(first, len(episode['fireboy'])):
            actions = (int(episode['fireboy'][step]), int(episode['watergirl'][step]))
            for c in episode['crossings']:
                if c['start'] <= step < c['end']:
                    pooled[c['role']].append((np.array(observation[c['role']], dtype=np.float32, copy=True),
                                              actions[ROLES.index(c['role'])]))
            observation, _, terminated, truncated, info = env.step(actions)
            for c in episode['crossings']:
                p = info['snapshot']['actors'][c['role']]['body']['position']
                if data.get('kind') == 'route':    # whole demonstrated route segments: replay must just not end early
                    done = True
                else:
                    done = walked_off(data['kind'], p['x'], p['y']) if data.get('kind') in ('turn_back', 'pool_back') else landed(p['x'], p['y'])
                if step + 1 == c['end'] and not done:
                    raise RuntimeError(f'Goo takeover replay differs (episode {number}, {c["role"]}).')
            if (terminated or truncated) and step + 1 < len(episode['fireboy']):
                raise RuntimeError(f'Goo takeover replay ended early (episode {number}).')
    return pooled


def main():
    from ippo_core import IndependentPPO
    from workflow_utils import game_environment
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--episodes', type=int, default=40)
    parser.add_argument('--max-steps', type=int, default=390)
    parser.add_argument('--turn-back', action='store_true', help='Demonstrate walking away from the left bank instead of the jump.')
    parser.add_argument('--pool-back', action='store_true', help='Demonstrate walking back to the stairs after crossing a pool.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--starts-out', type=Path)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.turn_back and args.pool_back:
        parser.error('Choose --turn-back or --pool-back.')
    kind = 'turn_back' if args.turn_back else 'pool_back' if args.pool_back else 'jump'
    random.seed(args.seed);torch.manual_seed(args.seed)
    episodes, failures, started = [], [], time.perf_counter()
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True, reward_condition=REWARD_V5) as env:
        route = ExitRoute(env.level)
        pair, _ = IndependentPPO.load(args.checkpoint)
        for number in range(args.episodes):
            episode, failed = (play_turn_back(pair, env, route, args.max_steps, bool(number % 2) and kind == 'turn_back', kind)
                               if kind != 'jump' else play_episode(pair, env, route, args.max_steps))
            failures += failed
            if episode['crossings']:
                episodes.append(episode)
            print(number, 'crossed', [(c['role'], c['entry'], c['end'] - c['start']) for c in episode['crossings']], 'failed', failed, flush=True)
    kept = sum(len(e['crossings']) for e in episodes)
    args.out.write_text(json.dumps({'schema_version': 'firewater.goo_demo.v2', 'checkpoint': str(args.checkpoint), 'seed': args.seed, 'kind': kind,
        'seconds': round(time.perf_counter() - started), 'failed_crossings': failures, 'episodes': episodes}, indent=1), encoding='utf-8', newline='\n')
    print(f'Crossings kept {kept}, failed {len(failures)} ->', args.out.resolve(), flush=True)
    if args.starts_out:
        starts = [{'role': c['role'], 'steps': c['start'], 'entry': c['entry'], 'fireboy': e['fireboy'][:c['start']],
                   'watergirl': e['watergirl'][:c['start']]} for e in episodes for c in e['crossings']]
        if kind != 'jump' and len(starts) > MAX_STARTS:
            starts = random.sample(starts, MAX_STARTS)
        args.starts_out.write_text(json.dumps({'schema_version': 'firewater.go_explore.v1', 'source': 'goo_takeover',
            'starts': starts}, indent=1), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
