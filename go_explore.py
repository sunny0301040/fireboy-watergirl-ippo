"""Go-Explore archive search on forest_01: find route start states without hand-placed waypoints.

The native game replays deterministically from a fresh episode, so a cell is "returned to" by
replaying the joint action string that first reached it. Cells are coarse joint states: both
roles' positions, switch states and the moving platforms and box. Cells are picked by how rarely
they were chosen and how rarely each role's own position was seen, with a mild preference for
heights closer to that role's door; states where a role is dead or inside a liquid that kills it
are never archived. Exploration uses sticky random actions and the archive is saved as JSON.
Diverse stable cells are then picked by farthest-point sampling for training starts.
"""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path

from features import ExitRoute, ROLES, ray_distance
from firewater_env import ACTION_KEYS, KEYS, STAIR_APPROACH_ACTIONS
from workflow_utils import game_environment, new_directory

CELL_PX = 32
SWITCH_IDS = (20, 22, 25)
# Liquids that kill each role: Fireboy dies in water, Watergirl in fire, both in green goo.
DEADLY = {'fireboy': ('water', 'green'), 'watergirl': ('fire', 'green')}
HEIGHT_PREFERENCE = 1.0
# A switch state difference counts like this many pixels when spreading the starts.
SWITCH_DISTANCE = 400.
# Weight of a cell's rarely seen device state (switches, moving platforms, box) when choosing where to explore.
DEVICE_PREFERENCE = 3.0


def fast_step(env, actions):
    """Advance one joint action without encoding observations or rewards."""
    env._release()
    try:
        for group, action in zip(KEYS, actions):
            for index in ACTION_KEYS[action]:
                env.page.keyboard.down(group[index])
        result = env.page.evaluate('(n) => window.__fwEnv.advance(n)', env.action_repeat)
    finally:
        env._release(suppress=True)
    if result['ending']:
        env.page.wait_for_function("() => window.__fwEnv.error || Phaser.GAMES.find(Boolean).state.current === 'endGame'", timeout=8000)
        final = env.page.evaluate('() => window.__fwEnv.freeze()')
        return result.get('last_live') or result['snapshot'], True, final.get('success') is True
    return result['snapshot'], False, False


def safe(snapshot, route):
    """False when a role is dead or its centre is inside a liquid that kills it."""
    for role in ROLES:
        actor = snapshot['actors'][role];p = actor['body']['position']
        if actor.get('alive') is not True or actor.get('is_dead') is True:
            return False
        for kind in DEADLY[role]:
            if any(ray_distance((p['x'], p['y']), (0., 1.), polygon, 1.) == 0. for polygon in route.encoder.hazards[kind]):
                return False
    return True


def describe(snapshot, route):
    devices = {d['id']: d for d in snapshot['devices']}
    parts, info = [], {}
    for role in ROLES:
        actor = snapshot['actors'][role];p = actor['body']['position']
        parts += [int(p['x'] // CELL_PX), int(p['y'] // CELL_PX)]
        info[role] = {'x': round(p['x'], 1), 'y': round(p['y'], 1),
                      'cell': [int(p['x'] // CELL_PX), int(p['y'] // CELL_PX)],
                      'standing': route.standing_y(actor, devices) is not None}
    parts += [int(devices[i]['raw_state']) for i in SWITCH_IDS]
    parts += [int(devices[i]['body']['position']['y'] // CELL_PX) for i in (30, 33)]
    parts.append(int(devices[32]['body']['position']['x'] // CELL_PX))
    info['switches'] = {str(i): devices[i]['raw_state'] for i in SWITCH_IDS}
    return ','.join(map(str, parts)), info


def play(env, actions):
    env.reset()
    snapshot = None
    for joint in actions:
        snapshot, ended, success = fast_step(env, joint)
        if ended:
            return snapshot, True, success
    return snapshot, False, False


def survives(env, cell, route, idle_steps=10):
    """Replay a cell and hold idle; False when the episode ends or a role becomes unsafe, e.g. sinking into goo."""
    snapshot, ended, _ = play(env, [(int(a), int(b)) for a, b in zip(cell['fireboy'], cell['watergirl'])])
    for _ in range(idle_steps):
        if ended or not safe(snapshot, route):
            return False
        snapshot, ended, _ = fast_step(env, (0, 0))
    return not ended and safe(snapshot, route)


def pick_starts(cells, count, max_y=780., verify=None):
    """Farthest-point sampling over both roles' positions and the switch states among cells where both
    stand still no lower than the stair top (y <= max_y), so starts lie on the way towards the doors.
    With verify, a candidate is kept only if verify(cell) is true."""
    stable = [c for c in cells.values() if all(c['info'][role]['standing'] and c['info'][role]['y'] <= max_y for role in ROLES)]
    point = lambda c: (c['info']['fireboy']['x'], c['info']['fireboy']['y'], c['info']['watergirl']['x'], c['info']['watergirl']['y'],
                       *(SWITCH_DISTANCE * c['info']['switches'][str(i)] for i in SWITCH_IDS))
    chosen = []
    candidates = sorted(stable, key=lambda c: len(c['fireboy']))[:1]
    while stable and len(chosen) < count:
        if not chosen:
            cell = candidates[0] if candidates else None
        else:
            cell = max(stable, key=lambda c: min(math.dist(point(c), point(o)) for o in chosen))
        if cell is None:
            break
        stable.remove(cell)
        if verify is None or verify(cell):
            chosen.append(cell)
        elif not chosen:
            candidates = sorted(stable, key=lambda c: len(c['fireboy']))[:1]
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes', type=float, default=30)
    parser.add_argument('--explore-steps', type=int, default=40)
    parser.add_argument('--starts', type=int, default=8, help='How many diverse start cells to select.')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--resume', type=Path, help='Continue exploring from the cells of an existing archive.')
    parser.add_argument('--root-demo', type=Path, help='Start exploring from the end of a lift_demo.py demo.json instead of the stair start.')
    parser.add_argument('--start-max-y', type=float, default=780., help='Starts need both roles standing at y <= this.')
    parser.add_argument('--reselect', type=Path, help='Only re-pick and verify the starts of an existing archive, in place.')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    if args.reselect:
        data = json.loads(args.reselect.read_text(encoding='utf-8'))
        cells = {c['cell']: c for c in data['archive']}
        with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
            starts = pick_starts(cells, args.starts, max_y=args.start_max_y, verify=lambda c: survives(env, c, route))
        data['starts'] = [{'cell': c['cell'], 'steps': len(c['fireboy']), 'info': c['info'],
                           'fireboy': c['fireboy'], 'watergirl': c['watergirl']} for c in starts]
        data['starts_verified'] = True
        args.reselect.write_text(json.dumps(data), encoding='utf-8')
        print('Re-selected', len(starts), 'verified starts in', args.reselect.resolve(), flush=True)
        return
    out = new_directory('go_explore');path = out/'archive.json'
    door_y = {e['role']: float(e['goal_anchor']['y']) - 32. for e in level['entities'] if e['type'] == 'door'}
    if args.root_demo:
        demo = json.loads(args.root_demo.read_text(encoding='utf-8'))
        root = [(int(a), int(b)) for a, b in zip(demo['fireboy'], demo['watergirl'])];root_name = str(args.root_demo)
    else:
        root = [tuple(int(a) for a in pair) for pair in zip(*STAIR_APPROACH_ACTIONS)];root_name = 'stair_start'
    cells, log = {}, []
    role_seen = {role: {} for role in ROLES}
    device_seen = {}
    device_key = lambda cell: tuple(cell['cell'].split(',')[4:])
    if args.resume:
        for cell in json.loads(args.resume.read_text(encoding='utf-8'))['archive']:
            cells[cell['cell']] = cell
            for role in ROLES:
                position = tuple(cell['info'][role]['cell'])
                role_seen[role][position] = role_seen[role].get(position, 0) + cell['seen']
            device_seen[device_key(cell)] = device_seen.get(device_key(cell), 0) + cell['seen']
    bottom_y = None

    def weight(cell):
        novelty = 1 / math.sqrt(cell['chosen'] + 1)
        height = 0.
        for role in ROLES:
            novelty += 1 / math.sqrt(role_seen[role].get(tuple(cell['info'][role]['cell']), 0) + 1)
            span = bottom_y[role] - door_y[role]
            height += max(0., min(1., (bottom_y[role] - cell['info'][role]['y']) / span)) / len(ROLES)
        novelty += DEVICE_PREFERENCE / math.sqrt(device_seen.get(device_key(cell), 0) + 1)
        return novelty * (1 + HEIGHT_PREFERENCE * height)
    started = time.perf_counter();iterations = 0;successes = []

    def save(final=False, env=None):
        verify = (lambda c: survives(env, c, route)) if env is not None else None
        starts = pick_starts(cells, args.starts, max_y=args.start_max_y, verify=verify)
        data = {'schema_version': 'firewater.go_explore.v1', 'seed': args.seed, 'cell_px': CELL_PX,
                'root': root_name, 'iterations': iterations, 'elapsed_seconds': time.perf_counter() - started,
                'cells': len(cells), 'successes': successes, 'discoveries': log,
                'starts': [{'cell': c['cell'], 'steps': len(c['fireboy']), 'info': c['info'],
                            'fireboy': c['fireboy'], 'watergirl': c['watergirl']} for c in starts],
                'archive': list(cells.values()), 'starts_verified': env is not None, 'status': 'complete' if final else 'running'}
        path.write_text(json.dumps(data), encoding='utf-8')

    def add(actions, snapshot):
        if not safe(snapshot, route):
            return False
        key, info = describe(snapshot, route)
        device = tuple(key.split(',')[4:])
        device_seen[device] = device_seen.get(device, 0) + 1
        for role in ROLES:
            position = tuple(info[role]['cell'])
            role_seen[role][position] = role_seen[role].get(position, 0) + 1
        old = cells.get(key)
        if old:
            old['seen'] += 1
            if len(actions) < len(old['fireboy']):
                old.update(fireboy=''.join(str(a) for a, _ in actions), watergirl=''.join(str(b) for _, b in actions), info=info)
            return False
        cells[key] = {'cell': key, 'fireboy': ''.join(str(a) for a, _ in actions), 'watergirl': ''.join(str(b) for _, b in actions),
                      'info': info, 'chosen': 0, 'seen': 1, 'found_at': iterations}
        return True

    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        snapshot, ended, _ = play(env, root)
        if ended or not safe(snapshot, route):
            raise RuntimeError('The root action string ended the episode.')
        add(root, snapshot)
        # Heights are measured from the lower lane both roles share after their pools.
        bottom_y = {role: 864. for role in ROLES}
        while time.perf_counter() - started < args.minutes * 60:
            pool = list(cells.values())
            weights = [weight(c) for c in pool]
            cell = rng.choices(pool, weights)[0];cell['chosen'] += 1
            actions = [(int(a), int(b)) for a, b in zip(cell['fireboy'], cell['watergirl'])]
            snapshot, ended, _ = play(env, actions)
            if ended:
                continue
            held = [0, 0];left = [0, 0];new = 0
            for _ in range(args.explore_steps):
                for i in range(2):
                    if left[i] == 0:
                        held[i] = rng.randrange(6);left[i] = rng.randint(1, 6)
                    left[i] -= 1
                actions.append(tuple(held))
                snapshot, ended, success = fast_step(env, tuple(held))
                if ended:
                    if success:
                        successes.append({'fireboy': ''.join(str(a) for a, _ in actions), 'watergirl': ''.join(str(b) for _, b in actions)})
                        print('Level cleared at iteration', iterations, flush=True)
                    break
                if not safe(snapshot, route):
                    break
                new += add(list(actions), snapshot)
            iterations += 1
            if new:
                log.append({'iteration': iterations, 'seconds': round(time.perf_counter() - started), 'cells': len(cells)})
            if iterations % 25 == 0:
                print(f'iteration {iterations} | cells {len(cells)} | {time.perf_counter() - started:.0f}s', flush=True)
                save()
        save(final=True, env=env)
    print('Archive:', path.resolve(), flush=True)


if __name__ == '__main__':
    main()
