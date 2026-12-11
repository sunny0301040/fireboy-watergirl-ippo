"""Record a lever-25 lift demonstration in forest_01, moving one role at a time.

One role (the operator) works lever 25, the other (the rider) uses platform 33. Stages, with the other role idle:
  1. operator - reach the 640 floor next to lever 25.
  2. rider    - turn lever 25 on and stand on the lowered platform 33.
  3. operator - turn lever 25 back so platform 33 carries the rider up to the 480 level.

Both roles share the stair start and the same body physics, so stages 1 and 2 are composed from
Watergirl's own routes in a go_explore.py archive (her climb to the 640 floor, and her lever-and-lift
route), replayed by whichever role needs them. A stage whose goal the composed string misses, and
stage 3, use a greedy best-first search over replayable action strings. The result is written to
lift_demo_<time>/demo.json as joint action strings.
"""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path

from features import ExitRoute, ROLES
from firewater_env import STAIR_APPROACH_ACTIONS
from go_explore import fast_step, play, safe
from workflow_utils import game_environment, new_directory

LEVER = 25
LIFT_X = (32., 160.)
TARGET_FLOOR_Y = 620.   # standing on the 640 floor gives y ~604
LIFT_LOW_Y = 580.       # Watergirl on the lowered platform stands at y ~543
LIFT_TOP_Y = 470.       # on the raised platform (top 480) she stands at y ~448


def state(snapshot, route):
    devices = {d['id']: d for d in snapshot['devices']}
    out = {'lever': int(devices[LEVER]['raw_state'])}
    for role in ROLES:
        actor = snapshot['actors'][role];p = actor['body']['position']
        out[role] = (p['x'], p['y'], route.standing_y(actor, devices) is not None)
    return out


def stage_spec(stage, operator):
    """(moving role, potential to minimise, goal test) for a stage."""
    rider = 'watergirl' if operator == 'fireboy' else 'fireboy'
    if stage == 1:
        def potential(s):
            x, y, _ = s[operator]
            return math.dist((x, y), (380., 604.)) + 200. * s['lever']
        goal = lambda s: s[operator][2] and s[operator][1] < TARGET_FLOOR_Y and 180. < s[operator][0] < 480. and s['lever'] == 0
        return operator, potential, goal
    if stage == 2:
        def potential(s):
            x, y, _ = s[rider]
            return math.dist((x, y), (96., 543.)) + (0. if s['lever'] else 300.) + math.dist(s[operator][:2], (380., 604.))
        goal = lambda s: s['lever'] == 1 and s[rider][2] and s[rider][1] < LIFT_LOW_Y and LIFT_X[0] < s[rider][0] < LIFT_X[1]
        return rider, potential, goal
    def potential(s):
        return s[rider][1] + (300. if s['lever'] else 0.) + (0. if LIFT_X[0] < s[rider][0] < LIFT_X[1] else 500.)
    goal = lambda s: s['lever'] == 0 and s[rider][2] and s[rider][1] < LIFT_TOP_Y
    return operator, potential, goal


def search(env, route, rng, stage, operator, seeds, minutes, steps, spec=None, state_fn=None):
    """Greedy best-first search for a stage; spec=(role, potential, goal) and state_fn override lift stages."""
    role, potential, goal = spec or stage_spec(stage, operator)
    state_of = state_fn or state
    mover = ROLES.index(role)
    frontier = {}
    for actions in seeds:
        snapshot, ended, _ = play(env, actions)
        if ended or not safe(snapshot, route):
            continue
        s = state_of(snapshot, route)
        if goal(s):
            return actions, s
        frontier[tuple(actions)] = {'actions': actions, 'score': potential(s), 'chosen': 0}
    if not frontier:
        raise RuntimeError(f'Stage {stage}: no usable seed.')
    started = time.perf_counter();rounds = 0
    while time.perf_counter() - started < minutes * 60:
        pool = sorted(frontier.values(), key=lambda c: c['score'] + 15. * c['chosen'])[:20]
        cell = rng.choice(pool[:5]) if rng.random() < .8 else rng.choice(pool)
        cell['chosen'] += 1
        actions = list(cell['actions'])
        snapshot, ended, _ = play(env, actions)
        if ended:
            continue
        held, left = 0, 0
        for _ in range(steps):
            if left == 0:
                held = rng.randrange(6);left = rng.randint(1, 8)
            left -= 1
            joint = [0, 0];joint[mover] = held
            actions.append(tuple(joint))
            snapshot, ended, _ = fast_step(env, tuple(joint))
            if ended or not safe(snapshot, route):
                break
            s = state_of(snapshot, route)
            if goal(s):
                print(f'Stage {stage} reached after {rounds} rounds: {s}', flush=True)
                return actions, s
            # Keep only standing states so a seed is never mid-air.
            if s[role][2] and s['watergirl' if role == 'fireboy' else 'fireboy'][2]:
                key = tuple(actions)
                frontier[key] = {'actions': list(actions), 'score': potential(s), 'chosen': 0}
        rounds += 1
        if rounds % 50 == 0:
            best = min(frontier.values(), key=lambda c: c['score'])
            print(f'stage {stage} round {rounds} | frontier {len(frontier)} | best {best["score"]:.0f} | {time.perf_counter() - started:.0f}s', flush=True)
    raise RuntimeError(f'Stage {stage} found no goal state in {minutes} minutes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='go_explore.py archive.json with seed cells.')
    parser.add_argument('--minutes', type=float, default=20, help='Search budget per stage.')
    parser.add_argument('--steps', type=int, default=30, help='Random steps per expansion.')
    parser.add_argument('--operator', choices=ROLES, default='fireboy', help='The role that works lever 25; the other rides platform 33.')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    archive = json.loads(args.archive.read_text(encoding='utf-8'))['archive']
    shortest = lambda cells: min(cells, key=lambda c: len(c['watergirl']))
    # Watergirl's own archive routes: up to the 640 floor with the lever untouched, and onto the lowered lift.
    climb = shortest([c for c in archive if c['info']['switches'][str(LEVER)] == 0 and c['info']['watergirl']['standing']
                      and c['info']['watergirl']['y'] < TARGET_FLOOR_Y and 180. < c['info']['watergirl']['x'] < 480.])
    lift = shortest([c for c in archive if c['info']['switches'][str(LEVER)] == 1 and c['info']['watergirl']['standing']
                     and c['info']['watergirl']['y'] < LIFT_LOW_Y and LIFT_X[0] < c['info']['watergirl']['x'] < LIFT_X[1]])
    root = [(int(a), int(b)) for a, b in zip(*STAIR_APPROACH_ACTIONS)]
    rider = 'watergirl' if args.operator == 'fireboy' else 'fireboy'
    def only(role, route_string):
        return [(int(a), 0) if role == 'fireboy' else (0, int(a)) for a in route_string[len(root):]]
    # The operator walks the climb while the rider waits, then the rider walks the lever-and-lift route.
    composed = root + only(args.operator, climb['watergirl']) + only(rider, lift['watergirl'])
    out = new_directory('lift_demo');path = out/'demo.json'
    stages = []
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        actions = composed
        for stage in (2, 3):
            actions, s = search(env, route, rng, stage, args.operator, [actions], args.minutes, args.steps)
            stages.append({'stage': stage, 'steps': len(actions), 'state': s})
            path.write_text(json.dumps({'schema_version': 'firewater.lift_demo.v1', 'operator': args.operator, 'rider': rider,
                'stages': stages, 'complete': stage == 3,
                'fireboy': ''.join(str(a) for a, _ in actions), 'watergirl': ''.join(str(b) for _, b in actions)}), encoding='utf-8')
    print('Demo:', path.resolve(), flush=True)


if __name__ == '__main__':
    main()
