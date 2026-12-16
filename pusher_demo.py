"""Record a pusher-22 / platform-30 demonstration in forest_01 beyond the lever lift, one role at a time.

Pushers 20 and 22 both lower platform 30 (x 1088-1216, top y 384) to the 512 floor while pressed. The
operator holds pusher 22 on the 480 level, the rider uses platform 30 on the right. Stages, with the
other role idle:
  0. operator - stand still in the middle of pusher 22 until platform 30 is down (archive cells
                often have the operator still sliding, which releases the pusher).
  1. rider    - stand on the lowered platform 30 while the operator holds pusher 22.
  2. operator - step off pusher 22 so platform 30 carries the rider up to the 384 level.
  3. rider    - press pusher 20 on the 384 level (this lowers platform 30 again for the operator).
  4. operator - stand on platform 30, lowered by pusher 20, while the rider holds it.
  5. rider    - step off pusher 20 so platform 30 carries the operator up to the 384 level.
--extend DEMO continues a finished demo with stages 4 and 5 instead of starting from the archive. The
operator ends stage 2 back on the lowered lift (platform 33); a random search does not find its way from
there to platform 30, so stage 4 is seeded with a composed route: the operator's jump up from the lowered
lift in --climb-demo, a walk right, and then the rider's own walk to platform 30 from stages 2-3.

The seed is the shortest go_explore.py archive cell with the operator on pusher 22 and the rider on the
512 floor beside platform 30 (x 1000-1085; a role under the platform stops it and is pinned). Each stage uses lift_demo.py's greedy best-first search. The result is
written to pusher_demo_<time>/demo.json as joint action strings.
"""
from __future__ import annotations
import argparse, json, math, random
from pathlib import Path

from features import ExitRoute, ROLES
from lift_demo import search
from workflow_utils import game_environment, new_directory

PLATFORM_X = (1088., 1216.)
PUSHER_22_X = (300., 420.)
LOWERED_Y = 460.   # standing on platform 30 lowered to the 512 floor gives y ~444
RAISED_Y = 370.    # on platform 30 at its top (y 384) a role stands at y ~350
PUSHER_20 = (992., 350.)
LOWERED_PLATFORM_Y = 480.   # platform 30's centre rests near y 496 on the 512 floor
# A role standing under platform 30 stops it at y ~440 and is pinned, so the rider waits beside it.
WAIT_X = (1000., 1085.)


def state(snapshot, route):
    devices = {d['id']: d for d in snapshot['devices']}
    out = {'p20': int(devices[20]['raw_state']), 'p22': int(devices[22]['raw_state']),
           'platform_y': devices[30]['body']['position']['y']}
    for role in ROLES:
        actor = snapshot['actors'][role];p = actor['body']['position']
        out[role] = (p['x'], p['y'], route.standing_y(actor, devices) is not None)
    return out


def on_platform(s, role, max_y):
    x, y, standing = s[role]
    return standing and y < max_y and PLATFORM_X[0] < x < PLATFORM_X[1]


PUSHER_22_MIDDLE = (335., 370.)


def stage_spec(stage, operator):
    rider = 'watergirl' if operator == 'fireboy' else 'fireboy'
    if stage == 0:
        def potential(s):
            return abs(s[operator][0] - 352.) + 2. * max(0., 496. - s['platform_y']) + (0. if s['p22'] else 300.)
        return operator, potential, lambda s: (s['p22'] == 1 and s['platform_y'] > LOWERED_PLATFORM_Y and s[operator][2]
                                               and PUSHER_22_MIDDLE[0] < s[operator][0] < PUSHER_22_MIDDLE[1])
    if stage == 1:
        def potential(s):
            x, y, _ = s[rider]
            return math.dist((x, y), (1150., 444.)) + (0. if s['p22'] else 300.) + 2. * max(0., 496. - s['platform_y'])
        return rider, potential, lambda s: s['p22'] == 1 and s['platform_y'] > LOWERED_PLATFORM_Y and on_platform(s, rider, LOWERED_Y)
    if stage == 2:
        def potential(s):
            return s[rider][1] + (200. if s['p22'] else 0.) + (0. if PLATFORM_X[0] < s[rider][0] < PLATFORM_X[1] else 500.)
        return operator, potential, lambda s: s['p22'] == 0 and on_platform(s, rider, RAISED_Y)
    if stage == 3:
        def potential(s):
            return math.dist(s[rider][:2], PUSHER_20)
        return rider, potential, lambda s: s['p20'] == 1
    if stage == 4:
        def potential(s):
            x, y, _ = s[operator]
            return (math.dist((x, y), (1150., 444.)) + (0. if s['p20'] else 600.) + 2. * max(0., 496. - s['platform_y']))
        return operator, potential, lambda s: s['p20'] == 1 and s['platform_y'] > LOWERED_PLATFORM_Y and on_platform(s, operator, LOWERED_Y)
    def potential(s):
        return s[operator][1] + (200. if s['p20'] else 0.) + (0. if PLATFORM_X[0] < s[operator][0] < PLATFORM_X[1] else 500.)
    return rider, potential, lambda s: s['p20'] == 0 and on_platform(s, operator, RAISED_Y) and s[rider][2] and s[rider][1] < RAISED_Y


def compose_operator_route(env, old, climb_path):
    """Return joint actions that bring the operator of a finished demo next to platform 30 (rider idle)."""
    from go_explore import fast_step, play
    climb = json.loads(Path(climb_path).read_text(encoding='utf-8'))
    if climb['operator'] != old['operator']:
        raise SystemExit('--climb-demo must have the same operator.')
    mover = ROLES.index(old['operator']);rider = ROLES[1 - mover]
    def joint(a):
        j = [0, 0];j[mover] = int(a);return tuple(j)
    jump_from = climb['stages'][1]['steps']
    actions = ([(int(a), int(b)) for a, b in zip(old['fireboy'], old['watergirl'])] + [(0, 0)] * 14
               + [joint(a) for a in climb[old['operator']][jump_from:]])
    # The rider's walk from the 480 floor near x 440 to beside platform 30 (steps 553-650 of stages 2-3).
    walk = old[rider][553:650]
    snapshot, ended, _ = play(env, actions)
    while not ended and snapshot['actors'][old['operator']]['body']['position']['x'] < 420.:
        actions.append(joint(2));snapshot, ended, _ = fast_step(env, joint(2))
    actions += [(0, 0)] * 3 + [joint(a) for a in walk]
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', type=Path, help='go_explore.py archive.json with seed cells.')
    parser.add_argument('--extend', type=Path, help='A finished pusher demo to continue with stages 4 and 5.')
    parser.add_argument('--climb-demo', type=Path, default=Path('demonstrations/climb_fireboy_operator.json'),
                        help='With --extend: climb_demo.py output for the same operator.')
    parser.add_argument('--minutes', type=float, default=20, help='Search budget per stage.')
    parser.add_argument('--steps', type=int, default=30, help='Random steps per expansion.')
    parser.add_argument('--operator', choices=ROLES, default='fireboy', help='The role that holds pusher 22.')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    if args.extend:
        old = json.loads(args.extend.read_text(encoding='utf-8'))
        args.operator, args.archive = old['operator'], old['archive']
    rider = 'watergirl' if args.operator == 'fireboy' else 'fireboy'
    if args.extend:
        actions = 'compose'
        stages, todo = list(old['stages']), (4, 5)
    else:
        if not args.archive:
            parser.error('Give --archive or --extend.')
        actions, stages, todo = None, [], (0, 1, 2, 3)
    archive = json.loads(Path(args.archive).read_text(encoding='utf-8'))['archive'] if actions is None else []
    seeds = actions or [c for c in archive if c['info']['switches']['22'] == 1
             and PUSHER_22_X[0] < c['info'][args.operator]['x'] < PUSHER_22_X[1] and c['info'][args.operator]['standing']
             and WAIT_X[0] < c['info'][rider]['x'] < WAIT_X[1] and c['info'][rider]['y'] < 500. and c['info'][rider]['standing']]
    if not seeds:
        raise SystemExit('No archive cell has the operator on pusher 22 and the rider beside platform 30.')
    if actions is None:
        seeds = sorted(seeds, key=lambda c: len(c['fireboy']))[:5]
        actions = [[(int(a), int(b)) for a, b in zip(c['fireboy'], c['watergirl'])] for c in seeds]
    out = new_directory('pusher_demo');path = out/'demo.json'
    last = todo[-1]
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        if actions == 'compose':
            actions = [compose_operator_route(env, old, args.climb_demo)]
        for stage in todo:
            found, s = search(env, route, rng, stage, args.operator, actions, args.minutes, args.steps,
                              spec=stage_spec(stage, args.operator), state_fn=state)
            actions = [found]
            stages.append({'stage': stage, 'steps': len(found), 'state': s})
            path.write_text(json.dumps({'schema_version': 'firewater.pusher_demo.v1', 'operator': args.operator, 'rider': rider,
                'archive': str(args.archive), 'stages': stages, 'complete': stage == last,
                'fireboy': ''.join(str(a) for a, _ in found), 'watergirl': ''.join(str(b) for _, b in found)}), encoding='utf-8')
            print(f'Stage {stage} done: {len(found)} steps, {s}', flush=True)
    print('Demo:', path.resolve(), flush=True)


if __name__ == '__main__':
    main()
