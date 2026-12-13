"""Record a pusher-22 / platform-30 demonstration in forest_01 beyond the lever lift, one role at a time.

Pushers 20 and 22 both lower platform 30 (x 1088-1216, top y 384) to the 512 floor while pressed. The
operator holds pusher 22 on the 480 level, the rider uses platform 30 on the right. Stages, with the
other role idle:
  0. operator - stand still in the middle of pusher 22 until platform 30 is down (archive cells
                often have the operator still sliding, which releases the pusher).
  1. rider    - stand on the lowered platform 30 while the operator holds pusher 22.
  2. operator - step off pusher 22 so platform 30 carries the rider up to the 384 level.
  3. rider    - press pusher 20 on the 384 level (this lowers platform 30 again for the operator).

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
    def potential(s):
        return math.dist(s[rider][:2], PUSHER_20)
    return rider, potential, lambda s: s['p20'] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', type=Path, required=True, help='go_explore.py archive.json with seed cells.')
    parser.add_argument('--minutes', type=float, default=20, help='Search budget per stage.')
    parser.add_argument('--steps', type=int, default=30, help='Random steps per expansion.')
    parser.add_argument('--operator', choices=ROLES, default='fireboy', help='The role that holds pusher 22.')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    rider = 'watergirl' if args.operator == 'fireboy' else 'fireboy'
    archive = json.loads(args.archive.read_text(encoding='utf-8'))['archive']
    seeds = [c for c in archive if c['info']['switches']['22'] == 1
             and PUSHER_22_X[0] < c['info'][args.operator]['x'] < PUSHER_22_X[1] and c['info'][args.operator]['standing']
             and WAIT_X[0] < c['info'][rider]['x'] < WAIT_X[1] and c['info'][rider]['y'] < 500. and c['info'][rider]['standing']]
    if not seeds:
        raise SystemExit('No archive cell has the operator on pusher 22 and the rider beside platform 30.')
    seeds = sorted(seeds, key=lambda c: len(c['fireboy']))[:5]
    actions = [[(int(a), int(b)) for a, b in zip(c['fireboy'], c['watergirl'])] for c in seeds]
    out = new_directory('pusher_demo');path = out/'demo.json'
    stages = []
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        for stage in (0, 1, 2, 3):
            found, s = search(env, route, rng, stage, args.operator, actions, args.minutes, args.steps,
                              spec=stage_spec(stage, args.operator), state_fn=state)
            actions = [found]
            stages.append({'stage': stage, 'steps': len(found), 'state': s})
            path.write_text(json.dumps({'schema_version': 'firewater.pusher_demo.v1', 'operator': args.operator, 'rider': rider,
                'archive': str(args.archive), 'stages': stages, 'complete': stage == 3,
                'fireboy': ''.join(str(a) for a, _ in found), 'watergirl': ''.join(str(b) for _, b in found)}), encoding='utf-8')
            print(f'Stage {stage} done: {len(found)} steps, {s}', flush=True)
    print('Demo:', path.resolve(), flush=True)


if __name__ == '__main__':
    main()
