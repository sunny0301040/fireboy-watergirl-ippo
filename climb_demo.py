"""After the lever-25 lift, bring the operator up to the 480 level too, moving one role at a time.

A lift_demo.py demonstration ends with the rider on the raised platform 33 and the operator on the 640
floor. The later devices (pusher 22, platform 30) need both roles on the 480 level. The recorded route
past the lift (pusher_fireboy_operator.json) does it like this, and so do the stages here:
  A. rider    - step off platform 33 onto the 480 floor, so the platform can go down without it.
  B. operator - turn lever 25 on again and stand on the lowered platform 33 (y ~543).
  C. operator - jump from the lowered platform up onto the 480 level.
Each stage uses lift_demo.py's greedy best-first search, seeded with the end of the lift demonstration.

Searched actions are mostly random tries, so they are used for practice starts rather than cloned:
--starts climb_*.json --starts-out FILE cuts each demonstration at the end of the lift, at each stage
boundary and every 16 steps in between, and keeps the cuts where both roles survive 10 idle steps.

Usage: python climb_demo.py demonstrations/lift_watergirl_operator.json --out demonstrations/climb_watergirl_operator.json
       python climb_demo.py --starts demonstrations/climb_*_operator.json --starts-out demonstrations/climb_practice_starts.json
"""
from __future__ import annotations
import argparse, json, math, random
from pathlib import Path

from features import ExitRoute, ROLES
from lift_demo import LIFT_X, LIFT_LOW_Y, LIFT_TOP_Y, search, state
from workflow_utils import game_environment


def on_480(s, role):
    x, y, standing = s[role]
    return standing and y < LIFT_TOP_Y


def stage_spec(stage, operator):
    rider = 'watergirl' if operator == 'fireboy' else 'fireboy'
    if stage == 'A':
        return rider, (lambda s: math.dist(s[rider][:2], (300., 444.))), (lambda s: on_480(s, rider) and s[rider][0] > 200.)
    if stage == 'B':
        def potential(s):
            return math.dist(s[operator][:2], (96., 543.)) + (0. if s['lever'] else 300.) + (0. if on_480(s, rider) else 500.)
        return operator, potential, (lambda s: s['lever'] == 1 and s[operator][2] and LIFT_X[0] < s[operator][0] < LIFT_X[1]
                                     and s[operator][1] < LIFT_LOW_Y and on_480(s, rider))
    return operator, (lambda s: s[operator][1] + (0. if on_480(s, rider) else 500.)), (lambda s: on_480(s, operator) and on_480(s, rider))


def write_starts(paths, out, every=16):
    from go_explore import survives
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    starts = []
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        for path in paths:
            demo = json.loads(Path(path).read_text(encoding='utf-8'))
            lift_end = len(json.loads(Path(demo['lift_demo']).read_text(encoding='utf-8'))['fireboy'])
            last = demo['stages'][-1]['steps']
            cuts = sorted({lift_end, *(s['steps'] for s in demo['stages'][:-1]), *range(lift_end + every, last - 8, every)})
            for cut in cuts:
                cell = {'fireboy': demo['fireboy'][:cut], 'watergirl': demo['watergirl'][:cut]}
                ok = survives(env, cell, route)
                print(path, cut, 'kept' if ok else 'dropped', flush=True)
                if ok:
                    starts.append({'demo': str(path), 'operator': demo['operator'], 'steps': cut, **cell})
    Path(out).write_text(json.dumps({'schema_version': 'firewater.go_explore.v1', 'source': 'climb_demo', 'starts': starts}, indent=1),
                         encoding='utf-8', newline='\n')
    print(len(starts), 'starts ->', out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('lift_demo', type=Path, nargs='?')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--starts', type=Path, nargs='+', help='climb_demo.py outputs to cut into practice starts.')
    parser.add_argument('--starts-out', type=Path)
    parser.add_argument('--minutes', type=float, default=20, help='Search budget per stage.')
    parser.add_argument('--steps', type=int, default=30, help='Random steps per expansion.')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.starts:
        if not args.starts_out:
            parser.error('--starts needs --starts-out.')
        return write_starts(args.starts, args.starts_out)
    if not (args.lift_demo and args.out):
        parser.error('Give a lift demonstration and --out.')
    rng = random.Random(args.seed)
    level = json.loads((Path(__file__).resolve().parent/'parsed_level'/'level_map.json').read_text(encoding='utf-8'))
    route = ExitRoute(level)
    demo = json.loads(args.lift_demo.read_text(encoding='utf-8'))
    operator = demo['operator']
    actions = [[(int(a), int(b)) for a, b in zip(demo['fireboy'], demo['watergirl'])]]
    stages = []
    with game_environment(max_steps=10**6, action_repeat=8, on_error=lambda e, d: None, headless=True) as env:
        for stage in 'ABC':
            found, s = search(env, route, rng, stage, operator, actions, args.minutes, args.steps,
                              spec=stage_spec(stage, operator), state_fn=state)
            actions = [found]
            stages.append({'stage': stage, 'steps': len(found), 'state': s})
            args.out.write_text(json.dumps({'schema_version': 'firewater.climb_demo.v1', 'operator': operator,
                'lift_demo': str(args.lift_demo), 'stages': stages, 'complete': stage == 'C',
                'fireboy': ''.join(str(a) for a, _ in found), 'watergirl': ''.join(str(b) for _, b in found)}),
                encoding='utf-8', newline='\n')
            print(f'Stage {stage} done: {len(found)} steps, {s}', flush=True)
    print('Demo:', args.out.resolve(), flush=True)


if __name__ == '__main__':
    main()
