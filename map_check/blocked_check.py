"""Check, with ego_obs_v2.LiveEgoEnv, a mechanism that observation_check.py --live could not move because another body
blocks it: take the blocking body out of the physics world, move the mechanism, and check the observation.

Usage: python map_check/blocked_check.py [LEVEL DEVICE BLOCKER]    (default: forest_24_1 105 106)

observation_check.py --live moved 520 of the 48 forest levels' 521 mechanisms. The one it could not move is
forest_24_1's seesaw 105: its bar rests on the ground on one side and box 106 touches it. This script uses
observation_check.Checker unchanged (the same reset, ground truth, per-move evaluation and verdict) and runs:
  rest     - the bodies touching the device's dynamic bodies at the start, and its joint;
  control  - the device's usual pokes (observation_check's, one fresh episode each) with the blocker in place;
  release  - the blocker taken out, 6 idle steps judged, then 40 more idle steps traced;
  moves    - the blocker taken out and 20 steps to settle, then the same pokes one after another, each followed by 10
             traced steps and judged, with 20 more steps to settle in between.
Judged is what observation_check judges for a move: the body the observation reads follows the real body, the ray
shapes match the real fixtures, and next to the device the observation changes (device slots or rays) when only this
device's record changes; features.py's observation is measured at the same spot for comparison. Traced is every step's
real pose of each dynamic body against the observation's, and the ray shape error.
The blocker is taken out through the physics engine, as a test device only: in play it has to be moved away first.
Needs map_check/web/ (python map_check/collect_web.py). Nothing in parsed_level/ is written.
Output: map_check/results/observation_live_blocked/<level>_<device>.json
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import observation_check as oc  # noqa: E402  (puts the repository root on sys.path)

PROBE = (HERE / 'blocked_probe.js').read_text(encoding='utf-8')
OUT = HERE / 'results' / 'observation_live_blocked'
SETTLE, RELEASE_TRACE, MOVE_TRACE = 20, 40, 10


def idle(c, n):
    snapshot = None
    for _ in range(n):
        _, _, term, trunc, info = c.env.step((0, 0))
        if term or trunc:
            raise RuntimeError(f'the episode ended (terminated={term}, truncated={trunc})')
        snapshot = info['snapshot']
    return snapshot


def dynamic(truth, device):
    return [b for b in truth[device].get('bodies', []) if b['type'] == 2]


def angles(truth, device):
    return [round(b['angle'], 4) for b in dynamic(truth, device)]


def observation_change(c, device, snap0, snap1, xy):
    """Inputs that change at xy when only the device's record changes: ego_obs_v2's and features.py's observation."""
    d1 = {d['id']: d for d in snap1['devices']}
    mix = copy.deepcopy(snap0)
    mix['devices'] = [d1[device] if d['id'] == device else d for d in mix['devices']]
    out = {}
    for name, enc in (('ego_obs_v2', c.enc), ('features.py', c.base_enc)):
        def at(snapshot):
            s = copy.deepcopy(snapshot)
            body = s['actors']['fireboy']['body']
            body['position'] = {'x': xy[0], 'y': xy[1]}
            body['velocity'] = {'x': 0., 'y': 0.}
            return enc.encode(s, 'fireboy', 1.0)
        changed = [n for n, u, v in zip(enc.names, at(snap0), at(mix)) if abs(float(u) - float(v)) > 1e-4]
        out[name] = {'device_slots': sum(n.startswith('device_near') for n in changed),
                     'rays': sum(n.startswith('ray_') for n in changed)}
    return out


def judge(c, device, snap0, t0, snap1, t1):
    moved = c.evaluate(snap0, t0, snap1, t1)
    row = next((m for m in moved if m['id'] == device), None)
    out = {'angles': [angles(t0, device), angles(t1, device)], 'moved': row is not None,
           'others_moved': [[m['type'], m['id'], m['moved_px']] for m in moved if m['id'] != device]}
    if row:
        out.update(row=row, problems=oc.verdict(row))
        if row.get('observer'):
            out['observation_change'] = observation_change(c, device, snap0, snap1, row['observer'])
    return out


def trace_step(c, device, snapshot, truth):
    d = next(x for x in snapshot['devices'] if x['id'] == device)
    bodies = []
    for real in dynamic(truth, device):
        seen = c.body_of(d, real['path'])
        row = {'path': real['path'], 'real_angle': round(real['angle'], 4)}
        if seen:
            row['observed_angle'] = None if seen.get('angle_rad') is None else round(seen['angle_rad'], 4)
            row['position_error_px'] = round(math.hypot(seen['position']['x'] - real['x'], seen['position']['y'] - real['y']), 2)
            if row['observed_angle'] is not None:
                a = seen['angle_rad'] - real['angle']
                row['angle_error_rad'] = round(abs(math.atan2(math.sin(a), math.cos(a))), 4)
        bodies.append(row)
    shapes = c.enc_polys(device, snapshot)
    return {'bodies': bodies, 'ray_shape_error_px': oc.bbox_error(shapes, oc.true_polys(truth[device])) if shapes else None}


def worst(trace):
    """Largest errors over a trace (None where the observation has no such value)."""
    def top(values):
        values = [v for v in values if v is not None]
        return max(values) if values else None
    rows = [b for t in trace for b in t['bodies']]
    return {'position_error_px': top(b.get('position_error_px') for b in rows),
            'angle_error_rad': top(b.get('angle_error_rad') for b in rows),
            'ray_shape_error_px': top(t['ray_shape_error_px'] for t in trace),
            'observed_every_step': all('position_error_px' in b for b in rows)}


def traced(c, device, n):
    trace, snapshot = [], None
    for _ in range(n):
        snapshot = idle(c, 1)
        trace.append(trace_step(c, device, snapshot, c.truth()))
    return snapshot, trace


def check(page, filename, device, blocker):
    c = oc.Checker(page, filename, live=True)
    c.env.max_steps = 200  # room to settle and trace (observation_check's own episodes are 16 steps)
    sp = {s['id']: s for s in c.specs}
    if device not in sp or blocker not in sp:
        raise SystemExit(f'{c.stem} has no device {device if device not in sp else blocker}.')
    t_start = time.time()
    snap, truth = c.fresh()
    rest = {r['id']: r for r in c.at_rest(snap, truth)}
    pokes = next((a for a in c.pokes(truth) if a[0].get('entity', {}).get('id') == device), None)
    if not pokes:
        raise SystemExit(f'observation_check has no poke for {c.stem} device {device}.')
    describe = lambda poke: {k: v for k, v in poke.items() if k != 'entity'}  # noqa: E731
    inspect = lambda: page.evaluate(PROBE, {'op': 'inspect', 'device': sp[device]})  # noqa: E731
    remove = lambda: page.evaluate(PROBE, {'op': 'remove', 'device': sp[device], 'blocker': sp[blocker]})  # noqa: E731
    report = {'level': c.stem, 'device': [rest[device]['type'], device], 'blocker': [rest[blocker]['type'], blocker],
              'rest': {'device': rest[device], 'blocker': rest[blocker], 'inspect': inspect()}}

    report['control'] = []
    for poke in pokes:
        snap0, t0 = c.fresh()
        applied = page.evaluate(oc.PROBE, {'op': 'poke', 'poke': poke})
        snap1 = idle(c, oc.STEPS)
        report['control'].append({'poke': describe(poke), 'applied': applied, **judge(c, device, snap0, t0, snap1, c.truth())})

    snap0, t0 = c.fresh()
    removed = remove()
    snap1 = idle(c, oc.STEPS)
    release = {'removed': removed, **judge(c, device, snap0, t0, snap1, c.truth())}
    _, release['trace'] = traced(c, device, RELEASE_TRACE)
    release['worst'] = worst(release['trace'])
    release['after'] = inspect()
    report['release'] = release

    c.fresh()
    report['moves_removed'] = remove()
    snap = idle(c, SETTLE)
    report['settled'] = inspect()
    report['moves'] = []
    for poke in pokes:
        snap0, t0 = snap, c.truth()
        applied = page.evaluate(oc.PROBE, {'op': 'poke', 'poke': poke})
        snap1, trace = traced(c, device, MOVE_TRACE)
        move = {'poke': describe(poke), 'applied': applied, **judge(c, device, snap0, t0, snap1, c.truth()),
                'trace': trace, 'worst': worst(trace)}
        report['moves'].append(move)
        snap = idle(c, SETTLE)
    report['seconds'] = round(time.time() - t_start, 1)
    c.env.close()
    return report


def main():
    ap = argparse.ArgumentParser(description='Move a blocked mechanism after taking its blocker out, and check ego_obs_v2.')
    ap.add_argument('level', nargs='?', default='forest_24_1')
    ap.add_argument('device', nargs='?', type=int, default=105)
    ap.add_argument('blocker', nargs='?', type=int, default=106)
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright
    files = {Path(f).stem: f for f in oc.menu_order()}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        r = check(page, files[args.level], args.device, args.blocker)
        browser.close()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{args.level}_{args.device}.json'
    path.write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('rest:', json.dumps(r['rest']['inspect'], ensure_ascii=False))
    for k in r['control']:
        print('control', k['poke'], 'angles', k['angles'], 'moved', k['moved'], 'others', k['others_moved'])
    rel = r['release']
    print('release', 'angles', rel['angles'], 'moved', rel['moved'], 'worst', rel['worst'])
    for m in r['moves']:
        print('move', m['poke'], 'angles', m['angles'], 'moved', m['moved'], 'problems', m.get('problems'),
              'change', m.get('observation_change'), 'worst', m['worst'])
    print('written', path, f"({r['seconds']} s)")


if __name__ == '__main__':
    main()
