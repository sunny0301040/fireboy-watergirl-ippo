"""Check, level by level in the real web game, that every mechanism that moves shows up in the training observation.

The observation checked is the 354-value 'ego' observation (features.EgocentricEncoder) built from the live snapshot of
firewater_state_reader.js, exactly as FirewaterEnv builds it for training. Moving mechanisms can only reach it through
  * device slots: the 4 nearest devices with a body the reader can read (offset, velocity, raw state, type; no angle);
  * rays: 8 directions x 4 channels; the solid channel adds the captured fixtures of platform/box/boxheavy/hanging,
    posed by the reader's body position and angle.
(The 9x7 tile window is the static ground only.)

For each level: reset through FirewaterEnv on map_check/web/runtime/<level>.json (nothing in parsed_level/ is written),
read every device's Box2D bodies directly (obs_probe.js 'truth'), then poke each mechanism the way play would:
flip a lever, stand a character on a button, push a box or ball, tip a seesaw, pull a pulley, swing a hanging platform
(a group with no switch that responds is switched directly). The game then runs 6 idle steps (48 frames).
Every mechanism that moved is checked:
  reader   - the reader's body for it moved like the real body (position within 3 px; angle within 0.05 rad);
  rays     - its ray shapes match its real fixtures (bounding box within 4 px), or it is missing from the rays;
  seen     - seen from a free spot next to it, the observation changed (device slots or rays) when only this device's
             record changes, and whether rays computed from its real fixtures would have changed.
Output: map_check/results/observation/<level>.json; --summary writes results/observation_summary.json and .md

--live checks ego_obs_v2.LiveEgoEnv instead (the same 354 names; pulley, hanging, seesaw, ball and window read live):
the body a device has in the observation is the reader's, else its live part (the one that moved, or the part the
encoder would take); its ray shapes are its live fixtures, and for a device not read live (a fan) the static solids
the encoder adds (static_parts.js). Every snapshot met is also encoded by features.py's EgocentricEncoder for both
roles, and the level's report says where the two differ ('identity', with the static parts and the grid tiles they
made solid).
Output: results/observation_live/<level>.json, results/observation_live_summary.json and .md
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
OUT = HERE / 'results' / 'observation'
OUT_LIVE = HERE / 'results' / 'observation_live'
PROBE = (HERE / 'obs_probe.js').read_text(encoding='utf-8')
STEPS = 6
MOVE_PX, MOVE_RAD = 3.0, 0.05
SHAPE_TOL = 4.0
# mechanisms a character stands on or is blocked by: these should be in the rays
SOLID_KINDS = ('platform', 'box', 'boxheavy', 'ball', 'pulley', 'hanging', 'roman', 'window', 'wind')
LOOSE = ('box', 'boxheavy', 'ball', 'pulley', 'hanging', 'roman')


def menu_order():
    return [f['filename'] for t in json.loads((HERE / 'web' / 'temples.json').read_text(encoding='utf-8')) for f in t['levels']]


def spec(e):
    return {'id': e['id'], 'type': e['type'], 'x': e['authored_center']['x'], 'y': e['authored_center']['y'],
            'group': (e.get('properties') or {}).get('group')}


def circle(c, r, n=12):
    return [(c['x'] + r * math.cos(2 * math.pi * k / n), c['y'] + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def true_polys(tr):
    """Colliding fixtures of a device's bodies, as polygons in map px (circles as 12-gons)."""
    out = []
    for b in tr.get('bodies', []):
        for f in b['fixtures']:
            if f['sensor'] or f['category'] == 0:continue
            if f['vertices']:out.append([(p['x'], p['y']) for p in f['vertices']])
            elif f['center'] and f['radius']:out.append(circle(f['center'], f['radius']))
    return out


def bbox(polys):
    xs = [x for q in polys for x, _ in q];ys = [y for q in polys for _, y in q]
    return (min(xs), max(xs), min(ys), max(ys)) if xs else None


def bbox_error(a, b):
    a, b = bbox(a), bbox(b)
    return None if a is None or b is None else round(max(abs(u - v) for u, v in zip(a, b)), 1)


def motion(t0, t1):
    """Largest move of any of a device's bodies between two truth readings: (px, rad, index of that body)."""
    px = rad = 0.0;k_px = k_rad = None
    for i, (a, b) in enumerate(zip(t0.get('bodies', []), t1.get('bodies', []))):
        d = math.hypot(b['x'] - a['x'], b['y'] - a['y']);w = abs(math.atan2(math.sin(b['angle'] - a['angle']), math.cos(b['angle'] - a['angle'])))
        if d > px:px, k_px = d, i
        if w > rad:rad, k_rad = w, i
    return px, rad, (k_px if px >= MOVE_PX or k_rad is None else k_rad)


def group_of(name):
    head = name.split('.')[0]
    if head.startswith('tile_'):return 'grid_' + name.split('.')[1]
    return 'device_slots' if head.startswith('device_near') else 'rays' if head.startswith('ray_') else head


class Checker:
    def __init__(self, page, filename, live=False):
        if live:
            from ego_obs_v2 import LiveEgoEnv as Env
        else:
            from firewater_env import FirewaterEnv as Env
        from workflow_utils import URL, open_forest_level, wait_level_ready
        import features
        self.F = features
        self.stem = Path(filename).stem
        page.goto(URL, wait_until='domcontentloaded');open_forest_level(page, filename);wait_level_ready(page)
        self.page = page
        self.env = Env(page, level_path=HERE / 'web' / 'runtime' / f'{self.stem}.json', action_repeat=8,
                       max_steps=STEPS + 10, observation='ego')
        self.level = self.env.level;self.enc = self.env.encoder
        self.live = live
        self.base_enc = features.make_encoder(self.level, 'ego') if live else None
        self.identity = {'live_ids': list(getattr(self.enc, 'live_ids', ())),
                         'static_parts': [[x['id'], x['type'], x['path']] for x in (getattr(self.enc, 'static_parts', None) or [])],
                         'static_tiles': [list(t) for t in getattr(self.enc, 'static_tiles', [])],
                         'snapshots': 0, 'max_abs_diff': 0.0, 'differing': {}}
        self.ents = [e for e in self.level['entities'] if e.get('layer') == 'Objects']
        self.specs = [spec(e) for e in self.ents]
        self.names = self.enc.names

    def body_of(self, d, path=None, at=None):
        """The body a device has in the observation: the reader's, else (--live) its live part with that path, or the
        part the encoder would take seen from at (default: the device's anchor)."""
        if d.get('body'):return d['body']
        if not self.live or not d.get('live_parts'):return None
        from ego_obs_v2.encoder import slot_part
        part = next((q for q in d['live_parts'] if q['path'] == path), None) if path else None
        a = d['anchor_position']
        part = part or slot_part(d, at or (a['x'], a['y']))
        return part and {'position': part['position'], 'velocity': part['velocity'], 'angle_rad': part['angle_rad']}

    def compare(self, snapshot):
        """--live: where the live observation differs from features.py's on this snapshot (both roles, where they are)."""
        if not self.live:return
        idt = self.identity
        for role in self.F.ROLES:
            a, b = self.base_enc.encode(snapshot, role, 1.0), self.enc.encode(snapshot, role, 1.0)
            idt['snapshots'] += 1;d = np.abs(a.astype(np.float64) - b.astype(np.float64))
            idt['max_abs_diff'] = max(idt['max_abs_diff'], float(d.max()))
            for n in (n for n, x in zip(self.names, d) if x > 0):
                g = group_of(n);idt['differing'][g] = idt['differing'].get(g, 0) + 1

    def truth(self):
        return {t['id']: t for t in self.page.evaluate(PROBE, {'op': 'truth', 'entities': self.specs})}

    def fresh(self):
        _, info = self.env.reset()
        self.compare(info['snapshot'])
        return info['snapshot'], self.truth()

    def enc_polys(self, eid, snapshot):
        """The ray polygons features.py builds for one device (its own _moving_solids, restricted to that device)."""
        if self.live and eid in self.enc.live_ids:
            from ego_obs_v2.encoder import polygons
            d = next(d for d in snapshot['devices'] if d['id'] == eid)
            return [[(p['x'], p['y']) for p in poly] for poly in polygons(d)]
        if self.live and eid not in self.enc.moving_solid_ids:  # a device ego_obs_v2 shows by its static solids (fan)
            fixed = [q for x in (self.enc.static_parts or []) if x['id'] == eid for q in x['polygons']]
            if fixed:return [[(p['x'], p['y']) for p in poly] for poly in fixed]
        if eid not in self.enc.moving_solid_ids:return None
        sub = copy.copy(self.enc);sub.moving_solid_ids = (eid,)
        if self.live:sub.live_ids = ();sub.static_polys = []  # only this device: LiveEgoEncoder adds every live device's and static polygons
        devices = {d['id']: d for d in snapshot['devices']}
        return [[(p['x'], p['y']) for p in poly] for poly in sub._moving_solids(devices)]

    def inside_any(self, x, y, polys):
        return any(self.F.ray_distance((x, y), (1., 0.), [{'x': a, 'y': b} for a, b in q], 1.) == 0. for q in polys)

    def observer(self, tr0, tr1, truth_all, k=None):
        """A free spot next to the device (outside the ground and every mechanism), before and after; with k, next to
        its body k (the one that moved: a pulley's two platforms can be a whole level apart)."""
        pts = [(b['x'], b['y']) for t in (tr0, tr1) for b in t.get('bodies', [])]
        if k is not None and k < min(len(tr0.get('bodies', [])), len(tr1.get('bodies', []))):
            pts = [(t['bodies'][k]['x'], t['bodies'][k]['y']) for t in (tr0, tr1)]
        cx = sum(x for x, _ in pts) / len(pts);cy = sum(y for _, y in pts) / len(pts)
        ground = [[(p['x'], p['y']) for p in q] for q in self.enc.solids]
        mech = [q for t in truth_all for q in true_polys(t)]
        W, H = self.enc.width, self.enc.height
        for dx, dy in ((0, -64), (0, -96), (-80, -32), (80, -32), (-96, 0), (96, 0), (0, -140), (-60, 60), (60, 60), (0, 64)):
            x, y = cx + dx, cy + dy
            if 16 < x < W - 16 and 16 < y < H - 16 and not self.inside_any(x, y, ground) and not self.inside_any(x, y, mech):return x, y
        return None

    def encode_at(self, snapshot, xy):
        s = copy.deepcopy(snapshot);b = s['actors']['fireboy']['body']
        b['position'] = {'x': xy[0], 'y': xy[1]};b['velocity'] = {'x': 0., 'y': 0.}
        return self.enc.encode(s, 'fireboy', 1.0)

    def ideal_rays(self, truth_all, xy):
        polys = [[{'x': a, 'y': b} for a, b in q] for q in [[(p['x'], p['y']) for p in s] for s in self.enc.solids] +
                 [q for t in truth_all for q in true_polys(t)]]
        out = []
        for k in range(8):
            d = (math.cos(k * math.pi / 4), math.sin(k * math.pi / 4))
            out.append(min((self.F.ray_distance(xy, d, p, self.enc.ray_limit) for p in polys), default=self.enc.ray_limit))
        return out

    def at_rest(self, snapshot, truth):
        """Pose of every device as the reader and the rays see it at the start, against the real bodies."""
        devices = {d['id']: d for d in snapshot['devices']};rows = []
        for e in self.ents:
            d, tr = devices[e['id']], truth[e['id']];b = self.body_of(d)
            row = {'id': e['id'], 'type': e['type'], 'group': (e.get('properties') or {}).get('group'),
                   'bound': d['bound'], 'reader_body': bool(b), 'raw_state': d.get('raw_state'),
                   'real_bodies': [(x['path'], x['type']) for x in tr.get('bodies', [])]}
            if b and tr.get('bodies'):
                near = min(tr['bodies'], key=lambda x: math.hypot(x['x'] - b['position']['x'], x['y'] - b['position']['y']))
                row['reader_reads'] = near['path']
                row['reader_position_error_px'] = round(math.hypot(near['x'] - b['position']['x'], near['y'] - b['position']['y']), 2)
            ep = self.enc_polys(e['id'], snapshot)
            row['in_rays'] = ep is not None and len(ep) > 0
            if row['in_rays']:row['ray_shape_error_px'] = bbox_error(ep, true_polys(tr))
            rows.append(row)
        return rows

    def pokes(self, truth):
        out = [];switched = set()
        for e, sp in zip(self.ents, self.specs):
            tr = truth[e['id']];dyn = [b for b in tr.get('bodies', []) if b['type'] == 2]
            if e['type'] == 'lever':out.append([{'kind': 'lever', 'entity': sp}])
            elif e['type'] == 'pusher':
                btn = next((b for b in tr.get('bodies', []) if b['path'] == 'button'), None)
                if btn:
                    top = min(p['y'] for f in btn['fixtures'] for p in f['vertices']) if btn['fixtures'] else btn['y']
                    out.append([{'kind': 'press', 'entity': sp, 'role': 'fireboy', 'x': btn['x'], 'y': top - motion_feet() - 2}])
            elif e['type'] in LOOSE and dyn:
                if e['type'] == 'roman':
                    a = dyn[0]['angle'];w = -3.0 if a > 0 else 3.0
                    out.append([{'kind': 'kick', 'entity': sp, 'w': w}, {'kind': 'kick', 'entity': sp, 'w': -w}])
                elif e['type'] == 'pulley':
                    out.append([{'kind': 'kick', 'entity': sp, 'each': [{'vy': 150}, {'vy': -150}]},
                                {'kind': 'kick', 'entity': sp, 'each': [{'vy': -150}, {'vy': 150}]}])
                else:
                    out.append([{'kind': 'kick', 'entity': sp, 'vx': 160}, {'kind': 'kick', 'entity': sp, 'vx': -160}])
        return out

    def groups_to_switch(self, moved_ids):
        """Groups with devices that never moved through a switch poke: switched directly."""
        out = []
        for e in self.ents:
            g = (e.get('properties') or {}).get('group')
            if e['type'] in ('platform', 'window', 'wind') and e['id'] not in moved_ids and g is not None and g not in out:out.append(g)
        return [[{'kind': 'group', 'group': g}] for g in out]

    def run_poke(self, alternatives):
        for poke in alternatives:
            snap0, t0 = self.fresh()
            applied = self.page.evaluate(PROBE, {'op': 'poke', 'poke': poke})
            info, term, steps = {'snapshot': snap0}, False, 0
            for _ in range(STEPS):
                _, _, term, trunc, info = self.env.step((0, 0));steps += 1
                if term or trunc:break
            snap1, t1 = info['snapshot'], self.truth()
            self.compare(snap1)
            moved = self.evaluate(snap0, t0, snap1, t1)
            own = poke['entity']['id'] if 'entity' in poke else None  # another device settling (a lever arm) is not this poke working
            if (any(m['id'] == own for m in moved) if own is not None else moved) or poke is alternatives[-1]:
                return {'poke': {k: v for k, v in poke.items() if k != 'entity'} | ({'device': poke['entity']['id']} if 'entity' in poke else {}),
                        'applied': applied, 'steps': steps, 'level_ended': bool(term), 'moved': moved}

    def evaluate(self, snap0, t0, snap1, t1):
        d0 = {d['id']: d for d in snap0['devices']};d1 = {d['id']: d for d in snap1['devices']};rows = []
        names = self.names
        for e in self.ents:
            i = e['id'];px, rad, k = motion(t0[i], t1[i])
            state_changed = d0[i].get('raw_state') != d1[i].get('raw_state')
            if px < MOVE_PX and rad < MOVE_RAD and not state_changed:continue
            k = k or 0;bodies0, bodies1 = t0[i].get('bodies') or [{}], t1[i].get('bodies') or [{}]
            a, b = bodies0[k], bodies1[k]
            row = {'id': i, 'type': e['type'], 'moved_px': round(px, 1), 'turned_rad': round(rad, 3), 'moving_body': a.get('path'),
                   'state_before': d0[i].get('raw_state'), 'state_after': d1[i].get('raw_state'), 'state_changed': state_changed,
                   'only_state': px < MOVE_PX and rad < MOVE_RAD}
            r0, r1 = self.body_of(d0[i], a.get('path')), self.body_of(d1[i], a.get('path'))
            if r0 and r1:
                near = min(range(len(t0[i]['bodies'])), key=lambda j: math.hypot(t0[i]['bodies'][j]['x'] - r0['position']['x'], t0[i]['bodies'][j]['y'] - r0['position']['y']))
                ta, tb = t0[i]['bodies'][near], t1[i]['bodies'][near]
                dx = (r1['position']['x'] - r0['position']['x']) - (tb['x'] - ta['x']);dy = (r1['position']['y'] - r0['position']['y']) - (tb['y'] - ta['y'])
                row['reader_reads'] = ta['path']
                row['reader_position_error_px'] = round(math.hypot(dx, dy), 2)
                # the reader follows the moving part if the body it reads is the one that moved (or moved as much)
                row['reader_follows_motion'] = math.hypot(tb['x'] - ta['x'], tb['y'] - ta['y']) >= px - MOVE_PX and row['reader_position_error_px'] < MOVE_PX
                if rad >= MOVE_RAD and 'angle' in b and r0.get('angle_rad') is not None and r1.get('angle_rad') is not None:
                    row['reader_angle_error_rad'] = round(abs((r1['angle_rad'] - r0['angle_rad']) - (b['angle'] - a['angle'])), 3)
            else:
                row['reader_follows_motion'] = False;row['reader_reads'] = None
            ep = self.enc_polys(i, snap1)
            row['in_rays'] = ep is not None and len(ep) > 0
            if row['in_rays']:row['ray_shape_error_px'] = bbox_error(ep, true_polys(t1[i]))
            xy = self.observer(t0[i], t1[i], list(t1.values()), k if e['type'] == 'pulley' else None)
            row['observer'] = [round(xy[0]), round(xy[1])] if xy else None
            if xy:
                # only this device's change: the start snapshot with its record (and nothing else) taken from the end
                mix = copy.deepcopy(snap0);mix['devices'] = [d1[i] if d['id'] == i else d for d in mix['devices']]
                o0, o1 = self.encode_at(snap0, xy), self.encode_at(mix, xy)
                changed = [n for n, u, v in zip(names, o0, o1) if abs(float(u) - float(v)) > 1e-4]
                row['obs_changed'] = {'device_slots': sum(n.startswith('device_near') for n in changed),
                                      'rays': sum(n.startswith('ray_') for n in changed),
                                      'other': [n for n in changed if not n.startswith(('device_near', 'ray_'))][:5]}
                i0 = self.ideal_rays(list(t0.values()), xy)
                i1 = self.ideal_rays([t1[j] if j == i else t for j, t in t0.items()], xy)
                row['real_rays_changed'] = any(abs(u - v) > 0.5 for u, v in zip(i0, i1))
            rows.append(row)
        return rows


def motion_feet():
    return 35.4


def check_level(page, filename, live=False):
    c = Checker(page, filename, live);t_start = time.time()
    snap, truth = c.fresh()
    report = {'level': c.stem, 'devices': c.at_rest(snap, truth), 'pokes': []}
    moved_ids = set()
    for alternatives in c.pokes(truth):
        r = c.run_poke(alternatives);report['pokes'].append(r)
        moved_ids |= {m['id'] for m in r['moved']}
    for alternatives in c.groups_to_switch(moved_ids):
        r = c.run_poke(alternatives);report['pokes'].append(r)
    if live:report['identity'] = c.identity
    report['seconds'] = round(time.time() - t_start, 1)
    c.env.close()
    return report


def verdict(m):
    """Problems with how one moved mechanism shows up in the observation (empty: seen correctly)."""
    p = []
    if m.get('only_state'):
        if m['reader_reads'] is None:p.append('reader has no body for it, so its state never reaches the device slots')
        oc = m.get('obs_changed')
        if oc is not None and not oc['device_slots']:p.append('state change not in the observation')
        return p
    if not m['reader_follows_motion']:
        p.append('reader has no body for it' if m['reader_reads'] is None else f"reader reads '{m['reader_reads']}', not the moving part")
    if m['type'] not in ('lever',) and m['turned_rad'] >= MOVE_RAD and m['moved_px'] < MOVE_PX * 4 and not m['in_rays']:
        p.append('turns, and device slots carry no angle')
    if m['type'] in SOLID_KINDS:
        if not m['in_rays']:p.append('not in the rays')
        elif m.get('ray_shape_error_px') is not None and m['ray_shape_error_px'] > SHAPE_TOL:p.append(f"ray shape off by {m['ray_shape_error_px']} px")
    oc = m.get('obs_changed')
    if oc is not None and not oc['device_slots'] and not oc['rays'] and m.get('real_rays_changed'):
        p.append('observation unchanged next to it')
    return p


def static_problems(d):
    """For a mechanism the pokes could not move: what the reader and the rays would miss anyway."""
    p = []
    if not d['reader_body']:p.append('reader has no body for it')
    if d['type'] in SOLID_KINDS and not d['in_rays']:p.append('not in the rays')
    return p


def summary(live=False):
    rows, order = [], [Path(f).stem for f in menu_order()]
    out = OUT_LIVE if live else OUT
    for stem in order:
        f = out / f'{stem}.json'
        if not f.exists():continue
        r = json.loads(f.read_text(encoding='utf-8'))
        seen = {}
        for pk in r.get('pokes', []):
            for m in pk['moved']:
                prev = seen.get(m['id'])
                if prev is None or (m['moved_px'] + 50 * m['turned_rad']) > (prev['moved_px'] + 50 * prev['turned_rad']):seen[m['id']] = m
        never = [d for d in r.get('devices', []) if d['id'] not in seen]
        mech = []
        for d in r.get('devices', []):
            m = seen.get(d['id'])
            mech.append({'id': d['id'], 'type': d['type'], 'moved': bool(m),
                         'problems': verdict(m) if m else [f'not moved by the test; {x}' for x in static_problems(d)],
                         'reader_body': d['reader_body'], 'in_rays': d['in_rays'], 'rest_shape_error_px': d.get('ray_shape_error_px'),
                         'move': None if not m else {'px': m['moved_px'], 'rad': m['turned_rad'], 'obs_changed': m.get('obs_changed'),
                                                     'real_rays_changed': m.get('real_rays_changed')}})
        rows.append({'level': stem, 'mechanisms': mech, 'never_moved': [(d['id'], d['type']) for d in never],
                     'identity': r.get('identity'), 'error': r.get('error')})
    name = 'observation_live_summary' if live else 'observation_summary'
    (HERE / 'results' / f'{name}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    lines = ['| 關卡 | 會動的機關 | 觀測正確 | 有問題的機關 |' + (' 和原觀測比 |' if live else ''),
             '| --- | --- | --- | --- |' + (' --- |' if live else '')]
    for r in rows:
        moved = [m for m in r['mechanisms'] if m['moved']];bad = [m for m in r['mechanisms'] if m['problems']]
        text = '；'.join(f"{m['type']} {m['id']}：{'、'.join(m['problems'])}" for m in bad)
        if r.get('error'):text = 'error: ' + r['error']
        line = f"| {r['level']} | {len(moved)} | {len(moved) - sum(m['moved'] for m in bad)} | {text or '—'} |"
        if live:
            idt = r.get('identity') or {}
            if not idt:same = '?'
            elif idt['max_abs_diff'] == 0:same = f"完全相同（{idt['snapshots']} 個觀測）"
            else:same = '不同：' + '、'.join(f'{k} {v}' for k, v in sorted(idt['differing'].items()))
            line += f' {same} |'
        lines.append(line)
    (HERE / 'results' / f'{name}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('levels', nargs='*', help='level stems (default: all, menu order)')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--live', action='store_true', help='check ego_obs_v2.LiveEgoEnv instead of FirewaterEnv')
    args = ap.parse_args()
    if args.summary:return summary(args.live)
    out = OUT_LIVE if args.live else OUT
    from playwright.sync_api import sync_playwright
    files = {Path(f).stem: f for f in menu_order()}
    stems = args.levels or list(files)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        for stem in stems:
            try:
                r = check_level(page, files[stem], args.live)
            except Exception as error:  # keep going: one level's failure is reported, not fatal
                r = {'level': stem, 'error': f'{type(error).__name__}: {error}'}
            (out / f'{stem}.json').write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            moved = sum(len(p['moved']) for p in r.get('pokes', []))
            print(f"{stem}: {len(r.get('pokes', []))} pokes, {moved} moves, {r.get('seconds')} s {r.get('error', '')}", flush=True)
        browser.close()


if __name__ == '__main__':
    main()
