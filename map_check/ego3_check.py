"""Check the ego3 observation in the real web game: features.py's (436 values), or ego_obs_v2's with --live (468).

Usage: python map_check/ego3_check.py [LEVEL ...] [--live] [--summary]      (default: every forest level, menu order)
LEVEL is a forest level stem (forest_07) or a level variant file as train_levels.py takes it
(variants/train_devices/droom_0001.json); a variant is opened as training opens it (workflow_utils.open_level_page,
which captures it into parsed_level/variants/) and reported as <set>__<stem> under the output folder's variants/.

ego3 is the ego observation plus 82 inputs: device slots 4 -> 6, and for each of the 6 the types ego folds into 'other'
(is_boxheavy, is_wind, is_ball, is_pulley), a platform's travel and its link (offset, state and presence of the nearest
device of the same group on the other side of a switch: lever/pusher <-> platform/wind/window). Without --live it is
FirewaterEnv(observation='ego3') (features.EgocentricEncoder: travel = properties dx, dy / 8; ego's rays, 9x7 grid and
device reader); with --live it is ego_obs_v2.LiveEgoEnv(observation='ego3') (the live devices and static solids of
ego_obs_v2 in rays, grid and slots; travel = where the platform goes if its state flips; each slot's angle and turn;
the 2 nearest fans' air streams: ego_obs_v2/encoder.py).
Per level, on map_check/web/runtime/<level>.json, as observation_check.py does it (its Checker, pokes, evaluation and
verdict, with --live its live mode):
  same_as_ego - on every snapshot met, both roles: ego3's values of the 354 ego names against the ego encoder of the
                same kind (features.py's, or ego_obs_v2's LiveEgoEncoder); equal means the ego static and dynamic
                results (observation_check.py, static_check.py, with --live their --live runs) hold for ego3;
  spots       - every device the observation can see, with the fireboy put at a free spot beside it on the start
                snapshot: it must be among the 6 nearest, and every filled slot is checked against the game's real
                bodies: offset (within 4 px), state, ego and ego3 type flags, travel (without --live properties / 8;
                with --live from the platform's start position, properties and real position) and link (the nearest
                same-group device by real position: offset within 4 px, state, presence); with --live also angle
                and turn against the real body's angle (within ANGLE_TOLERANCE);
  slots       - on every snapshot met (roles where they stand): the devices in the 6 slots, their type flags, and
                travel against the same rule from the reader's position;
  moves       - observation_check's pokes, judged with the ego3 encoder (device slots count all 6 and their fields);
                with --live every device that moved is also encoded from its observer spot after the poke, and its
                slot's angle and turn are checked against the real body as in spots (angle_check);
  travel      - every platform with dx/dy/dtheta: its group switched directly, run until it stops (at most
                TRAVEL_STEPS steps); the measured displacement against the observation's travel in map px (without
                --live properties * 32, ego3's sign; with --live the travel at the start); with --live also the
                travel once it stopped, which must point back to where it started, and for a platform with dtheta the
                turn at the start against the angle it really turned (and the turn once stopped, which points back);
  links       - for every lever and pusher poke, the platforms, fans and windows whose state it changed, against
                the devices of the same group that link counts;
  platform_start - with --live: every platform in state 0 at the reset, its real centre against its authored centre
                (the start position the travel is worked out from);
  winds       - with --live, every fan: its air stream as winds.js reads it (length and start against properties
                length and the game's 0.5 m, the force's rotation against the stream's axis), then fireboy put at rest
                at WIND_POINTS along the stream's centre line and once beside it (its outline 24 px clear of the
                stream, on the first side and point along it that is clear of the ground), for one step with the fan
                forced off and once forced on (map_check/wind_probe.js logs every physics step); each fan is put back
                as it was after its points. Off: from the second physics step only gravity may act there (else the
                point is not counted; in the first, a fan the body was teleported out of may push it once more). On: the force the game really applied in the first physics step
                that started with the body in the stream (the fan pushes before each step, the bodies its sensor
                touched by then): m * a - weight, with the fan's 0.975 damping taken out. The body has no sideways
                speed yet then, so the characters' own drag on sideways motion (a force of -7 * vx without a key)
                does not enter; it takes about an eighth of the push off from the next step on.
                It must be the game's formula (within WIND_TOLERANCE of the weight) along dir. The observation after
                the step: push * PUSH_SCALE * weight against the same formula where the role then stands, inside
                and on against the game's own activeBodies and test; beside the stream: inside 0, the gap set and
                no force.
Needs map_check/web/ (python map_check/collect_web.py). Nothing in parsed_level/ is written.
Output: map_check/results/observation_ego3[_live]/<level>.json; --summary writes
results/observation_ego3[_live]_summary.json and .md
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import observation_check as oc  # noqa: E402  (puts the repository root on sys.path)

OUT = HERE / 'results' / 'observation_ego3'
OUT_LIVE = HERE / 'results' / 'observation_ego3_live'
TRAVEL_STEPS = 80  # 8 frames a step: 10.7 s, at the platform motor's 64 px/s about 680 px
SLOT_TOLERANCE_PX = 4.
ANGLE_TOLERANCE = .01  # rad
WIND_POINTS = (.3, .55, .8)  # along the stream, from its start
WIND_TOLERANCE = .03  # of the role's weight
BODY_CORNERS = [(x, y) for x0, x1, y0, y1 in ((-14, 14, -21.5, 6), (-10, 10, 6, 20), (-7, 7, 20, 29), (-5, 5, 29, 35.4))
                for x in (x0, x1) for y in (y0, y1)]  # a character's outline around its body position (map_check/motion.py)
EXTRA = ('boxheavy', 'wind', 'ball', 'pulley')
SWITCHES, SWITCHED = ('lever', 'pusher'), ('platform', 'wind', 'window')


def number(raw):
    return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.


def clip(x):
    return max(-1., min(1., x))


class Ego3Checker(oc.Checker):
    """observation_check.Checker with the ego3 environment; compare() checks ego3 on every snapshot."""

    def __init__(self, page, filename, live=False):
        from workflow_utils import URL, open_forest_level, wait_level_ready
        import features
        if live:
            from ego_obs_v2 import LiveEgoEnv as Env
            from ego_obs_v2.encoder import LiveEgoEncoder
        else:
            from firewater_env import FirewaterEnv as Env
        self.F = features
        self.stem = variant_stem(filename) if is_variant(filename) else Path(filename).stem
        if is_variant(filename):  # as training opens it: the variant's Tiled map served on its base level's entry
            from workflow_utils import open_level_page
            level_path = open_level_page(page, filename)
        else:
            page.goto(URL, wait_until='domcontentloaded');open_forest_level(page, filename);wait_level_ready(page)
            level_path = oc.HERE / 'web' / 'runtime' / f'{self.stem}.json'
        self.page = page
        self.env = Env(page, level_path=level_path, action_repeat=8, max_steps=TRAVEL_STEPS + 20, observation='ego3')
        self.env.level_file = filename  # a reset that has to reload the page reopens this level
        self.level = self.env.level;self.enc = self.env.encoder
        if live:
            from ego_obs_v2.encoder import observation_names
            want = observation_names('ego3')
        else:
            want = features.observation_names('ego3')
        if self.enc.names != want:raise SystemExit('The environment does not encode ego3.')
        self.live = live
        if live:
            self.base_enc = LiveEgoEncoder(self.level);self.base_enc.set_static_parts(self.enc.static_parts)
        else:
            self.base_enc = features.make_encoder(self.level, 'ego')
        self.ents = [e for e in self.level['entities'] if e.get('layer') == 'Objects']
        self.by_id = {e['id']: e for e in self.ents}
        self.specs = [oc.spec(e) for e in self.ents]
        self.names = self.enc.names;self.idx = {n: k for k, n in enumerate(self.names)}
        self.shared = [(i, self.idx[n]) for i, n in enumerate(self.base_enc.names)]
        self.same = {'snapshots': 0, 'differing_values': 0, 'max_abs_diff': 0.0, 'differing_names': {}}
        self.slots = {'seen': {}, 'flag_errors': [], 'travel_errors': [], 'link_present': 0, 'slot_fills': 0}
        self.identity = {}

    def expected_travel(self, e, device, position=None):
        """The travel this observation should give a device: (dx, dy) in its units, before clipping."""
        if e['type'] != 'platform':return 0., 0.
        props = e.get('properties') or {}
        if not self.live:
            dx, dy = props.get('dx', 0), props.get('dy', 0)
            return (dx / 8, dy / 8) if isinstance(dx, (int, float)) and isinstance(dy, (int, float)) else (0., 0.)
        from ego_obs_v2.encoder import TRAVEL_SCALE, platform_ends
        ends = platform_ends(e)
        if ends is None or not device or not device.get('body'):return 0., 0.
        if math.hypot(ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]) < 1.:return 0., 0.  # flipping does not move it
        at = position or (device['body']['position']['x'], device['body']['position']['y'])
        target = ends[0] if device.get('raw_state') == 1 else ends[1]
        return (target[0] - at[0]) / TRAVEL_SCALE, (target[1] - at[1]) / TRAVEL_SCALE

    def compare(self, snapshot):
        """ego3 against ego on the shared names, and ego3's slot fields, for both roles where they stand."""
        idx = self.idx
        for role in self.F.ROLES:
            a = self.base_enc.encode(snapshot, role, 1.0)
            b = self.enc.encode(snapshot, role, 1.0)
            nearby = self.enc._nearby
            self.same['snapshots'] += 1
            for i, j in self.shared:
                d = abs(float(a[i]) - float(b[j]))
                if d > 0:
                    self.same['differing_values'] += 1;self.same['max_abs_diff'] = max(self.same['max_abs_diff'], d)
                    n = self.base_enc.names[i];self.same['differing_names'][n] = self.same['differing_names'].get(n, 0) + 1
            devices = {d['id']: d for d in snapshot['devices']}
            for k in range(min(self.F.EGO3_DEVICES, len(nearby))):
                e = nearby[k][6];kind = e['type'];self.slots['slot_fills'] += 1
                seen = self.slots['seen'].setdefault(kind, set());seen.add(e['id'])
                flags = [float(b[idx[f'device_near{k}.is_{t}']]) for t in EXTRA]
                if flags != [float(kind == t) for t in EXTRA]:
                    self.slots['flag_errors'].append([e['id'], kind, k, flags])
                want = tuple(clip(x) for x in self.expected_travel(e, devices.get(e['id'])))
                got = (float(b[idx[f'device_near{k}.travel.dx']]), float(b[idx[f'device_near{k}.travel.dy']]))
                if any(abs(u - v) > 1e-5 for u, v in zip(got, want)):
                    self.slots['travel_errors'].append([e['id'], kind, k, got, want])
                self.slots['link_present'] += int(b[idx[f'device_near{k}.link.present']] == 1.)


    def evaluate(self, snap0, t0, snap1, t1):
        """observation_check's verdict on every device that moved; with --live also its slot's angle and turn, encoded
        from its observer spot after the poke, against the real body."""
        rows = super().evaluate(snap0, t0, snap1, t1)
        if not self.live:
            return rows
        devices = {d['id']: d for d in snap1['devices']}
        for row in rows:
            xy = row.get('observer')
            if not xy:continue
            v = self.encode_at(snap1, xy);nearby = self.enc._nearby
            k = next((i for i, n in enumerate(nearby) if n[6]['id'] == row['id']), None)
            if k is None or k >= self.F.EGO3_DEVICES:
                row['angle_check'] = None;continue
            W, H = self.enc.width, self.enc.height
            f = lambda n: float(v[self.idx[f'device_near{k}.{n}']])
            tb = nearest_body(t1[row['id']], f('dx') * W + xy[0], f('dy') * H + xy[1])
            row['angle_check'] = {'angle': round(f('angle'), 4), 'turn': round(f('turn'), 4),
                                  'problems': angle_problems(f, self.by_id[row['id']], devices[row['id']], tb)}
        return rows


def is_variant(filename):
    return str(filename).startswith('variants/')


def variant_stem(filename):
    """variants/train_devices/droom_0001.json -> train_devices__droom_0001"""
    parts = Path(filename).parts
    return f'{parts[1]}__{Path(filename).stem}'


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def angle_problems(f, e, d, tb):
    """--live: a slot's angle and turn (f(name) reads the slot) against the real body tb of device e (record d)."""
    from ego_obs_v2.encoder import ROUND_TYPES, rest_angle
    if tb is None or tb.get('angle') is None:
        return ['angle: no real body']
    out = []
    want = 0. if e['type'] in ROUND_TYPES else wrap(tb['angle'] - rest_angle(e)) / math.pi
    if abs(wrap((f('angle') - want) * math.pi)) > ANGLE_TOLERANCE:out.append(f"angle {f('angle'):.4f} vs {want:.4f}")
    props = e.get('properties') or {}
    turn = 0.
    if e['type'] == 'platform' and isinstance(props.get('dtheta'), (int, float)):
        start = rest_angle(e);target = start if d.get('raw_state') == 1 else start - math.radians(props['dtheta'])
        turn = clip((target - tb['angle']) / math.pi)
    if abs(f('turn') - turn) * math.pi > ANGLE_TOLERANCE:out.append(f"turn {f('turn'):.4f} vs {turn:.4f}")
    return out


def group_of(e):
    return (e.get('properties') or {}).get('group')


def nearest_body(tr, x, y):
    bs = tr.get('bodies') or []
    return min(bs, key=lambda b: math.hypot(b['x'] - x, b['y'] - y)) if bs else None


def visible(c, d):
    """Whether the observation has a body for the device (the reader's, or with --live its live parts)."""
    return bool(d.get('body')) or (c.live and d['id'] in getattr(c.enc, '_live', ()) and bool(d.get('live_parts')))


def check_slot(c, v, j, o, devices, truth, xy):
    """Problems of slot j (device o) in the encoding v made at xy, against the real bodies."""
    W, H = c.enc.width, c.enc.height
    f = lambda n: float(v[c.idx[f'device_near{j}.{n}']])
    problems = []
    gx, gy = f('dx') * W + xy[0], f('dy') * H + xy[1]
    tb = nearest_body(truth[o['id']], gx, gy)
    if tb is None or math.hypot(tb['x'] - gx, tb['y'] - gy) > SLOT_TOLERANCE_PX:
        problems.append('offset ' + ('no real body' if tb is None else f"{math.hypot(tb['x'] - gx, tb['y'] - gy):.1f} px"))
    d = devices[o['id']]
    if abs(f('state') - clip(number(d.get('raw_state')))) > 1e-6:problems.append('state')
    T = c.F.EGO_DEVICE_TYPES
    if [f(f'is_{t}') for t in T] != [float((o['type'] if o['type'] in T else 'other') == t) for t in T]:problems.append('type')
    if [f(f'is_{t}') for t in EXTRA] != [float(o['type'] == t) for t in EXTRA]:problems.append('ego3 type')
    if o['type'] == 'platform':
        rb = nearest_body(truth[o['id']], *(d['body']['position'][k] for k in 'xy')) if d.get('body') else None
        want = c.expected_travel(o, d, (rb['x'], rb['y']) if rb else None)
        got = (f('travel.dx'), f('travel.dy'))
        if any(abs(u - clip(w)) * 256 > SLOT_TOLERANCE_PX for u, w in zip(got, want)):problems.append(f'travel {got} vs {want}')
    elif (f('travel.dx'), f('travel.dy')) != (0., 0.):problems.append('travel set on a non-platform')
    g = group_of(o)
    wanted = SWITCHED if o['type'] in SWITCHES else SWITCHES if o['type'] in SWITCHED else ()
    cands = [e for e in c.ents if g is not None and e['type'] in wanted and group_of(e) == g and visible(c, devices[e['id']])]
    link = [f(n) for n in ('link.dx', 'link.dy', 'link.state', 'link.present')]
    if cands:
        here = nearest_body(truth[o['id']], *(d['body']['position'][k] for k in 'xy')) if d.get('body') else None
        def real(e):
            b = devices[e['id']]['body']['position'];t = nearest_body(truth[e['id']], b['x'], b['y'])
            return (t['x'], t['y']) if t else (b['x'], b['y'])
        hx, hy = (here['x'], here['y']) if here else (gx, gy)
        target = min(cands, key=lambda e: math.hypot(real(e)[0] - hx, real(e)[1] - hy));tx, ty = real(target)
        lx, ly = link[0] * W + xy[0], link[1] * H + xy[1]
        if link[3] != 1.:problems.append('link.present 0')
        if math.hypot(lx - tx, ly - ty) > SLOT_TOLERANCE_PX:problems.append(f'link offset {math.hypot(lx - tx, ly - ty):.1f} px')
        if abs(link[2] - number(devices[target['id']].get('raw_state'))) > 1e-6:problems.append('link.state')
    elif any(link):problems.append('link set with no linked device')
    if c.live:
        problems += angle_problems(f, o, d, tb)
    return problems


def spot_check(c, snap, truth):
    """Every device the observation can see, from a free spot beside it (fireboy, start snapshot)."""
    import copy
    devices = {d['id']: d for d in snap['devices']};truth_all = list(truth.values())
    out = {'devices': 0, 'by_type': {}, 'fallback_spot': [], 'not_in_slots': [], 'slot_checks': 0, 'problems': []}
    seen_problems = set()
    for e in c.ents:
        d = devices[e['id']];tr = truth[e['id']]
        if not visible(c, d):continue
        out['devices'] += 1;out['by_type'][e['type']] = out['by_type'].get(e['type'], 0) + 1
        bodies = tr.get('bodies') or []
        # free spots beside the whole device, then beside each of its bodies (a pulley's platforms can be far apart);
        # the first where it is among the 6 nearest, else the first spot
        spots = [x for x in [c.observer(tr, tr, truth_all)] + [c.observer(tr, tr, truth_all, k) for k in range(len(bodies))] if x]
        if not spots:  # packed in: the encoder does not mind a spot inside something
            if not bodies:continue
            spots = [(b['x'], b['y'] - 24.) for b in bodies];out['fallback_spot'].append(e['id'])
        for xy in spots:
            s = copy.deepcopy(snap);fb = s['actors']['fireboy']['body']
            fb['position'] = {'x': xy[0], 'y': xy[1]};fb['velocity'] = {'x': 0., 'y': 0.}
            v = c.enc.encode(s, 'fireboy', 1.0);nearby = list(c.enc._nearby)
            k = next((i for i, n in enumerate(nearby) if n[6]['id'] == e['id']), None)
            if k is not None and k < c.F.EGO3_DEVICES:break
        else:
            xy = spots[0];s = copy.deepcopy(snap);fb = s['actors']['fireboy']['body']
            fb['position'] = {'x': xy[0], 'y': xy[1]};fb['velocity'] = {'x': 0., 'y': 0.}
            v = c.enc.encode(s, 'fireboy', 1.0);nearby = list(c.enc._nearby)
            k = next((i for i, n in enumerate(nearby) if n[6]['id'] == e['id']), None)
            out['not_in_slots'].append([e['id'], e['type'], k])
        for j in range(min(c.F.EGO3_DEVICES, len(nearby))):
            o = nearby[j][6];out['slot_checks'] += 1
            for p in check_slot(c, v, j, o, devices, truth, xy):
                if (o['id'], p.split(' ')[0]) not in seen_problems:
                    seen_problems.add((o['id'], p.split(' ')[0]));out['problems'].append([o['id'], o['type'], j, p])
    return out


def switch_links(devices, pokes):
    """For every lever and pusher poke: the platforms, fans and windows whose state it changed, against the devices
    of the same group that link counts. One that only moved (pushed, carried, or already moving after the reset)
    is listed apart: no switch acted on it."""
    dev = {d['id']: d for d in devices};out = []
    for pk in pokes:
        own = pk['poke'].get('device')
        if own is None or dev[own]['type'] not in SWITCHES:continue
        g = dev[own]['group']
        acted = sorted(m['id'] for m in pk['moved'] if m['id'] != own and m['type'] in SWITCHED and m['state_changed'])
        pushed = sorted(m['id'] for m in pk['moved'] if m['id'] != own and m['type'] in SWITCHED and not m['state_changed'])
        linked = sorted(i for i, d in dev.items() if d['type'] in SWITCHED and g is not None and d['group'] == g)
        out.append({'switch': own, 'type': dev[own]['type'], 'group': g, 'acted': acted, 'same_group': linked,
                    'moved_without_state_change': pushed, 'acted_not_linked': sorted(set(acted) - set(linked)),
                    'linked_not_acted': sorted(set(linked) - set(acted))})
    return out


def displacement(t0, t1):
    """Largest-moving body's displacement (map px) and turn (rad) between two truth readings of one device."""
    best = (0., 0., 0.)
    for a, b in zip(t0.get('bodies', []), t1.get('bodies', [])):
        dx, dy = b['x'] - a['x'], b['y'] - a['y']
        w = abs(math.atan2(math.sin(b['angle'] - a['angle']), math.cos(b['angle'] - a['angle'])))
        if math.hypot(dx, dy) + 50 * w > math.hypot(best[0], best[1]) + 50 * best[2]:best = (dx, dy, w)
    return best


def travel(c, e):
    """Switch the platform's group directly and run until it stops; measured against the observation's travel."""
    props = e.get('properties') or {}
    snap0, t0 = c.fresh()
    dev0 = next(d for d in snap0['devices'] if d['id'] == e['id'])
    applied = c.page.evaluate(oc.PROBE, {'op': 'poke', 'poke': {'kind': 'group', 'group': group_of(e)}})
    still, steps, t_prev, snap1, term = 0, 0, t0, snap0, False
    for steps in range(1, TRAVEL_STEPS + 1):
        _, _, term, trunc, info = c.env.step((0, 0));snap1 = info['snapshot']
        t = c.truth()
        dx, dy, w = displacement(t_prev[e['id']], t[e['id']]);t_prev = t
        still = still + 1 if math.hypot(dx, dy) < 0.5 and w < 0.005 else 0
        if term or trunc or (still >= 3 and steps > 3):break
    dx, dy, w = displacement(t0[e['id']], t_prev[e['id']])
    at_rest = None;turn = None
    if c.live:
        from ego_obs_v2.encoder import platform_ends
        tv = c.expected_travel(e, dev0);want = (tv[0] * 256., tv[1] * 256.)
        back = c.expected_travel(e, next(d for d in snap1['devices'] if d['id'] == e['id']))
        back_error = round(math.hypot(back[0] * 256. + dx, back[1] * 256. + dy), 1)
        # the travel once stopped points back to the start only if it started resting at its state's end
        ends, b0 = platform_ends(e), nearest_body(t0[e['id']], dev0['body']['position']['x'], dev0['body']['position']['y'])
        if ends and b0:
            end = ends[1] if dev0.get('raw_state') == 1 else ends[0]
            at_rest = math.hypot(b0['x'] - end[0], b0['y'] - end[1]) <= SLOT_TOLERANCE_PX
        if props.get('dtheta') is not None and b0:
            from ego_obs_v2.encoder import turn_value
            b1 = nearest_body(t_prev[e['id']], b0['x'] + dx, b0['y'] + dy)
            turned = b1['angle'] - b0['angle']  # signed, the game's angle (Box2D)
            dev1 = next(d for d in snap1['devices'] if d['id'] == e['id'])
            obs0, obs1 = turn_value(e, dev0) * math.pi, turn_value(e, dev1) * math.pi
            turn = {'obs_rad': round(obs0, 4), 'turned_rad': round(turned, 4), 'error_rad': round(abs(obs0 - turned), 4),
                    'back_error_rad': round(abs(obs1 + turned), 4)}
    else:
        want = (props.get('dx', 0) * 32., props.get('dy', 0) * 32.);back_error = None
    norm = math.hypot(*want)
    cos = (dx * want[0] + dy * want[1]) / (math.hypot(dx, dy) * norm) if norm > 1 and math.hypot(dx, dy) > 1 else None
    return {'id': e['id'], 'group': group_of(e), 'initial_state': e.get('initial_state'), 'state_before': dev0.get('raw_state'),
            'dx': props.get('dx', 0), 'dy': props.get('dy', 0), 'dtheta': props.get('dtheta'), 'applied': applied, 'steps': steps,
            'still_moving': still < 3 and not term, 'moved_px': [round(dx, 1), round(dy, 1)], 'turned_rad': round(w, 3),
            'ego3_travel_px': [round(want[0], 1), round(want[1], 1)], 'cos_to_ego3_travel': None if cos is None else round(cos, 3),
            'length_ratio': round(math.hypot(dx, dy) / norm, 3) if norm > 1 else None,
            'error_px': round(math.hypot(dx - want[0], dy - want[1]), 1), 'started_at_rest': at_rest, 'back_error_px': back_error,
            'turn': turn}


def wind_check(c):
    """--live: every fan's air stream inputs against the force the game really applies (see the module docstring)."""
    from ego_obs_v2.encoder import PUSH_SCALE, TILE, WIND_FORCE, WIND_STREAMS
    if not c.enc.winds:
        return None
    js = (HERE / 'wind_probe.js').read_text(encoding='utf-8')
    probe = lambda request: c.page.evaluate(js, request)
    data = c.page.evaluate((HERE.parent / 'ego_obs_v2' / 'winds.js').read_text(encoding='utf-8'))
    weight = c.enc.weights['fireboy'];mass = weight / data['gravity']
    ground = [[(q['x'], q['y']) for q in poly] for poly in c.enc.solids]
    out = {'weight_n': round(weight, 3), 'fans': [], 'points': 0, 'problems': []}
    c.fresh()
    for w in c.enc.winds:
        game = next(x for x in data['winds'] if x['id'] == w['id'])
        (s0, s1), (t0, t1) = w['s'], w['t'];(ox, oy), (ux, uy), (nx, ny) = w['origin'], w['u'], w['n']
        fan = {'id': w['id'], 'length_px': round(s1 - s0, 2), 'start_px': round(s0, 2), 'width_px': round(t1 - t0, 2),
               'length_m': w['length_m'], 'dir': [round(ux, 4), round(uy, 4)],
               'force_turned_as_stream': abs(wrap(game['rotation_rad'] - game['angle_rad'])) < 1e-6, 'points': []}
        if abs((s1 - s0) - TILE * w['length_m']) > 1:out['problems'].append([w['id'], 'stream length'])
        if abs(s0 - TILE * .5) > 1:out['problems'].append([w['id'], 'stream start'])
        if not fan['force_turned_as_stream']:out['problems'].append([w['id'], 'force direction is not the stream axis'])
        at = lambda f, t: (ox + (s0 + f * (s1 - s0)) * ux + t * nx, oy + (s0 + f * (s1 - s0)) * uy + t * ny)
        clear = lambda x, y: 16 < x < c.enc.width - 16 and 16 < y < c.enc.height - 16 and not any(
            c.inside_any(x + dx, y + dy, ground) for dx, dy in BODY_CORNERS)
        reach = max(abs(dx * nx + dy * ny) for dx, dy in BODY_CORNERS) + 24.  # the outline clear of the stream
        beside = [(f, t) for f in (.55, .3, .8) for t in (t1 + reach, t0 - reach)]  # the first clear one, either side
        f_b, t_b = next(((f, t) for f, t in beside if clear(*at(f, t))), beside[0])
        spots = [('axis', f, at(f, (t0 + t1) / 2)) for f in WIND_POINTS] + [('beside', f_b, at(f_b, t_b))]
        was = probe({'op': 'blows', 'id': w['id']})['blows']
        for kind, f, (x, y) in spots:
            point = {'kind': kind, 'along': f, 'at': [round(x), round(y)]}
            if not clear(x, y):
                fan['points'].append({**point, 'skipped': 'in the ground or off the map'});continue
            runs = {}
            for blowing in (False, True):
                probe({'op': 'set', 'id': w['id'], 'blowing': blowing});probe({'op': 'place', 'x': x, 'y': y})
                start = probe({'op': 'log_start', 'id': w['id']})['in_stream']
                _, _, term, trunc, info = c.env.step((0, 0))
                rows = probe({'op': 'log_read'})['rows']  # the placed state first, at rest
                runs[blowing] = ([[None, None, None, x, y, 0., 0., int(blowing), int(start)]] + rows, info['snapshot'], term or trunc)
                if term or trunc:c.fresh()
            (on_rows, snap, ended), (off_rows, _, off_ended) = runs[True], runs[False]
            if ended or off_ended or len(on_rows) < 3 or len(off_rows) < 3:
                fan['points'].append({**point, 'skipped': 'the episode ended'});continue
            g_px = data['gravity'] * TILE
            free = all(abs(b[5] - a[5]) < .01 * g_px * b[2] and abs((b[6] - a[6]) / b[2] - g_px) < .01 * g_px
                       for a, b in zip(off_rows[1:], off_rows[2:]))  # off: nothing but gravity acts at this point
            # (from the second step: in the first, a fan the body was teleported out of may push it once more)
            k = next((i for i in range(1, len(on_rows)) if on_rows[i - 1][8] and on_rows[i][7]), None)
            if k is None and kind == 'beside':
                k = 1  # beside the stream: no push, the force must be 0
            elif k is None:
                fan['points'].append({**point, 'skipped': 'the stream did not take the body in'});continue
            def force_law(pos, now):
                return max(0., WIND_FORCE * (1.2 + .2 * math.sin(now / 1000.)) * (1. - math.hypot(pos[0] - ox, pos[1] - oy) / TILE / w['length_m']))
            r0, r1 = on_rows[k - 1], on_rows[k]  # the first physics step the stream pushes in
            d = .975 ** (r1[1] / (1000 / 60)) if r0[8] else 1.  # the fan damps the bodies it pushes
            fx = mass * ((r1[5] - d * r0[5]) / r1[2]) / TILE;fy = mass * ((r1[6] - d * r0[6]) / r1[2] - g_px) / TILE  # N, map axes
            formula = force_law((r0[3], r0[4]), r1[0]) if r0[8] and r1[7] else 0.
            end = on_rows[-1];formula_end = force_law((end[3], end[4]), end[0]) if end[7] else 0.
            v = c.enc.encode(snap, 'fireboy', 1.0)
            g = lambda k, n: float(v[c.idx[f'wind_near{k}.{n}']])
            slot = next((k for k in range(WIND_STREAMS) if abs(g(k, 'dir.dx') - ux) < 1e-6 and abs(g(k, 'dir.dy') - uy) < 1e-6
                         and abs(g(k, 'length') * 20 - w['length_m']) < 1e-6 and
                         abs(g(k, 'along') - max(-1., min(1., ((end[3] - ox) * ux + (end[4] - oy) * uy - s0) / (s1 - s0)))) < 1e-3), None)
            point.update(free=free, push_step=k, game_force_n=[round(fx, 3), round(fy, 3)], formula_n=round(formula, 3),
                         formula_after_step_n=round(formula_end, 3), game_inside=bool(end[8]), game_blows=bool(end[7]), slot=slot)
            problems = []
            if slot is None:
                problems.append('not among the 2 nearest streams')
            else:
                obs = {n: round(g(slot, n), 4) for n in ('on', 'inside', 'along', 'across', 'push', 'gap.dx', 'gap.dy')}
                point['observation'] = obs
                along_force = fx * ux + fy * uy;across_force = fx * nx + fy * ny
                if obs['on'] != float(end[7]):problems.append('on')
                if obs['inside'] != float(end[8]):problems.append('inside')
                if free:
                    if abs(along_force - formula) > WIND_TOLERANCE * weight:problems.append(f'game force {along_force:.2f} N vs formula {formula:.2f} N')
                    if abs(across_force) > WIND_TOLERANCE * weight:problems.append(f'force across the stream {across_force:.2f} N')
                if abs(min(1., obs['push']) - min(1., formula_end / weight / PUSH_SCALE)) * PUSH_SCALE * weight > WIND_TOLERANCE * weight:
                    problems.append(f"push {obs['push'] * PUSH_SCALE * weight:.2f} N vs formula {formula_end:.2f} N after the step")
                if kind == 'beside' and (obs['inside'] or not (obs['gap.dx'] or obs['gap.dy'])):problems.append('beside: inside or no gap')
            point['problems'] = problems;out['points'] += 1
            out['problems'] += [[w['id'], kind, f, p] for p in problems]
            fan['points'].append(point)
        probe({'op': 'set', 'id': w['id'], 'blowing': was})  # else it would push the body once more at the next fan's first point
        out['fans'].append(fan)
    c.fresh()
    return out


def platform_start(c, snap, truth):
    """--live: platforms in state 0 at the reset, real centre against authored centre (px)."""
    out = []
    for e in c.ents:
        d = next(x for x in snap['devices'] if x['id'] == e['id'])
        if e['type'] != 'platform' or d.get('raw_state') != 0 or not d.get('body'):continue
        b = d['body']['position'];t = nearest_body(truth[e['id']], b['x'], b['y']);a = e.get('authored_center') or {}
        if t and 'x' in a:out.append([e['id'], round(math.hypot(t['x'] - a['x'], t['y'] - a['y']), 2)])
    return out


def check_level(page, filename, live=False):
    c = Ego3Checker(page, filename, live);t_start = time.time()
    snap, truth = c.fresh()
    report = {'level': c.stem, 'file': filename, 'live': live, 'devices': c.at_rest(snap, truth), 'spots': spot_check(c, snap, truth),
              'platform_start': platform_start(c, snap, truth) if live else None, 'pokes': [], 'links': [], 'travel': []}
    moved_ids = set()
    for alternatives in c.pokes(truth):
        r = c.run_poke(alternatives);report['pokes'].append(r)
        moved_ids |= {m['id'] for m in r['moved']}
    report['links'] = switch_links(report['devices'], report['pokes'])
    for alternatives in c.groups_to_switch(moved_ids):
        r = c.run_poke(alternatives);report['pokes'].append(r)
    for e in c.ents:
        p = e.get('properties') or {}
        if e['type'] == 'platform' and group_of(e) is not None and (p.get('dx') or p.get('dy') or p.get('dtheta')):
            report['travel'].append(travel(c, e))
    report['winds'] = wind_check(c) if live else None
    report['same_as_ego'] = c.same
    report['slots'] = {**c.slots, 'seen': {k: sorted(v) for k, v in c.slots['seen'].items()},
                       'never_in_slots': sorted([e['id'], e['type']] for e in c.ents
                                                if e['id'] not in {i for v in c.slots['seen'].values() for i in v})}
    report['seconds'] = round(time.time() - t_start, 1)
    c.env.close()
    return report


def travel_ok(x, live):
    """A platform's travel verdict: 'ok', 'wrong', 'still' (travel says it moves, it did not) or 'moving' (TRAVEL_STEPS
    ran out). --live: ok when the displacement is the travel at the start (within 4 px or 2%) and, for a platform that
    started resting at its state's end, the travel once stopped points back as far."""
    if live:
        want = math.hypot(*x['ego3_travel_px'])
        t = x.get('turn')
        if t and (t['error_rad'] > 2 * ANGLE_TOLERANCE or (x['started_at_rest'] and t['back_error_rad'] > 2 * ANGLE_TOLERANCE)):
            return 'moving' if x['still_moving'] else 'wrong'
        if x['error_px'] <= max(SLOT_TOLERANCE_PX, .02 * want):
            return 'ok' if not x['started_at_rest'] or x['back_error_px'] <= max(SLOT_TOLERANCE_PX, .02 * want) else 'wrong'
        if x['still_moving'] and (x['cos_to_ego3_travel'] or 0) > .99:return 'moving'
        return 'still' if math.hypot(*x['moved_px']) <= 1 else 'wrong'
    if x['cos_to_ego3_travel'] is None:return 'still'
    return 'ok' if x['cos_to_ego3_travel'] > .9 else 'wrong' if x['cos_to_ego3_travel'] < -.9 else 'other'


def summary(live=False):
    out_dir = OUT_LIVE if live else OUT;name = 'observation_ego3_live_summary' if live else 'observation_ego3_summary'
    rows = []
    paths = [(Path(f).stem, out_dir / f'{Path(f).stem}.json') for f in oc.menu_order()]
    paths += [(f.stem, f) for f in sorted((out_dir / 'variants').glob('*.json'))]
    for stem, f in paths:
        if not f.exists():continue
        r = json.loads(f.read_text(encoding='utf-8'))
        if r.get('error'):
            rows.append({'level': stem, 'error': r['error']});continue
        seen = {}
        for pk in r['pokes']:
            for m in pk['moved']:
                prev = seen.get(m['id'])
                if prev is None or (m['moved_px'] + 50 * m['turned_rad']) > (prev['moved_px'] + 50 * prev['turned_rad']):seen[m['id']] = m
        mech = [{'id': d['id'], 'type': d['type'], 'moved': d['id'] in seen,
                 'problems': oc.verdict(seen[d['id']]) if d['id'] in seen else [f'not moved by the test; {x}' for x in oc.static_problems(d)]}
                for d in r['devices']]
        rows.append({'level': stem, 'mechanisms': mech, 'same_as_ego': r['same_as_ego'], 'slots': r['slots'],
                     'spots': r.get('spots'), 'platform_start': r.get('platform_start'),
                     'travel': [{**x, 'verdict': travel_ok(x, live)} for x in r['travel']],
                     'links': switch_links(r['devices'], r['pokes']),
                     'angle_checks': [[m['id'], m['type'], m['angle_check']] for pk in r['pokes'] for m in pk['moved']
                                      if m.get('angle_check') is not None], 'winds': r.get('winds')})
    (HERE / 'results' / f'{name}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    head = ('平台 travel（一致 / 不一致 / 沒動 / 沒走完）' if live else '平台 travel（方向一致 / 相反 / 沒動）')
    angle_head = ' 機關動過後的角度檢查 | 氣流（風扇、實測點） |' if live else ''
    lines = [f'| 關卡 | 會動的機關 | 觀測正確 | 有問題的機關 | 和 ego 共有欄位 | 放到機關旁邊的欄位檢查 | {head} | 開關 link 不符 |{angle_head}',
             '| --- | --- | --- | --- | --- | --- | --- | --- |' + (' --- | --- |' if live else '')]
    for r in rows:
        if r.get('error'):
            lines.append(f"| {r['level']} | error: {r['error']} | | | | | | |" + (' | |' if live else ''));continue
        moved = [m for m in r['mechanisms'] if m['moved']];bad = [m for m in r['mechanisms'] if m['problems']]
        text = '；'.join(f"{m['type']} {m['id']}：{'、'.join(m['problems'])}" for m in bad) or '—'
        s = r['same_as_ego']
        same = f"相同（{s['snapshots']} 個觀測）" if s['differing_values'] == 0 else f"不同 {s['differing_values']} 個值"
        sp = r['spots']
        spot = '—' if not sp else (f"{sp['devices']} 個機關，{'0 錯' if not sp['problems'] and not sp['not_in_slots'] else '錯：' + '；'.join(f'{t} {i} {p}' for i, t, _, p in sp['problems']) + ('；不在 6 格內 ' + str(sp['not_in_slots']) if sp['not_in_slots'] else '')}")
        if live:
            tr = r['travel'];v = [x['verdict'] for x in tr]
            travel_text = f"{v.count('ok')} / {v.count('wrong')} / {v.count('still')} / {v.count('moving')}" if tr else '—'
            turning = sum(1 for x in tr if x.get('dtheta'))
            travel_text += f'（含旋轉 {turning} 個）' if turning else ''
        else:
            tr = [x for x in r['travel'] if (x['dx'] or x['dy']) and not x.get('dtheta')]
            turning = [x for x in r['travel'] if x.get('dtheta')]  # turns about a pivot; its dx/dy are not where it goes
            v = [x['verdict'] for x in tr]
            travel_text = (f"{v.count('ok')} / {v.count('wrong')} / {v.count('still')}" if tr else '—') + (f'（另有旋轉 {len(turning)} 個）' if turning else '')
        links = [x for x in r['links'] if x['acted_not_linked'] or x['linked_not_acted']]
        link_text = '；'.join(f"{x['type']} {x['switch']}：動了 {x['acted']}，同組 {x['same_group']}" for x in links) or '—'
        row = f"| {r['level']} | {len(moved)} | {len(moved) - sum(m['moved'] for m in bad)} | {text} | {same} | {spot} | {travel_text} | {link_text} |"
        if live:
            checks = r['angle_checks'];wrong = [x for x in checks if x[2]['problems']]
            row += f" {len(checks)} 次，" + ('0 錯' if not wrong else '錯：' + '；'.join(f"{t} {i} {'、'.join(a['problems'])}" for i, t, a in wrong)) + ' |'
            wd = r.get('winds')
            row += ' — |' if not wd else (f" {len(wd['fans'])} 個風扇、{wd['points']} 點，" +
                                          ('0 錯' if not wd['problems'] else '錯：' + '；'.join(f'{i} {k} {p}' for i, k, _, p in wd['problems'])) + ' |')
        lines.append(row)
    (HERE / 'results' / f'{name}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('levels', nargs='*', help='level stems or variant files / sets (default: every forest level, menu order)')
    ap.add_argument('--live', action='store_true', help='check ego_obs_v2.LiveEgoEnv(observation=ego3) instead of FirewaterEnv')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    if args.summary:return summary(args.live)
    from playwright.sync_api import sync_playwright
    files = {Path(f).stem: f for f in oc.menu_order()}
    out = OUT_LIVE if args.live else OUT
    jobs = []  # (filename, output file)
    for name in args.levels or list(files):
        if '/' in name:  # level variants: one file, or a whole set (variants/NAME)
            from workflow_utils import expand_levels
            jobs += [(f, out / 'variants' / f'{variant_stem(f)}.json') for f in expand_levels([name])]
        else:
            jobs.append((files[name], out / f'{name}.json'))
    for _, path in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        for filename, path in jobs:
            stem = path.stem
            try:
                r = check_level(page, filename, args.live)
            except Exception as error:  # keep going: one level's failure is reported, not fatal
                r = {'level': stem, 'file': filename, 'error': f'{type(error).__name__}: {error}'}
            path.write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            sp = r.get('spots') or {}
            print(f"{stem}: {len(r.get('pokes', []))} pokes, {len(r.get('travel', []))} platforms, "
                  f"{len(sp.get('problems', [])) + len(sp.get('not_in_slots', []))} slot problems, {r.get('seconds')} s {r.get('error', '')}", flush=True)
        browser.close()


if __name__ == '__main__':
    main()
