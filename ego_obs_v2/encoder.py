"""The ego observation (features.EgocentricEncoder, 354 values, same names) with the mechanisms it could not see.

features.EgocentricEncoder reads moving mechanisms through two channels: the 4 nearest devices that have a reader body
(offset, velocity, raw state, type) and the solid channel of the 8 rays (the captured fixtures of platform, box,
boxheavy and hanging, posed by the reader's body). Pulleys, hanging platforms and seesaws (roman) have no reader body
and no captured fixtures, balls are circles (the rays take polygons only), and windows and seesaw bases are solid but
neither ground nor captured. So none of them reached the rays, and the first three not the device slots either.

LiveEgoEncoder reads them from d['live_parts'] (live_parts.js, added by ego_obs_v2.env.LiveEgoEnv):
  * rays: every solid fixture of these devices, live (circles as 12-gons), is added to the solid channel; this includes
    the static ones (window, seesaw base) and shows the seesaw bar's tilt and both pulley platforms;
  * device slots: a device with no reader body takes the dynamic part nearest to the observing role as its body
    (pulley: the nearer platform; hanging: the platform; seesaw: the bar). Slot types stay as features.py has them
    ('hanging' for hanging, 'other' for pulley, roman, ball and window).
Every device's static solid bodies (fan bodies, seesaw bases, window frames: static_parts.js, read once per level by
LiveEgoEnv.load_level and given to set_static_parts) are solid in the game but are neither ground nor captured:
  * rays: they are added to the solid channel (those of live devices already come in their live parts);
  * 9x7 window, solid layer: a free tile becomes solid when a static device solid touches it and the ground and the
    static device solids together cover at least half of it (8 x 8 samples). Tiles are only ever added.
The navigation grid (door distance and waypoint) is features.level_grid's, unchanged and shared.
Every other input is computed by features.EgocentricEncoder itself. On a level with none of these devices nothing is
changed and the values are identical to features.EgocentricEncoder's.

LiveEgoEncoder(level, devices=True) is the ego3 observation (468 values: features.py's 436 ego3 names, then the 12 of
angle_names() and the 20 of wind_names(), then steps_remaining_fraction last): the devices above also reach its 6 device slots (a pulley's
is_pulley is then set), and its rays and 9x7 window are the ones above. Each slot's travel.dx/dy is where the platform goes if its state flips now, from where it is: the game's
platform (a prismatic joint along properties dx, dy) rests at its start position in state 0 and at start - (dx, dy)
tiles in state 1; one with properties dtheta (a revolute joint; dx and dy are not used) turns by dtheta degrees about
start + (offsetX, offsetY) tiles, so its centre goes to that point plus the start offset turned by -dtheta (map px, y
down). travel = (the other state's position - the platform's position) / 256 px, clipped to [-1, 1]; a platform whose
two positions are less than a pixel apart (dx = dy = 0: flipping does not move it, though a pulley or a load can)
gets 0. features.py gives properties (dx, dy) / 8 instead, the opposite way and, for a turning platform, a motion it
does not make. Other devices keep 0.
For each of the 6 slots it adds two inputs that features.py does not have:
  angle  the body's angle now minus the angle it started the level at (the capture's collision_reference_pose; 0, that
         is level, for the parts read live, which the level places level), wrapped to [-pi, pi] and divided by pi:
         a seesaw's tilt, a turning platform's turn so far, a hanging platform's swing, a tilted box or a pulled lever.
         Balls keep 0 (they are round). The angle is the game's (Box2D GetAngle): positive turns clockwise on the map.
  turn   for a platform with dtheta, how far it turns if its state flips now, from its angle now: to its start angle
         in state 1, to start - dtheta in state 0 (as the game's revolute joint does), divided by pi and clipped to
         [-1, 1]; 0 for every other device.
Both change sign in a left-right mirror (ego_obs_v2.levels makes mirror.py flip them).
And the 2 fans' air streams nearest to the role (by the distance to the stream; a fan that is off counts too), from
the windSensor box and the characters' weights winds.js reads once per level, and d['wind'] wind_state.js adds every
step, 10 inputs each (wind_near0, wind_near1; all 0 when there is no such fan):
  on      1 while the fan blows (the game's test: (invertInput ? !state : state) == 1);
  inside  1 while the game counts this role's body in the stream (the fan's activeBodies: these are the ones it pushes);
  along   where the role is along the stream: 0 at its start next to the fan, 1 at its end;
  across  where it is across the stream: 0 on the centre line, -1 and 1 at its edges (changes sign in a mirror);
  dir.dx, dir.dy  the direction the stream blows (a unit vector, map axes: dy > 0 is down);
  push    while the fan blows, the force the stream gives the role where it stands, as the game works it out,
          100 * (1.2 + 0.2 sin(game time / 1000 s)) * (1 - distance from the fan body / length) N, divided by the
          role's weight and by PUSH_SCALE (4): 0.25 pushes as hard as the role weighs (an upward stream above that lifts
          it, below that it sinks), 0 when the fan is off or past the stream's end;
  gap.dx, gap.dy  the offset from the role to the nearest point of the stream (0 inside it), over the level's width
          and height as the other offsets;
  length  the stream's length / 20 tiles.
All other ego3 inputs are features.py's, on the state with the live bodies above.
"""
from __future__ import annotations

import math

import numpy as np

from features import EGO3_DEVICES, MOVING_SOLID_TYPES, EgocentricEncoder, egocentric_names

LIVE_TYPES = ('pulley', 'hanging', 'roman', 'ball', 'window')
TILE = 32.  # map px per tile, and per Box2D metre in the game
TRAVEL_SCALE = 256.  # px per unit of travel (8 tiles, as features.py's properties / 8)
CIRCLE_SIDES = 12
DYNAMIC = 2
SAMPLES = 8  # coverage samples per tile side (4 px apart on 32 px tiles, as map_check/static_check.py measures)
ANGLE_FIELDS = ('angle', 'turn')  # ego3 only, per device slot
ROUND_TYPES = ('ball',)
WIND_STREAMS = 2  # ego3 only: the nearest fans' air streams
WIND_FIELDS = ('on', 'inside', 'along', 'across', 'dir.dx', 'dir.dy', 'push', 'gap.dx', 'gap.dy', 'length')
WIND_FORCE = 100.  # N, the game's fan force at full strength (times 1.2 + 0.2 sin(t))
PUSH_SCALE = 4.  # push = force / weight / PUSH_SCALE
WIND_LENGTH_TILES = 20.


def angle_names():
    """The 12 inputs LiveEgoEncoder's ego3 adds to features.py's: angle and turn of each of the 6 device slots."""
    return [f'device_near{k}.{n}' for k in range(EGO3_DEVICES) for n in ANGLE_FIELDS]


def wind_names():
    """The 20 inputs for the 2 nearest fans' air streams (LiveEgoEncoder's ego3)."""
    return [f'wind_near{k}.{n}' for k in range(WIND_STREAMS) for n in WIND_FIELDS]


def observation_names(observation):
    """LiveEgoEncoder's feature names: 'ego' features.py's 354; 'ego3' features.py's 436 with angle_names() and
    wind_names() before steps_remaining_fraction (468)."""
    if observation not in ('ego', 'ego3'):
        raise ValueError('ego_obs_v2 has the ego and ego3 observations only.')
    names = egocentric_names(False, observation == 'ego3')
    return names[:-1] + angle_names() + wind_names() + names[-1:] if observation == 'ego3' else names


def circle(center, radius, sides=CIRCLE_SIDES):
    return [{'x': center['x'] + radius * math.cos(2 * math.pi * k / sides),
             'y': center['y'] + radius * math.sin(2 * math.pi * k / sides)} for k in range(sides)]


def live_ids(level, covered):
    """Devices read live: the LIVE_TYPES, and any moving solid type the capture has no fixtures for."""
    return tuple(e['id'] for e in level['entities'] if e.get('layer') == 'Objects' and e['id'] not in covered
                 and (e['type'] in LIVE_TYPES or e['type'] in MOVING_SOLID_TYPES))


def live_parts(device):
    if 'live_parts' not in device:
        raise ValueError(f"Device {device['id']} has no live parts: use ego_obs_v2.LiveEgoEnv, whose reader adds them.")
    return device['live_parts'] or []


def polygons(device):
    """A device's solid fixtures as polygons in map px."""
    out = []
    for part in live_parts(device):
        for shape in part['solids']:
            out.append(shape['vertices'] if 'vertices' in shape else circle(shape['center'], shape['radius']))
    return out


def shape_polygons(solids):
    """Solid shapes ({vertices} or {center, radius}) as polygons of {x, y} points (circles as 12-gons)."""
    return [s['vertices'] if 'vertices' in s else circle(s['center'], s['radius']) for s in solids]


def bounds(poly):
    xs = [p[0] for p in poly];ys = [p[1] for p in poly]
    return min(xs), max(xs), min(ys), max(ys)


def inside_mask(poly, X, Y):
    """Even-odd test of the points (X, Y) against poly, a list of (x, y)."""
    m = np.zeros(X.shape, bool)
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        if ay == by:continue
        m ^= ((ay > Y) != (by > Y)) & (X < (bx - ax) * (Y - ay) / (by - ay) + ax)
    return m


def added_tiles(solid, tile, ground, extra, samples=SAMPLES):
    """Free tiles that a polygon of extra touches and that ground and extra together cover at least half.
    solid: the grid's solid layer (rows x cols); ground, extra: polygons as lists of (x, y). Returns [(row, col)]."""
    rows, cols = solid.shape;touched = set()
    for poly in extra:
        x0, x1, y0, y1 = bounds(poly)
        for r in range(max(int(y0 // tile), 0), min(int(y1 // tile), rows - 1) + 1):
            for c in range(max(int(x0 // tile), 0), min(int(x1 // tile), cols - 1) + 1):
                touched.add((r, c))
    boxes = [(bounds(q), q) for q in ground + extra];out = []
    offsets = (np.arange(samples) + .5) * tile / samples
    for r, c in sorted(touched):
        if solid[r, c]:continue
        X, Y = np.meshgrid(c * tile + offsets, r * tile + offsets)
        m = np.zeros(X.shape, bool)
        for (x0, x1, y0, y1), q in boxes:
            if x1 > c * tile and x0 < (c + 1) * tile and y1 > r * tile and y0 < (r + 1) * tile:m |= inside_mask(q, X, Y)
        if m.mean() >= .5:out.append((r, c))
    return out


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def platform_ends(entity):
    """A platform's centre (map px) in state 0 and in state 1, or None (not a platform, or no usable properties)."""
    if entity.get('type') != 'platform':
        return None
    props = entity.get('properties') or {};start = entity.get('authored_center') or {}
    if not (number(start.get('x')) and number(start.get('y'))):
        return None
    x0, y0 = start['x'], start['y']
    if props.get('dtheta') is not None:
        theta, ox, oy = props['dtheta'], props.get('offsetX', 0), props.get('offsetY', 0)
        if not (number(theta) and number(ox) and number(oy)):
            return None
        px, py = x0 + TILE * ox, y0 + TILE * oy
        a = -math.radians(theta);rx, ry = x0 - px, y0 - py
        return (x0, y0), (px + rx * math.cos(a) - ry * math.sin(a), py + rx * math.sin(a) + ry * math.cos(a))
    dx, dy = props.get('dx', 0), props.get('dy', 0)
    if not (number(dx) and number(dy)):
        return None
    return (x0, y0), (x0 - TILE * dx, y0 - TILE * dy)


def travel_px(entity, device):
    """Where the platform goes if its state flips now, from where it is (map px): None if not a platform."""
    ends = platform_ends(entity);body = device.get('body') if device else None
    if ends is None or not body:
        return None
    if math.hypot(ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]) < 1.:
        return 0., 0.  # flipping does not move it
    target = ends[0] if device.get('raw_state') == 1 else ends[1]
    return target[0] - body['position']['x'], target[1] - body['position']['y']


def rest_angle(entity):
    """The angle (rad) a device started the level at: the capture's start pose, else 0 (the parts read live)."""
    angle = (entity.get('collision_reference_pose') or {}).get('angle_rad')
    return angle if number(angle) else 0.


def angle_value(entity, device):
    """The slot's angle input: (angle now - start angle) wrapped, / pi; 0 for round devices or without a body."""
    body = device.get('body') if device else None
    if entity.get('type') in ROUND_TYPES or not body or not number(body.get('angle_rad')):
        return 0.
    a = body['angle_rad'] - rest_angle(entity)
    return math.atan2(math.sin(a), math.cos(a)) / math.pi


def turn_value(entity, device):
    """The slot's turn input: how far (rad / pi, clipped) a dtheta platform turns if its state flips now."""
    props = entity.get('properties') or {};body = device.get('body') if device else None
    if entity.get('type') != 'platform' or not number(props.get('dtheta')) or not body or not number(body.get('angle_rad')):
        return 0.
    start = rest_angle(entity)
    target = start if device.get('raw_state') == 1 else start - math.radians(props['dtheta'])
    return float(np.clip((target - body['angle_rad']) / math.pi, -1., 1.))


def stream_frame(wind):
    """A fan's air stream in its own axes: origin (the fan body), u (the way it blows), n (u turned a right angle),
    and the stream box as [s0, s1] along u and [t0, t1] along n (map px), from winds.js's stream polygon."""
    o = (wind['position']['x'], wind['position']['y']);pts = [(v['x'], v['y']) for v in wind['stream']]
    if len(pts) < 3:
        raise ValueError(f"Fan {wind['id']} has no air stream polygon.")
    cx, cy = sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
    norm = math.hypot(cx - o[0], cy - o[1])
    if norm < 1e-6:
        raise ValueError(f"Fan {wind['id']}: its air stream is centred on the fan.")
    u = ((cx - o[0]) / norm, (cy - o[1]) / norm);n = (-u[1], u[0])
    s = [(x - o[0]) * u[0] + (y - o[1]) * u[1] for x, y in pts];t = [(x - o[0]) * n[0] + (y - o[1]) * n[1] for x, y in pts]
    return {'id': wind['id'], 'origin': o, 'u': u, 'n': n, 's': (min(s), max(s)), 't': (min(t), max(t)),
            'length_m': wind['length_m'], 'invert': wind.get('invert', False)}


def wind_values(frame, record, role, at, weight, time_ms, size):
    """The 10 inputs of one stream for a role standing at at=(x, y); record is the fan's d['wind'], size the level's
    (width, height) in px. Returns (distance from the role to the stream in px, values)."""
    (ox, oy), (ux, uy), (nx, ny) = frame['origin'], frame['u'], frame['n'];(s0, s1), (t0, t1) = frame['s'], frame['t']
    rx, ry = at[0] - ox, at[1] - oy;s = rx * ux + ry * uy;t = rx * nx + ry * ny
    ds = min(max(s, s0), s1) - s;dt = min(max(t, t0), t1) - t
    gx, gy = ds * ux + dt * nx, ds * uy + dt * ny
    on = bool(record) and record.get('blowing') is True
    inside = bool(record) and (record.get('inside') or {}).get(role) is True
    push = 0.
    if on and number(time_ms) and number(weight) and weight > 0 and number(frame['length_m']) and frame['length_m'] > 0:
        force = WIND_FORCE * (1.2 + .2 * math.sin(time_ms / 1000.)) * (1. - math.hypot(rx, ry) / TILE / frame['length_m'])
        push = max(force, 0.) / weight / PUSH_SCALE
    length = frame['length_m'] / WIND_LENGTH_TILES if number(frame['length_m']) else 0.
    return math.hypot(gx, gy), [float(on), float(inside), (s - s0) / (s1 - s0), (t - (t0 + t1) / 2) / ((t1 - t0) / 2),
                                ux, uy, push, gx / size[0], gy / size[1], length]


def slot_part(device, at):
    """The part that stands for the device in the slots: its nearest dynamic part (else nearest part) to at=(x, y)."""
    parts = live_parts(device)
    pool = [p for p in parts if p['body_type'] == DYNAMIC] or parts
    if not pool:
        return None
    return min(pool, key=lambda p: math.hypot(p['position']['x'] - at[0], p['position']['y'] - at[1]))


class LiveEgoEncoder(EgocentricEncoder):
    def __init__(self, level, velocity_scale=512., ray_limit=256., devices=False):
        """devices=False: the 354-value ego observation; True: the 468-value ego3 observation."""
        super().__init__(level, velocity_scale, ray_limit, subgoals=False, devices=devices)
        if devices:  # _device_values adds the angle and air stream inputs after features.py's device inputs
            self.names = observation_names('ego3');self.size = len(self.names)
        self.winds = None;self.weights = None  # set_winds (LiveEgoEnv.load_level), ego3 only
        self._role = None;self._time = None
        index = {n: i for i, n in enumerate(self.names)}
        self.travel_index = [(index[f'device_near{k}.travel.dx'], index[f'device_near{k}.travel.dy'])
                             for k in range(EGO3_DEVICES)] if devices else []
        self.live_ids = live_ids(level, set(self.moving_solid_ids))
        self._live = set(self.live_ids)
        self.static_parts = None  # set_static_parts (LiveEgoEnv.load_level)
        self.static_polys = [];self.static_tiles = []

    def set_static_parts(self, parts):
        """The devices' static solid bodies (static_parts.js): into the rays (those not read live) and the 9x7 grid."""
        if not isinstance(parts, list):
            raise ValueError(f'Cannot read the devices\' static solids: {parts}')
        known = {e['id'] for e in self.devices}
        if any(p['id'] not in known for p in parts):
            raise ValueError('A static solid belongs to a device the level capture does not have.')
        self.static_parts = [{**p, 'polygons': shape_polygons(p['solids'])} for p in parts]
        covered = self._live | set(self.moving_solid_ids)
        self.static_polys = [q for p in self.static_parts if p['id'] not in covered for q in p['polygons']]
        extra = [[(v['x'], v['y']) for v in q] for p in self.static_parts for q in p['polygons']]
        ground = [[(v['x'], v['y']) for v in q] for q in self.solids]
        g = self.grid;self.static_tiles = added_tiles(g.solid, g.tile, ground, extra)
        if self.static_tiles:
            layer = self.padded[0].copy()
            for r, c in self.static_tiles:layer[r + self.pad, c + self.pad] = 1.
            self.padded = [layer] + self.padded[1:]

    def _device_values(self, nearby, devices, p):
        values = super()._device_values(nearby, devices, p)
        for k in range(EGO3_DEVICES):
            if k >= len(nearby):
                values += [0.] * len(ANGLE_FIELDS);continue
            entity = nearby[k][6];device = devices.get(entity['id'])
            values += [angle_value(entity, device), turn_value(entity, device)]
        return values + self._wind_values(devices, p)

    def set_winds(self, data):
        """Every fan's air stream and the characters' weights (winds.js), for ego3's air stream inputs."""
        if not isinstance(data, dict) or 'winds' not in data:
            raise ValueError(f'Cannot read the fans\' air streams: {data}')
        known = {e['id'] for e in self.devices if e['type'] == 'wind'}
        if {w['id'] for w in data['winds']} != known:
            raise ValueError('The fans with an air stream differ from the level capture\'s fans.')
        self.winds = [stream_frame(w) for w in data['winds']]
        self.weights = dict(data['weights'])

    def _wind_values(self, devices, p):
        if self.winds is None:
            raise ValueError('The fans\' air streams are not set: use ego_obs_v2.LiveEgoEnv, or call set_winds.')
        weight = self.weights.get(self._role);streams = []
        for frame in self.winds:
            record = (devices.get(frame['id']) or {}).get('wind')
            streams.append(wind_values(frame, record, self._role, (p['x'], p['y']), weight, self._time, (self.width, self.height)))
        streams.sort(key=lambda item: item[0])
        values = []
        for k in range(WIND_STREAMS):
            values += streams[k][1] if k < len(streams) else [0.] * len(WIND_FIELDS)
        return values

    def _moving_solids(self, devices):
        out = super()._moving_solids(devices)
        for i in self.live_ids:
            out.extend(polygons(devices[i]))
        return out + self.static_polys

    def with_live_bodies(self, state, role):
        """The state with a body for every live device the reader has none for, as seen by role."""
        p = state['actors'][role]['body']['position']
        devices = []
        for d in state['devices']:
            if d['id'] in self._live and not d.get('body'):
                part = slot_part(d, (p['x'], p['y']))
                if part:
                    d = {**d, 'body': {'position': part['position'], 'velocity': part['velocity'], 'angle_rad': part['angle_rad']}}
            devices.append(d)
        return {**state, 'devices': devices}

    def encode(self, state, role, remaining):
        if self.static_parts is None:
            raise ValueError('The devices\' static solids are not set: use ego_obs_v2.LiveEgoEnv, or call set_static_parts.')
        if self.live_ids:
            state = self.with_live_bodies(state, role)
        self._role = role;self._time = state.get('game_time_ms')
        out = super().encode(state, role, remaining)
        if self.travel_index:
            devices = {d['id']: d for d in state['devices']}
            for (i, j), item in zip(self.travel_index, self._nearby):
                entity = item[6];move = travel_px(entity, devices.get(entity['id']))
                if move is not None:
                    out[i] = np.clip(move[0] / TRAVEL_SCALE, -1., 1.);out[j] = np.clip(move[1] / TRAVEL_SCALE, -1., 1.)
                elif entity['type'] == 'platform':
                    out[i] = out[j] = 0.
        return out
