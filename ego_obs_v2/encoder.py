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
"""
from __future__ import annotations

import math

import numpy as np

from features import MOVING_SOLID_TYPES, EgocentricEncoder

LIVE_TYPES = ('pulley', 'hanging', 'roman', 'ball', 'window')
CIRCLE_SIDES = 12
DYNAMIC = 2
SAMPLES = 8  # coverage samples per tile side (4 px apart on 32 px tiles, as map_check/static_check.py measures)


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


def slot_part(device, at):
    """The part that stands for the device in the slots: its nearest dynamic part (else nearest part) to at=(x, y)."""
    parts = live_parts(device)
    pool = [p for p in parts if p['body_type'] == DYNAMIC] or parts
    if not pool:
        return None
    return min(pool, key=lambda p: math.hypot(p['position']['x'] - at[0], p['position']['y'] - at[1]))


class LiveEgoEncoder(EgocentricEncoder):
    def __init__(self, level, velocity_scale=512., ray_limit=256.):
        super().__init__(level, velocity_scale, ray_limit, subgoals=False)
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
        return super().encode(state, role, remaining)
