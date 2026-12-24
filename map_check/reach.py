"""Is there a route on which both characters reach their doors? A physics-based search over a captured level.

Model (motion.py has the character physics):
* Geometry: the captured ground polygons plus every device's collision shape. Platforms sit at their start pose when
  their group is off and are moved by -32*(dx, dy) px, or turned by -dtheta degrees about their pivot, when it is on
  (both directions measured in the web game). Fans blow while (group state XOR invertInput) is on.
* A group is on while any of its levers is on or any of its buttons (pushers) is pressed (the game's MechManager).
  A character presses a button by standing on it, and switches a lever by standing next to it (either side). A box
  or ball resting on a button presses it too. A button sinks flat into the floor under any weight (its motor pushes
  with 5 N, a character weighs 30 N), so it is not an obstacle.
* Boxes, heavy boxes and balls can be pushed sideways by a character standing against them: they slide along their
  floor (up or down gentle slopes) until they hit a wall or tip over a ledge and drop straight down; they can also
  be left on any button on the way. Objects with nothing under them fall. A level with more than MAX_MOVABLE such
  objects keeps them where they start.
* Pulleys (two platforms on one rope) have three states: as the level starts, or one side lowered as far as it goes
  (until it or the other side hits something, or the other side reaches its wheel); standing on a side lowers it
  and carries whoever stands on either side. Weight is not compared (a box on one side does not stop a character
  lifting it), so pulley routes are optimistic.
* Seesaws (roman) are rebuilt from the level's polygon with the game's constructor (the capture has no shape for
  them): a bar resting on one end; standing on its high half tips it over to the other end.
* Hanging (swinging) platforms and windows stay where the level starts them.
* Movement of one character, per device state: standing spots every 4 px; walking between neighbouring spots (slopes
  up to about 50 degrees); jumps and walk-offs simulated frame by frame with 5 take-off speeds (full speed only with
  40 px of run-up) and 21 ways of steering in the air; fans lift a character to where the stream holds it, from
  where it can steer out. A move is lost when the body touches a liquid that kills that character.
* Both characters: a breadth-first search over (Fireboy's spot, Watergirl's spot, device states). One character
  moves at a time while the other stays put (and keeps pressing a button if it stands on one); standing on a moving
  platform carries a character along. The level counts as passable when both can stand at their doors at once.

Usage: python map_check/reach.py [level stems]  (default: every level in the web menu)
Writes map_check/results/reach/<level>.json; draw_route.py draws the route over the web screenshot.
"""
from __future__ import annotations
from collections import deque
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motion  # noqa: E402
from motion import FOOT, Field, Wind, jump_velocity, rasterize, simulate  # noqa: E402

WEB = HERE / 'web'
OUT = HERE / 'results' / 'reach'
ROLES = ('fireboy', 'watergirl')
KINDS = ('water', 'fire', 'green')
DEADLY = {'fireboy': ('water', 'green'), 'watergirl': ('fire', 'green')}
XSTEP = 4            # px between standing spots
YSTEP = 2
STATIC = ('window',)
MOVABLE = ('box', 'boxheavy', 'ball')
MAX_MOVABLE = 6
V0 = (-272.0, -136.0, 0.0, 136.0, 272.0)
POLICIES = [(d, d, 99.) for d in (-1, 0, 1)] + [(a, b, ts) for ts in (0.15, 0.3, 0.5)
                                               for a, b in ((1, 0), (1, -1), (-1, 0), (-1, 1), (0, 1), (0, -1))]
MAX_GRAPHS = 80
MAX_STATES = 20000
TIME_LIMIT = 1500     # s per level
PULLEY_HANGER = 64   # px: closest a pulley platform's top gets to its wheel


def csr(n, src, dst):
    """(indptr, indices) of a directed graph without duplicate edges."""
    if src.size:
        key = np.unique(src.astype(np.int64) * n + dst);src, dst = key // n, key % n
    order = np.argsort(src, kind='stable');src, dst = src[order], dst[order]
    indptr = np.zeros(n + 1, np.int64);np.add.at(indptr, src + 1, 1);indptr = np.cumsum(indptr)
    return indptr, dst.astype(np.int64)


def strong_components(n, indptr, indices):
    """Strongly connected component label of every node (Kosaraju, iterative)."""
    order, seen = [], np.zeros(n, bool)
    for s0 in range(n):
        if seen[s0]:continue
        stack = [(s0, int(indptr[s0]))];seen[s0] = True
        while stack:
            u, k = stack[-1]
            if k < indptr[u + 1]:
                stack[-1] = (u, k + 1);v = int(indices[k])
                if not seen[v]:seen[v] = True;stack.append((v, int(indptr[v])))
            else:
                stack.pop();order.append(u)
    # reverse graph
    src = np.repeat(np.arange(n), np.diff(indptr));rptr, rind = csr(n, indices, src)
    label = np.full(n, -1);c = 0
    for s0 in reversed(order):
        if label[s0] >= 0:continue
        label[s0] = c;stack = [s0]
        while stack:
            u = stack.pop()
            for v in rind[rptr[u]:rptr[u + 1]]:
                if label[v] < 0:label[v] = c;stack.append(int(v))
        c += 1
    return label


def pts(vs):
    return [(v['x'], v['y']) for v in vs]


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rotate(points, pivot, deg):
    a = math.radians(deg);c, s = math.cos(a), math.sin(a);px, py = pivot
    return [(px + (x - px) * c - (y - py) * s, py + (x - px) * s + (y - py) * c) for x, y in points]


def rect_poly(l, t, r, b):
    return [(l, t), (r, t), (r, b), (l, b)]


def seesaw(options):
    """A seesaw's bar (local polygon, rest angle) and base, from the game's roman constructor (mpx(v) = -32 v)."""
    P, x, y = options['polygon'], options['x'], options['y']
    pxm = lambda v: -v / 32
    if P[0][0] == P[1][0]:
        m = 2 * pxm(P[2][0] - P[1][0]);k = pxm(P[1][1] - P[0][1]);d = -math.atan(k / (m / 2))
    else:
        m = 2 * pxm(P[1][0] - P[0][0]);k = pxm(P[1][1] - P[0][1]);d = math.atan(k / (m / 2))
    f = 0.6
    hx, hy = P[1][0] + x - 32, P[1][1] + y + 32
    local = [(-32 * a, -32 * b) for a, b in ((-m / 2, -f / 2), (m / 2, -f / 2), (m / 2 - 2, f / 2), (-m / 2 + 2, f / 2))]
    gy = hy + 32 * k
    return {'pivot': (hx, hy), 'angle': d, 'local': local, 'base': [(hx + 32, gy), (hx, gy - 32 * k), (hx - 32, gy)]}


class Level:
    """Static geometry, liquids and devices of one captured level.

    A device state ("dev") is (lever bits, seesaw tilts, pulley states, movable object positions)."""

    def __init__(self, data, extra=None):
        self.data = data;m = data['map']
        self.W, self.H = m['width_px'], m['height_px']
        self.ground = [pts(p['vertices']) for p in data['physics']['ground_polygons_map_pixels']]
        self.hazard = {}
        for kind in KINDS:
            polys = [pts(f['vertices_map_pixels']) for pool in data['liquids'] if pool['kind'] == kind
                     for f in pool['collision_fixtures_map_pixels']]
            self.hazard[kind] = Field(rasterize(polys, self.W, self.H), outside_solid=False)
        self.doors = {e['role']: (e['goal_anchor']['x'], e['goal_anchor']['y']) for e in data['entities'] if e['type'] == 'door'}
        self.starts = {r: (p['x'], p['y']) for r, p in data['starts'].items()}
        objects = [e for e in data['entities'] if e.get('layer') == 'Objects']
        self.levers, self.pushers, self.platforms, self.winds, self.static = [], [], [], [], []
        self.objects, self.pulleys, self.seesaws, self.notes = [], [], [], []
        for e in objects:
            p = e.get('properties', {});grp = p.get('group')
            solid = [pts(f['vertices_map_pixels']) for f in e.get('collision_fixture_snapshot') or []
                     if not f.get('sensor') and len(f['vertices_map_pixels']) >= 3]
            if e['type'] == 'ball':  # a 0.4 m circle; the capture keeps no circle radius, so use its bounding square
                c = (e.get('collision_reference_pose') or {}).get('position') or e['authored_center']
                solid = [rect_poly(c['x'] - 12.8, c['y'] - 12.8, c['x'] + 12.8, c['y'] + 12.8)]
            if e['type'] == 'lever':
                self.levers.append({'id': e['id'], 'group': grp, 'x': e['authored_center']['x'], 'y': e['authored_center']['y'],
                                    'state': int(e.get('initial_state', 0))})
            elif e['type'] == 'pusher':
                # A button sinks 0.7 m (22 px, more than its 19 px height) under any weight: the game's motor pushes
                # it up with 5 N against a character's 30 N. So it is modelled as pressed flat into the floor.
                ys = [y for poly in solid for _, y in poly] or [e['authored_center']['y']]
                self.pushers.append({'id': e['id'], 'group': grp, 'x': e['authored_center']['x'], 'top': min(ys), 'base': max(ys),
                                     'polys': solid})
            elif e['type'] == 'platform':
                ctr = e.get('collision_reference_pose', {}).get('position') or e['authored_center']
                pivot = (ctr['x'] + 32 * p.get('offsetX', 0), ctr['y'] + 32 * p.get('offsetY', 0))
                self.platforms.append({'id': e['id'], 'group': grp, 'polys': solid, 'dx': p.get('dx', 0), 'dy': p.get('dy', 0),
                                       'dtheta': p.get('dtheta'), 'pivot': pivot, 'state': int(e.get('initial_state', 0))})
            elif e['type'] == 'wind':
                sensor = [pts(f['vertices_map_pixels']) for f in e.get('collision_fixture_snapshot') or [] if f.get('sensor')]
                if not sensor:continue
                base = np.mean([pt for poly in solid for pt in poly], axis=0) if solid else np.array([e['authored_center']['x'], e['authored_center']['y']])
                stream = np.mean(sensor[0], axis=0)
                direction = stream - base
                self.winds.append({'id': e['id'], 'group': grp, 'state': int(e.get('initial_state', 1)), 'invert': bool(p.get('invertInput')),
                                   'wind': Wind(sensor[0], base, direction, 32 * p.get('length', 10))})
                self.static.append(('wind_base', solid))
            elif e['type'] == 'pulley':
                pl = e.get('pulley') or {}
                rects = [(q['left'], q['top'], q['right'], q['bottom']) for q in pl.get('platforms') or [] if q]
                anchors = [(a['x'], a['y']) for a in pl.get('anchors') or [] if a]
                if len(rects) == 2 and len(anchors) == 2:
                    # pair each platform with the wheel above it
                    if abs(anchors[0][0] - (rects[0][0] + rects[0][2]) / 2) > abs(anchors[1][0] - (rects[0][0] + rects[0][2]) / 2):
                        anchors = anchors[::-1]
                    self.pulleys.append({'id': e['id'], 'sides': rects, 'anchors': anchors})
                else:
                    for r in rects:self.static.append(('pulley', [rect_poly(*r)]))
            elif e['type'] == 'hanging':
                part = (e.get('hanging') or {}).get('platform')
                if part:self.static.append(('hanging', [rect_poly(part['left'], part['top'], part['right'], part['bottom'])]))
            elif e['type'] in MOVABLE:
                if not solid:continue
                xs = [x for poly in solid for x, _ in poly];ys = [y for poly in solid for _, y in poly]
                self.objects.append({'id': e['id'], 'kind': e['type'], 'w': max(xs) - min(xs), 'h': max(ys) - min(ys),
                                     'pos0': (round(min(xs)), round(min(ys)))})
            elif e['type'] in STATIC:
                self.static.append((e['type'], solid))
        for o in (extra or {}).get('objects', []):
            if o.get('type') == 'roman' and o.get('options', {}).get('polygon'):
                sw = seesaw(o['options']);self.seesaws.append(sw);self.static.append(('roman_base', [sw['base']]))
        if len(self.objects) > MAX_MOVABLE:
            self.notes.append(f'{len(self.objects)} boxes/balls: kept where they start (more than {MAX_MOVABLE})')
            for o in self.objects:self.static.append((o['kind'], [rect_poly(*self.obj_rect(o, o['pos0']))]))
            self.objects = []
        signal_groups = {d['group'] for d in self.levers + self.pushers}
        self.groups = sorted({d['group'] for d in self.platforms + self.winds} & signal_groups, key=str)
        base = list(self.ground) + [q for _, sp in self.static for q in sp] + [q for p in self.platforms for q in p['polys']] \
            + [self.seesaw_poly(i, 0) for i in range(len(self.seesaws))]
        self.base_field = Field(rasterize(base, self.W, self.H))
        for pu in self.pulleys:pu['travel'] = self._pulley_travel(pu)
        self.modelled = sorted({e['type'] for e in objects if e['type'] in MOVABLE + ('pulley', 'roman')})
        self.fixed = sorted({e['type'] for e in objects if e['type'] in ('hanging', 'window')} |
                            ({'box/ball'} if self.notes else set()))

    # ------------------------------------------------------------ devices
    def dev0(self):
        bits = sum(lv['state'] << i for i, lv in enumerate(self.levers))
        return (bits, tuple(0 for _ in self.seesaws), tuple(0 for _ in self.pulleys), tuple(o['pos0'] for o in self.objects))

    @staticmethod
    def obj_rect(o, pos):
        return (pos[0], pos[1], pos[0] + o['w'], pos[1] + o['h'])

    def objects_on_pushers(self, objs):
        pressed = set()
        for o, pos in zip(self.objects, objs):
            l, t, r, b = self.obj_rect(o, pos);cx = (l + r) / 2
            for p in self.pushers:
                if abs(cx - p['x']) < 28 and -14 < b - p['base'] < 8:pressed.add(p['id'])
        return pressed

    def group_states(self, dev, pressed):
        """{group: 0/1} for the controllable groups, from lever states (bit i = self.levers[i]) and pressed buttons."""
        bits = dev[0];pressed = set(pressed) | self.objects_on_pushers(dev[3])
        on = {g: 0 for g in self.groups}
        for i, lv in enumerate(self.levers):
            if lv['group'] in on and (bits >> i) & 1:on[lv['group']] = 1
        for p in self.pushers:
            if p['group'] in on and p['id'] in pressed:on[p['group']] = 1
        return on

    def geometry_key(self, states, dev):
        plat = tuple(states[p['group']] if p['group'] in states else p['state'] for p in self.platforms)
        wind = tuple(self.wind_on(w, states) for w in self.winds)
        return plat, wind, dev[1], dev[2], dev[3]

    def wind_on(self, w, states):
        s = states[w['group']] if w['group'] in states else w['state']
        return int(bool(s) != w['invert'])

    # Switched on, a platform slides by -32*(dx, dy) map px, or turns by -dtheta degrees (map coordinates, y down)
    # about centre + 32*(offsetX, offsetY): both measured in the web game (forest_01, forest_02, forest_07).
    def platform_polys(self, p, s):
        if not s:return p['polys']
        if p['dtheta']:
            return [rotate(poly, p['pivot'], -p['dtheta']) for poly in p['polys']]
        return [[(x - 32 * p['dx'], y - 32 * p['dy']) for x, y in poly] for poly in p['polys']]

    def platform_shift(self, p, s0, s1, x, y):
        """Where a rider at (x, y) is taken when platform p goes from state s0 to s1."""
        if s0 == s1:return x, y
        sign = 1 if s1 > s0 else -1
        if p['dtheta']:
            (nx, ny), = rotate([(x, y)], p['pivot'], -sign * p['dtheta']);return nx, ny
        return x - sign * 32 * p['dx'], y - sign * 32 * p['dy']

    def seesaw_angle(self, i, s):
        return self.seesaws[i]['angle'] * (1 if s == 0 else -1)

    def seesaw_poly(self, i, s):
        sw = self.seesaws[i];a = self.seesaw_angle(i, s);c, sn = math.cos(a), math.sin(a);hx, hy = sw['pivot']
        return [(hx + x * c - y * sn, hy + x * sn + y * c) for x, y in sw['local']]

    def seesaw_high_side(self, i, s):
        """+1 when the right end is up, -1 when the left end is."""
        poly = self.seesaw_poly(i, s);x, _ = min(poly, key=lambda p: p[1])
        return 1 if x > self.seesaws[i]['pivot'][0] else -1

    def _room(self, rect, direction, limit):
        """How far (px) rect can move down (+1) or up (-1) before it touches the start geometry."""
        l, t, r, b = rect;d = np.arange(2, limit + 2, 2, dtype=float)
        hit = self.base_field.box(np.full(d.size, l + 2.), np.full(d.size, r - 2.), t + direction * d + 1, b + direction * d - 1)
        k = np.nonzero(hit)[0]
        return float(d[k[0]] - 2) if k.size else float(limit)

    def _pulley_travel(self, pu):
        (a, b), (wa, wb) = pu['sides'], pu['anchors']
        up_a = max(0., min(self._room(a, -1, 800), a[1] - wa[1] - PULLEY_HANGER))
        up_b = max(0., min(self._room(b, -1, 800), b[1] - wb[1] - PULLEY_HANGER))
        return min(self._room(a, 1, 800), up_b), min(self._room(b, 1, 800), up_a)

    def pulley_offsets(self, i, s):
        """(dy of side A, dy of side B) in pulley state s: 0 start, 1 side A lowered, 2 side B lowered."""
        ta, tb = self.pulleys[i]['travel']
        return (0., 0.) if s == 0 else (ta, -ta) if s == 1 else (-tb, tb)

    def pulley_rects(self, i, s):
        offs = self.pulley_offsets(i, s)
        return [(l, t + o, r, b + o) for (l, t, r, b), o in zip(self.pulleys[i]['sides'], offs)]

    def parts(self, key):
        """Moving solid parts for a geometry key: [(tag, polys)]."""
        plat, _, tilts, pulls, objs = key;out = []
        for j, (p, s) in enumerate(zip(self.platforms, plat)):out.append((('plat', j), self.platform_polys(p, s)))
        for i, s in enumerate(tilts):out.append((('see', i), [self.seesaw_poly(i, s)]))
        for i, s in enumerate(pulls):
            for side, r in enumerate(self.pulley_rects(i, s)):out.append((('pul', i, side), [rect_poly(*r)]))
        for i, (o, pos) in enumerate(zip(self.objects, objs)):out.append((('obj', i), [rect_poly(*self.obj_rect(o, pos))]))
        return out

    def carry_point(self, tag, key0, key1, x, y):
        """Where a character standing on part tag is taken when the geometry goes from key0 to key1."""
        if tag[0] == 'plat':
            j = tag[1];return self.platform_shift(self.platforms[j], key0[0][j], key1[0][j], x, y)
        if tag[0] == 'see':
            i = tag[1];a = math.degrees(self.seesaw_angle(i, key1[2][i]) - self.seesaw_angle(i, key0[2][i]))
            (nx, ny), = rotate([(x, y)], self.seesaws[i]['pivot'], a);return nx, ny
        if tag[0] == 'pul':
            i, side = tag[1], tag[2]
            return x, y + self.pulley_offsets(i, key1[3][i])[side] - self.pulley_offsets(i, key0[3][i])[side]
        i = tag[1];(x0, y0), (x1, y1) = key0[4][i], key1[4][i]
        return x + x1 - x0, y + y1 - y0


class Graph:
    """Standing spots and moves of both characters for one geometry key."""

    def __init__(self, level, key):
        t0 = time.time()
        self.level = level;self.key = key;wind_states = key[1]
        self.parts = level.parts(key)
        polys = list(level.ground) + [q for _, sp in level.static for q in sp]
        self.fixed_polys = polys + [q for tag, pp in self.parts if tag[0] != 'obj' for q in pp]
        self.obj_polys = [pp[0] for tag, pp in self.parts if tag[0] == 'obj']
        self.solid = Field(rasterize(self.fixed_polys + self.obj_polys, level.W, level.H))
        self.winds = [w['wind'] for w, on in zip(level.winds, wind_states) if on]
        self.hazards = [level.hazard[k] for k in KINDS]
        self._nodes()
        self._edges()
        self.seconds = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- standing spots
    def _nodes(self):
        L = self.level
        xs = np.arange(16, L.W - 15, XSTEP, dtype=float);ys = np.arange(0, L.H, YSTEP, dtype=float)
        X, Y = np.meshgrid(xs, ys)
        free = ~self.solid.body(X, Y, motion.SHRINK)
        below = self.solid.body(X, Y + YSTEP, motion.SHRINK)
        ok = free & below
        # inside a blowing upward stream nobody stands still
        for w in self.winds:
            if w.upward:
                ok &= ~w.inside(X, Y)[0]
        r, c = np.nonzero(ok)
        self.nx = X[r, c];self.ny = Y[r, c];self.col = c
        self.n_stand = len(self.nx)
        touch = np.zeros(self.n_stand, np.int8)
        for k, hz in enumerate(self.hazards):
            touch |= hz.body(self.nx, self.ny, 1.0).astype(np.int8) << k
        self.node_touch = touch
        order = np.lexsort((self.ny, self.col))
        self.nx, self.ny, self.col, self.node_touch = self.nx[order], self.ny[order], self.col[order], self.node_touch[order]
        self.by_col = {}
        for i, cc in enumerate(self.col):self.by_col.setdefault(int(cc), []).append(i)
        # riders: which moving part (index into self.parts) holds each spot up
        self.rider = np.full(self.n_stand, -1)
        for j, (_, pp) in enumerate(self.parts):
            if not pp:continue
            f = Field(rasterize(pp, L.W, L.H), outside_solid=False)
            on = f.box(self.nx - 6, self.nx + 6, self.ny + FOOT - 1, self.ny + FOOT + 4)
            self.rider[on] = j

    def find(self, x, y, tol=6, cols=1):
        c = int(round((x - 16) / XSTEP));best = None
        for cc in range(c - cols, c + cols + 1):
            for i in self.by_col.get(cc, ()):
                d = abs(self.ny[i] - y) + abs(self.nx[i] - x) * 0.25
                if abs(self.ny[i] - y) <= tol and (best is None or d < best[0]):best = (d, i)
        return None if best is None else best[1]

    # ---------------------------------------------------------------- moves
    def _edges(self):
        L = self.level;n = self.n_stand;src, dst, tch = [], [], []
        # walking between neighbouring spots
        right = np.full(n, -1);left = np.full(n, -1)
        for i in range(n):
            for j in self.by_col.get(int(self.col[i]) + 1, ()):
                dy = self.ny[j] - self.ny[i]
                if -5.5 <= dy <= 6.5 and not self.solid.body(np.array([(self.nx[i] + self.nx[j]) / 2]), np.array([min(self.ny[i], self.ny[j]) - 1]), motion.SHRINK)[0]:
                    right[i] = j;left[j] = i;break
        for i in range(n):
            for j in (right[i], left[i]):
                if j >= 0:src.append(i);dst.append(j);tch.append(self.node_touch[i] | self.node_touch[j])
        # run-up available behind each spot (px)
        run_r = np.zeros(n);run_l = np.zeros(n)
        for i in range(n):  # spots are sorted by column, so left neighbours come first
            if left[i] >= 0:run_r[i] = run_r[left[i]] + XSTEP
        for i in range(n - 1, -1, -1):
            if right[i] >= 0:run_l[i] = run_l[right[i]] + XSTEP
        self.left, self.right = left, right
        # take-off spots: every 8 px, plus ledge ends
        origin = (self.col % 2 == 0) | (left < 0) | (right < 0)
        o = np.nonzero(origin)[0]
        starts = []  # (node, x, y, vx, vy, d1, d2, ts)
        for v in V0:
            need = 40 if abs(v) > 200 else 12 if abs(v) > 0 else 0
            ok = o[(run_r[o] >= need) if v > 0 else (run_l[o] >= need) if v < 0 else np.ones(o.size, bool)]
            vx, vy = jump_velocity(np.full(ok.size, v))
            for d1, d2, ts in POLICIES:
                starts.append((ok, self.nx[ok], self.ny[ok] - 0.5, vx, vy, d1, d2, ts))
        # walking off a ledge end
        for d, nb in ((1, right), (-1, left)):
            e = np.nonzero(nb < 0)[0]
            for d1, d2, ts in ((d, d, 99.), (0, 0, 99.), (d, 0, 0.12), (d, -d, 0.2), (d, -d, 0.35)):
                starts.append((e, self.nx[e] + d * 2, self.ny[e] - 0.5, np.full(e.size, d * 200.), np.zeros(e.size), d1, d2, ts))
        # standing in a fan's stream, or stepping into it
        self._hover = []
        for w in self.winds:
            if not w.upward:continue
            x0, x1, y0, y1 = w.bbox
            hx = np.arange(x0 + 8, x1 - 7, 8.0)
            if hx.size == 0:hx = np.array([(x0 + x1) / 2])
            # rise from the bottom of the stream with no keys: where the air holds the body
            st, fx, fy, _, _ = simulate(self.solid, [], [w], hx, np.full(hx.size, y1 - 50.), 0., 0., 0, 0, 99., frames=360, height=L.H)
            for x, y, s in zip(fx, fy, st):
                if s == motion.AIRBORNE and w.inside(np.array([x]), np.array([y]))[0][0]:
                    self._hover.append((w, float(x), float(y)))
        nh = len(self._hover)
        self.hx = np.array([h[1] for h in self._hover]);self.hy = np.array([h[2] for h in self._hover])
        for i in range(nh):  # drift across the stream
            for j in range(nh):
                if i != j and self._hover[i][0] is self._hover[j][0] and abs(self.hx[i] - self.hx[j]) <= 9:
                    src.append(n + i);dst.append(n + j);tch.append(0)
        if nh:
            hid = np.arange(nh)
            for d1, d2, ts in POLICIES:
                starts.append((n + hid, self.hx, self.hy, np.zeros(nh), np.zeros(nh), d1, d2, ts))
        # fly everything at once
        node = np.concatenate([s[0] for s in starts]);X = np.concatenate([s[1] for s in starts]);Y = np.concatenate([s[2] for s in starts])
        VX = np.concatenate([s[3] for s in starts]);VY = np.concatenate([s[4] for s in starts])
        D1 = np.concatenate([np.full(s[0].size, s[5]) for s in starts]);D2 = np.concatenate([np.full(s[0].size, s[6]) for s in starts])
        TS = np.concatenate([np.full(s[0].size, s[7]) for s in starts])
        st, fx, fy, _, touched = simulate(self.solid, self.hazards, self.winds, X, Y, VX, VY, D1, D2, TS, frames=240, height=L.H)
        self.trajectories = int(node.size)
        start_touch = np.where(node < n, self.node_touch[np.minimum(node, n - 1)], 0)
        for k in range(node.size):
            if st[k] == motion.LANDED:
                j = self.find(fx[k], fy[k], tol=6, cols=2)
                if j is None:j = self.find(fx[k], fy[k] + 6, tol=10, cols=3)
                if j is not None:src.append(int(node[k]));dst.append(j);tch.append(int(touched[k] | start_touch[k] | self.node_touch[j]))
            elif st[k] == motion.AIRBORNE and nh:
                inside = [h for h in range(nh) if self._hover[h][0].inside(np.array([fx[k]]), np.array([fy[k]]))[0][0]]
                if inside:
                    h = min(inside, key=lambda h: abs(self.hx[h] - fx[k]))
                    src.append(int(node[k]));dst.append(n + h);tch.append(int(touched[k] | start_touch[k]))
        self.N = n + nh
        self.src = np.array(src, np.int64);self.dst = np.array(dst, np.int64);self.touch = np.array(tch, np.int8)
        self.adj = {}
        for role in ROLES:
            mask = sum(1 << KINDS.index(k) for k in DEADLY[role])
            ok = (self.touch & mask) == 0
            # spots that kill the role are not usable at all
            bad = np.zeros(self.N, bool);bad[:n] = (self.node_touch & mask) != 0
            ok &= ~bad[self.src] & ~bad[self.dst]
            indptr, indices = csr(self.N, self.src[ok], self.dst[ok])
            self.adj[role] = (indptr, indices, bad, strong_components(self.N, indptr, indices))

    def xy(self, i):
        return (float(self.nx[i]), float(self.ny[i])) if i < self.n_stand else (float(self.hx[i - self.n_stand]), float(self.hy[i - self.n_stand]))

    def door_nodes(self, role):
        dx, dy = self.level.doors[role];target = dy - FOOT
        return [i for i in range(self.n_stand) if abs(self.nx[i] - dx) <= 20 and abs(self.ny[i] - target) <= 12]

    def lever_nodes(self, lever):
        target = lever['y'] - FOOT  # the arm's pivot sits on the floor (checked for every lever in the menu)
        return [i for i in range(self.n_stand) if abs(self.nx[i] - lever['x']) <= 44 and abs(self.ny[i] - target) <= 10]

    def pusher_nodes(self, pusher):
        target = pusher['base'] - FOOT  # standing on the button pressed flat
        return [i for i in range(self.n_stand) if abs(self.nx[i] - pusher['x']) <= 20 and -8 <= self.ny[i] - target <= 6]


class Search:
    """Both characters, one move at a time, over (Fireboy spot, Watergirl spot, device state)."""

    def __init__(self, level, log=print):
        self.L = level;self.graphs = {};self.log = log;self.fields = {}

    def graph(self, dev, pressed):
        key = self.L.geometry_key(self.L.group_states(dev, pressed), dev)
        if key not in self.graphs:
            if len(self.graphs) >= MAX_GRAPHS:raise RuntimeError(f'more than {MAX_GRAPHS} device states')
            g = Graph(self.L, key);self.graphs[key] = g
            g.doors = {r: set(g.door_nodes(r)) for r in ROLES}
            g.levers = [set(g.lever_nodes(lv)) for lv in self.L.levers]
            g.pushers = [set(g.pusher_nodes(p)) for p in self.L.pushers]
            g.part_index = {tag: j for j, (tag, _) in enumerate(g.parts)}
            # one representative spot per strongly connected region, except spots that matter on their own
            g.keep = set().union(*g.pushers) | set(np.nonzero(g.rider >= 0)[0].tolist())
            # spots a sideways-sliding bar sweeps keep their own representative: where a character waits there matters
            g.zone = self.sweep_zones(g)
            g.rep = {};g.label = {}
            for role in ROLES:
                scc = g.adj[role][3];lab = scc.astype(np.int64).copy();pairs = {};base = int(scc.max()) + 1
                for v in np.nonzero(g.zone)[0].tolist():
                    lab[v] = base + pairs.setdefault((int(scc[v]), int(g.zone[v])), len(pairs))
                rep = np.full(int(lab.max()) + 1, g.N, np.int64)
                np.minimum.at(rep, lab, np.arange(g.N));g.rep[role] = rep;g.label[role] = lab
            self.log(f'    device state {len(self.graphs)}: {g.n_stand} spots, {len(g._hover)} hover points, '
                     f'{g.trajectories} flights, {g.seconds}s')
        return self.graphs[key]

    def canon(self, g, role, node):
        """The spot that stands for node: itself if it presses a button, rides a moving part or is a door spot."""
        if node in g.keep or node in g.doors[role]:return node
        return int(g.rep[role][g.label[role][node]])

    def sweep_zones(self, g):
        """For each spot, a bit for every sideways-sliding platform whose sweep (both end positions and between) it stands in."""
        L = self.L;z = np.zeros(g.N, np.int64);x = np.asarray(g.nx, float);y = np.asarray(g.ny, float)
        for j, p in enumerate(L.platforms):
            if p['dtheta'] or not p['polys']:continue
            dx, dy = L.platform_shift(p, 0, 1, 0., 0.)
            if abs(dx) <= abs(dy):continue
            xs = [a for q in p['polys'] for a, _ in q];ys = [b for q in p['polys'] for _, b in q]
            l, r, top, bot = min(xs) + min(0., dx), max(xs) + max(0., dx), min(ys), max(ys)
            inside = (x + 14 > l) & (x - 14 < r) & (y - 21.5 < bot) & (y + FOOT > top + 2)
            z[:g.n_stand][inside] |= np.int64(1) << np.int64(j % 63)
        return z

    def pressed_by(self, g, node):
        return {p['id'] for p, zone in zip(self.L.pushers, g.pushers) if node in zone}

    def settle(self, g, xy):
        """Spot in graph g for a character at xy (after the devices changed): the same spot, or where it falls to."""
        if xy is None:return None
        x, y = xy
        i = g.find(x, y, tol=4, cols=1)
        if i is not None:return i
        for h in range(len(g._hover)):
            if abs(g.hx[h] - x) < 6 and abs(g.hy[h] - y) < 20:return g.n_stand + h
        st, fx, fy, _, _ = simulate(g.solid, [], g.winds, [x], [y - 1], 0., 0., 0, 0, 99., frames=300, height=self.L.H)
        if st[0] == motion.LANDED:
            return g.find(fx[0], fy[0], tol=6, cols=2)
        return None

    def carry(self, g0, g1, node):
        """A character on node in g0 after the devices switched to g1: carried by the part under it, then settled."""
        if node is None:return None
        x0, y0 = x, y = g0.xy(node)
        if node < g0.n_stand and g0.rider[node] >= 0:
            x, y = self.L.carry_point(g0.parts[g0.rider[node]][0], g0.key, g1.key, x, y)
            # a part that slides into a wall leaves its rider at the wall: stop where the body last fits
            n = int(max(abs(x - x0), abs(y - y0)) // 2) + 1
            for k in range(n, -1, -1):
                tx, ty = x0 + (x - x0) * k / n, y0 + (y - y0) * k / n
                if not g1.solid.body(np.array([tx]), np.array([ty]), motion.SHRINK)[0]:
                    x, y = tx, ty;break
        else:
            x, y = self.swept(g0, g1, x, y)
        return self.settle(g1, (x, y))

    def swept(self, g0, g1, x, y):
        """A sideways-sliding platform shoves a character standing in its way to its far side (forest_15's bars)."""
        L = self.L;x_orig = x;best = None
        for j, p in enumerate(L.platforms):
            s0, s1 = g0.key[0][j], g1.key[0][j]
            if p['dtheta'] or s0 == s1 or not p['polys']:continue
            dx, dy = L.platform_shift(p, s0, s1, 0., 0.)
            if abs(dx) <= abs(dy):continue
            xs = [a for q in p['polys'] for a, _ in q];ys = [b for q in p['polys'] for _, b in q]
            off0 = L.platform_shift(p, 0, s0, 0., 0.)[0]
            l0, r0, top, bot = min(xs) + off0, max(xs) + off0, min(ys), max(ys)
            if not (y - 21.5 < bot and y + FOOT > top):continue
            nx = None;x = x_orig
            if dx < 0 and x + 14 > l0 + dx and x - 14 < l0:nx = l0 + dx - 15
            if dx > 0 and x - 14 < r0 + dx and x + 14 > r0:nx = r0 + dx + 15
            if nx is None:continue
            # the shoved character lands where its body fits: a little further on, or lower down (it then falls)
            for ty in np.arange(y, y + 100, 4.):
                hit = [ex for ex in (nx, nx + 4 * np.sign(dx), nx + 8 * np.sign(dx))
                       if not g1.solid.body(np.array([ex]), np.array([ty]), motion.SHRINK)[0]]
                if hit:
                    if best is None or abs(hit[0] - x_orig) > abs(best[0] - x_orig):best = (hit[0], float(ty))
                    break
        return (x_orig, y) if best is None else best

    # ---------------------------------------------------------------- boxes and balls
    def fixed_polys(self, key):
        k = key[:4]
        if k not in self.fields:
            L = self.L
            self.fields[k] = list(L.ground) + [q for _, sp in L.static for q in sp] + \
                [q for tag, pp in L.parts(key) if tag[0] != 'obj' for q in pp]
        return self.fields[k]

    @staticmethod
    def _box(f):
        return lambda x0, x1, y0, y1: bool(f.box(np.array([float(x0)]), np.array([float(x1)]), np.array([float(y0)]), np.array([float(y1)]))[0])

    def normalize(self, dev, pressed):
        """Drop boxes and balls with nothing under them (and lift any a platform moved into), until nothing changes."""
        L = self.L
        if not L.objects:return dev
        for _ in range(4):
            key = L.geometry_key(L.group_states(dev, pressed), dev)
            polys = self.fixed_polys(key);objs = list(dev[3]);changed = False
            for i in sorted(range(len(objs)), key=lambda i: -(objs[i][1] + L.objects[i]['h'])):
                o = L.objects[i];w, h = o['w'], o['h']
                others = [rect_poly(*L.obj_rect(L.objects[j], objs[j])) for j in range(len(objs)) if j != i]
                box = self._box(Field(rasterize(polys + others, L.W, L.H)))
                x, y = objs[i];y = float(y);k = 0
                while box(x + 1, x + w - 1, y + 1, y + h - 1) and k < 64:y -= 2;k += 1
                k = 0
                while not box(x + 2, x + w - 2, y + h, y + h + 3) and y < L.H and k < 600:y += 2;k += 1
                pos = (int(round(x)), int(round(y)))
                if pos != objs[i]:objs[i] = pos;changed = True
            if not changed:return dev
            dev = (dev[0], dev[1], dev[2], tuple(objs))
        return dev

    def pushes(self, g, dev, i, direction):
        """Where object i ends up when pushed right (+1) or left (-1): [(position, where the pusher stands)].
        It slides on its floor (steps of up to 6 px) until blocked, or tips over a ledge and drops; any rest on a
        button on the way is offered too."""
        L = self.L;o = L.objects[i];w, h = o['w'], o['h']
        others = [rect_poly(*L.obj_rect(L.objects[j], dev[3][j])) for j in range(len(L.objects)) if j != i]
        box = self._box(Field(rasterize(g.fixed_polys + others, L.W, L.H)))
        behind = lambda bx: bx - 15 if direction > 0 else bx + w + 15
        x, y = map(float, dev[3][i]);out = [];fell = False
        for _ in range(500):
            nx = x + 4 * direction;ny = None
            for dy in (0, -2, -4, -6):
                if not box(nx + 1, nx + w - 1, y + dy + 1, y + h + dy - 1):ny = y + dy;break
            if ny is None:break
            drop = 0
            while drop < 8 and not box(nx + 2, nx + w - 2, ny + h + drop, ny + h + drop + 2):drop += 2
            ny += drop
            centre = box(nx + w / 2 - 2, nx + w / 2 + 2, ny + h, ny + h + 8)
            sides = box(nx, nx + w / 2 - 1, ny + h, ny + h + 8) and box(nx + w / 2 + 1, nx + w, ny + h, ny + h + 8)
            if not (centre or sides):
                fx = nx + direction * w / 2
                if box(fx + 1, fx + w - 1, ny + 1, ny + h - 1):fx = nx
                fy = ny
                while fy < L.H and not box(fx + 1, fx + w - 1, fy + h, fy + h + 2):fy += 2
                out.append(((int(round(fx)), int(round(fy))), (behind(x), y + h - FOOT)));fell = True
                break
            x, y = nx, ny
            for p in L.pushers:
                if abs(x + w / 2 - p['x']) < 12 and -14 < y + h - p['base'] < 8:
                    out.append(((int(round(x)), int(round(y))), (behind(x), y + h - FOOT)))
        if not fell and (int(round(x)), int(round(y))) != tuple(dev[3][i]):
            out.append(((int(round(x)), int(round(y))), (behind(x), y + h - FOOT)))
        return out

    # ---------------------------------------------------------------- search
    def run(self):
        L = self.L
        dev0 = self.normalize(L.dev0(), set())
        g0 = self.graph(dev0, set())
        start = {r: self.settle(g0, L.starts[r]) for r in ROLES}
        if None in start.values():
            return {'passable': False, 'reason': 'a spawn point has no standing spot in the model'}
        # pushers pressed at the start by the spawns
        pressed = self.pressed_by(g0, start['fireboy']) | self.pressed_by(g0, start['watergirl'])
        g = self.graph(dev0, pressed)
        s0 = (g.xy(start['fireboy']), g.xy(start['watergirl']), dev0)
        parent = {s0: None};queue = deque([s0]);memo = {}
        reached = {r: False for r in ROLES};t0 = time.time()
        while queue:
            if time.time() - t0 > TIME_LIMIT:
                return {'passable': None, 'reason': f'search stopped after {TIME_LIMIT} s', 'reached_own_door': reached,
                        'joint_states': len(parent), 'device_states': len(self.graphs)}
            if len(parent) > MAX_STATES:
                return {'passable': None, 'reason': f'search stopped after {MAX_STATES} joint states', 'reached_own_door': reached,
                        'device_states': len(self.graphs)}
            s = queue.popleft()
            fb_xy, wg_xy, dev = s
            for mover in ROLES:
                partner = 'watergirl' if mover == 'fireboy' else 'fireboy'
                m_xy, p_xy = (fb_xy, wg_xy) if mover == 'fireboy' else (wg_xy, fb_xy)
                # the partner keeps pressing whatever it stands on
                g_all = self.graph(dev, set())
                p_node = self.settle(g_all, p_xy)
                p_press = frozenset(self.pressed_by(g_all, p_node)) if p_node is not None else frozenset()
                key = (mover, m_xy, dev, p_press)
                if key not in memo:memo[key] = self.moves(mover, m_xy, dev, p_press)
                for stop_xy, ndev, path in memo[key]:
                    # final devices: ndev, buttons under both characters
                    g_mid = self.graph(ndev, set(p_press))
                    stop = g_mid.find(*stop_xy, tol=1, cols=0)
                    m_press = self.pressed_by(g_mid, stop) if stop is not None else set()
                    ndev = self.normalize(ndev, set(p_press) | m_press)
                    g_end = self.graph(ndev, set(p_press) | m_press)
                    g_before = self.graph(dev, set(p_press) | (self.pressed_by(g_all, self.settle(g_all, m_xy)) or set()))
                    p_end = self.carry(g_before, g_end, self.settle(g_before, p_xy))
                    m_end = self.settle(g_end, stop_xy)
                    if p_end is None or m_end is None:continue
                    p_bad = g_end.adj[partner][2][p_end];m_bad = g_end.adj[mover][2][m_end]
                    if p_bad or m_bad:continue
                    m_end, p_end = self.canon(g_end, mover, m_end), self.canon(g_end, partner, p_end)
                    new = (g_end.xy(m_end), g_end.xy(p_end), ndev) if mover == 'fireboy' else (g_end.xy(p_end), g_end.xy(m_end), ndev)
                    if new in parent:continue
                    parent[new] = (s, mover, path, dev, ndev)
                    fb_n, wg_n = (m_end, p_end) if mover == 'fireboy' else (p_end, m_end)
                    reached['fireboy'] |= fb_n in g_end.doors['fireboy'];reached['watergirl'] |= wg_n in g_end.doors['watergirl']
                    if fb_n in g_end.doors['fireboy'] and wg_n in g_end.doors['watergirl']:
                        return {'passable': True, 'route': self.route(parent, new), 'joint_states': len(parent),
                                'device_states': len(self.graphs)}
                    queue.append(new)
        return {'passable': False, 'reason': 'no joint route found', 'reached_own_door': reached, 'joint_states': len(parent),
                'device_states': len(self.graphs)}

    def moves(self, mover, m_xy, dev0, p_press):
        """Stops a character can reach from m_xy while the partner presses p_press: [(xy, device state, path)]."""
        L = self.L;stops = [];seen_layers = set();queue = deque([(dev0, m_xy, [])])
        while queue:
            dev, entry_xy, prefix = queue.popleft()
            g = self.graph(dev, set(p_press))
            entry = self.settle(g, entry_xy)
            if entry is None:continue
            if (dev, entry) in seen_layers:continue
            seen_layers.add((dev, entry))
            indptr, indices, bad, scc = g.adj[mover]
            if bad[entry]:continue
            prev = {entry: -1};dq = deque([entry])
            while dq:
                u = dq.popleft()
                for v in indices[indptr[u]:indptr[u + 1]]:
                    v = int(v)
                    if v not in prev:prev[v] = u;dq.append(v)
            def path_to(v):
                out = []
                while v != -1:out.append(g.xy(v));v = prev[v]
                return prefix + out[::-1]
            seen_scc = set()
            special = set().union(g.doors[mover], *g.pushers) if g.pushers else set(g.doors[mover])
            for v in prev:
                rider = v < g.n_stand and g.rider[v] >= 0
                tag = ('scc', g.label[mover][v]) if not (v in special or rider) else ('spot', v) if v in special else ('ride', int(g.rider[v]))
                if tag in seen_scc:continue
                seen_scc.add(tag)
                if v < g.n_stand:stops.append((g.xy(v), dev, path_to(v)))

            def switch(v, ndev, step):
                ndev = self.normalize(ndev, set(p_press))
                g1 = self.graph(ndev, set(p_press));nxt = self.carry(g, g1, v)
                if nxt is not None:queue.append((ndev, g1.xy(nxt), path_to(v) + [step]))
            stand = [v for v in prev if v < g.n_stand]
            riding = {}
            for v in stand:
                if g.rider[v] >= 0:riding.setdefault(g.parts[g.rider[v]][0], []).append(v)
            # levers
            for i, zone in enumerate(g.levers):
                hit = [v for v in zone if v in prev]
                if hit:
                    nb = dev[0] ^ (1 << i)
                    switch(hit[0], (nb, dev[1], dev[2], dev[3]), ('lever', L.levers[i]['id'], nb))
            # seesaws: standing on the high half tips the bar over
            for i, s in enumerate(dev[1]):
                side = L.seesaw_high_side(i, s);hx = L.seesaws[i]['pivot'][0]
                hit = [v for v in riding.get(('see', i), []) if (g.nx[v] - hx) * side > 40]
                if hit:
                    t = list(dev[1]);t[i] = 1 - s
                    switch(hit[0], (dev[0], tuple(t), dev[2], dev[3]), ('seesaw', i, 1 - s))
            # pulleys: standing on a side lowers it
            for i, s in enumerate(dev[2]):
                for side in (0, 1):
                    target = 1 + side
                    if s == target or L.pulleys[i]['travel'][side] < 4:continue
                    hit = riding.get(('pul', i, side), [])
                    if hit:
                        p = list(dev[2]);p[i] = target
                        switch(hit[0], (dev[0], dev[1], tuple(p), dev[3]), ('pulley', L.pulleys[i]['id'], target))
            # boxes and balls: push from either side
            for i, o in enumerate(L.objects):
                l, t, r, b = L.obj_rect(o, dev[3][i])
                for direction in (1, -1):
                    lo, hi = (l - 26, l - 8) if direction > 0 else (r + 8, r + 26)
                    hit = [v for v in stand if lo <= g.nx[v] <= hi and abs(g.ny[v] - (b - FOOT)) <= 6]
                    if not hit:continue
                    for pos, where in self.pushes(g, dev, i, direction):
                        objs = list(dev[3]);objs[i] = pos;ndev = self.normalize((dev[0], dev[1], dev[2], tuple(objs)), set(p_press))
                        queue.append((ndev, where, path_to(hit[0]) + [('push', o['id'], list(pos))]))
        return stops

    def route(self, parent, s):
        steps = []
        while parent[s] is not None:
            prev, mover, path, d0, d1 = parent[s]
            steps.append({'mover': mover, 'path': path, 'devices_before': d0, 'devices_after': d1})
            s = prev
        return steps[::-1]


def analyse(stem, log=print):
    data = load(WEB / 'runtime' / f'{stem}.json')
    extra_path = WEB / 'extra' / f'{stem}.json'
    L = Level(data, load(extra_path) if extra_path.exists() else None)
    t0 = time.time()
    log(f'{stem}: {len(L.levers)} levers, {len(L.pushers)} buttons, {len(L.platforms)} platforms, {len(L.winds)} fans, '
        f'{len(L.objects)} boxes/balls, {len(L.pulleys)} pulleys, {len(L.seesaws)} seesaws, groups {L.groups}, '
        f'kept still: {L.fixed} {L.notes}')
    try:
        result = Search(L, log).run()
    except RuntimeError as error:
        result = {'passable': None, 'reason': str(error)}
    result.update({'level': stem, 'seconds': round(time.time() - t0, 1), 'moved_by_the_model': L.modelled,
                   'kept_still': L.fixed, 'notes': L.notes})
    return result


def main():
    global TIME_LIMIT, MAX_GRAPHS
    ap = argparse.ArgumentParser()
    ap.add_argument('levels', nargs='*')
    ap.add_argument('--time-limit', type=float, help=f'seconds of joint search per level (default {TIME_LIMIT})')
    ap.add_argument('--max-graphs', type=int, help=f'device states per level (default {MAX_GRAPHS})')
    args = ap.parse_args()
    TIME_LIMIT = args.time_limit or TIME_LIMIT;MAX_GRAPHS = args.max_graphs or MAX_GRAPHS
    stems = args.levels or [Path(f['filename']).stem for t in load(WEB / 'temples.json') for f in t['levels']]
    OUT.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        r = analyse(stem, log=lambda s: print(s, flush=True));r['limits'] = {'seconds': TIME_LIMIT, 'device_states': MAX_GRAPHS}
        (OUT / f'{stem}.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str) + '\n', encoding='utf-8')
        print(f"  => {stem}: passable={r['passable']} {r.get('reason', '')} ({r['seconds']}s)", flush=True)


if __name__ == '__main__':
    main()
