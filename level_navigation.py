"""Tile grid and per-role walking distance to each role's own door, for any captured level.

The map is cut into its 32 px tiles. A role stands in a tile when the point 16 px below its body
centre lies in it (standing on a floor puts the centre 32 px above the floor). Movement follows
a simple platformer model:

* a tile is open when it and the tile above it hold no ground (the body is about two tiles tall);
* liquid tiles are floor; the open tile right above a liquid that kills the role is closed to it;
* from a tile within JUMP_TILES rows above a floor (counting floors up to REACH_TILES columns
  to either side, so gaps can be jumped) a role can step left, right, up or down;
* from any other open tile it can only fall: down, down-left or down-right.

Distances are counted in tiles by breadth-first search backwards from the door tile. Tiles that
cannot reach the door this way (moving platforms, lifts and boxes are ignored) fall back to a plain
distance through open, safe tiles, and stay infinite only if the door is sealed off entirely.
"""
from __future__ import annotations
from collections import deque
import math

import numpy as np

ROLES = ('fireboy', 'watergirl')
DEADLY = {'fireboy': ('water', 'green'), 'watergirl': ('fire', 'green')}
LIQUIDS = ('fire', 'water', 'green')
JUMP_TILES = 3
REACH_TILES = 2
FOOT_OFFSET = 16.0


def inside(point, polygon):
    x, y = point;result = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if (a['y'] > y) != (b['y'] > y) and x < (b['x'] - a['x']) * (y - a['y']) / (b['y'] - a['y']) + a['x']:
            result = not result
    return result


class LevelGrid:
    def __init__(self, level):
        m = level['map'];self.tile = float(m['tile_width'])
        self.cols, self.rows = int(m['columns']), int(m['rows'])
        self.solid = np.zeros((self.rows, self.cols), bool)
        polygons = [p['vertices'] for p in level['physics']['ground_polygons_map_pixels']]
        for r in range(self.rows):
            for c in range(self.cols):
                centre = ((c + .5) * self.tile, (r + .5) * self.tile)
                self.solid[r, c] = any(inside(centre, p) for p in polygons)
        self.liquid = {kind: np.zeros((self.rows, self.cols), bool) for kind in LIQUIDS}
        for pool in level['liquids']:
            e = pool['tile_extent'];c0, r0 = int(e['x'] // self.tile), int(e['y'] // self.tile)
            c1, r1 = int(math.ceil((e['x'] + e['width']) / self.tile)), int(math.ceil((e['y'] + e['height']) / self.tile))
            self.liquid[pool['kind']][max(r0, 0):min(r1, self.rows), max(c0, 0):min(c1, self.cols)] = True
        self.floor = self.solid | np.logical_or.reduce(list(self.liquid.values()))
        above = np.vstack([np.ones((1, self.cols), bool), self.floor[:-1]])
        self.open = ~self.floor & ~above
        self.doors = {e['role']: e['goal_anchor'] for e in level['entities'] if e['type'] == 'door'}
        self.distance = {role: self._distances(role) for role in ROLES}

    def cell(self, x, y):
        c = min(max(int(x // self.tile), 0), self.cols - 1)
        r = min(max(int((y + FOOT_OFFSET) // self.tile), 0), self.rows - 1)
        return r, c

    def _closed(self, role):
        closed = ~self.open.copy()
        for kind in DEADLY[role]:
            over = np.vstack([self.liquid[kind][1:], np.zeros((1, self.cols), bool)])
            closed |= over
        return closed

    def _height_above_floor(self, floor=None):
        floor = self.floor if floor is None else floor
        height = np.full((self.rows, self.cols), self.rows, int)
        for c in range(self.cols):
            gap = self.rows
            for r in range(self.rows - 1, -1, -1):
                if floor[r, c]:gap = -1
                else:gap = gap + 1 if gap < self.rows else gap
                height[r, c] = gap if gap >= 0 else self.rows
        near = height.copy()
        for shift in range(1, REACH_TILES + 1):
            near[:, shift:] = np.minimum(near[:, shift:], height[:, :-shift])
            near[:, :-shift] = np.minimum(near[:, :-shift], height[:, shift:])
        return near

    def _distances(self, role):
        door = self.doors[role]
        distance, reachable = self._distances_to(role, self.cell(door['x'], door['y'] - 32.))
        self.reachable = getattr(self, 'reachable', {});self.reachable[role] = reachable
        return distance

    def target_distance(self, role, x, y):
        """Walking-distance map (tiles) from every tile to the spot where a role stands with its body centre at
        (x, y), e.g. at a lever; the nearest tile open to the role (within two tiles) when that tile is closed.
        Cached per role and target tile."""
        cache = self.__dict__.setdefault('_targets', {})
        goal = self.cell(x, y);key = (role, goal)
        if key not in cache:
            closed = self._closed(role)
            if closed[goal]:
                options = sorted((abs(dr) + abs(dc), goal[0] + dr, goal[1] + dc) for dr in range(-2, 3) for dc in range(-2, 3)
                                 if 0 <= goal[0] + dr < self.rows and 0 <= goal[1] + dc < self.cols and not closed[goal[0] + dr, goal[1] + dc])
                goal = (options[0][1], options[0][2]) if options else goal
            cache[key] = self._distances_to(role, goal)[0]
        return cache[key]

    def map_distance(self, distance, x, y):
        """door_distance for any distance map."""
        r, c = self.cell(x, y)
        if np.isfinite(distance[r, c]):return float(distance[r, c])
        return float(min((distance[rr, cc] + 1 for rr in (r - 1, r, r + 1) for cc in (c - 1, c, c + 1)
                          if 0 <= rr < self.rows and 0 <= cc < self.cols), default=np.inf))

    def map_waypoint(self, distance, x, y, steps=3):
        """waypoint for any distance map."""
        r, c = self._downhill(distance, *self.cell(x, y), steps)[-1]
        return (c + .5) * self.tile - x, (r + .5) * self.tile - FOOT_OFFSET - y

    def path(self, distance, x, y, limit=200):
        """Tiles visited when following a distance map downhill from (x, y) to its goal (at most `limit`)."""
        return self._downhill(distance, *self.cell(x, y), limit)

    def _downhill(self, d, r, c, steps):
        cells = [(r, c)]
        for _ in range(steps):
            options = [(d[rr, cc], rr, cc) for rr, cc in ((r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c))
                       if 0 <= rr < self.rows and 0 <= cc < self.cols and np.isfinite(d[rr, cc])]
            if not options:break
            best = min(options)
            if np.isfinite(d[r, c]) and best[0] >= d[r, c]:break
            r, c = best[1], best[2];cells.append((r, c))
        return cells

    def _distances_to(self, role, goal):
        closed = self._closed(role);grounded = self._height_above_floor() <= JUMP_TILES
        def moves(r, c):
            steps = ((0, -1), (0, 1), (-1, 0), (1, 0)) if grounded[r, c] else ((1, 0), (1, -1), (1, 1))
            for dr, dc in steps:
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.rows and 0 <= cc < self.cols and not closed[rr, cc]:
                    if dr < 0 and not grounded[rr, cc]:continue
                    yield rr, cc
        incoming = {}
        for r in range(self.rows):
            for c in range(self.cols):
                if not closed[r, c]:
                    for target in moves(r, c):incoming.setdefault(target, []).append((r, c))
        distance = np.full((self.rows, self.cols), np.inf)
        queue = deque()
        if not closed[goal]:
            distance[goal] = 0;queue.append(goal)
        while queue:
            here = queue.popleft()
            for previous in incoming.get(here, ()):
                if distance[previous] == np.inf:
                    distance[previous] = distance[here] + 1;queue.append(previous)
        # Fallback for tiles the movement model cannot connect (lifts, moving platforms): plain open-tile distance.
        plain = np.full((self.rows, self.cols), np.inf)
        if not closed[goal]:
            plain[goal] = 0;queue.append(goal)
        while queue:
            r, c = queue.popleft()
            for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.rows and 0 <= cc < self.cols and not closed[rr, cc] and plain[rr, cc] == np.inf:
                    plain[rr, cc] = plain[r, c] + 1;queue.append((rr, cc))
        return np.where(np.isfinite(distance), distance, plain), np.isfinite(distance)

    def door_distance(self, role, x, y):
        """Tiles to the role's door from a body centre; the nearest finite tile within one step if its own tile is closed."""
        r, c = self.cell(x, y);d = self.distance[role]
        if np.isfinite(d[r, c]):return float(d[r, c])
        best = np.inf
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.rows and 0 <= cc < self.cols:best = min(best, d[rr, cc] + 1)
        return float(best)

    def waypoint(self, role, x, y, steps=3):
        """Tile-centre offset (px) of the tile reached by following the distance map downhill for `steps` tiles."""
        return self.map_waypoint(self.distance[role], x, y, steps)

    def ascii(self, role, start=None):
        d = self.distance[role];lines = []
        for r in range(self.rows):
            row = ''
            for c in range(self.cols):
                if start and (r, c) == self.cell(*start):row += '@'
                elif self.solid[r, c]:row += '#'
                elif any(self.liquid[k][r, c] for k in LIQUIDS):row += {'fire': 'f', 'water': 'w', 'green': 'g'}[next(k for k in LIQUIDS if self.liquid[k][r, c])]
                elif not np.isfinite(d[r, c]):row += ' '
                elif d[r, c] == 0:row += 'D'
                else:row += '.' if self.reachable[role][r, c] else ':'
            lines.append(row)
        return '\n'.join(lines)


MAX_DEVICE_GROUPS = 6  # 2**6 device layers at most; groups beyond this keep the LevelGrid treatment
SWITCH_PENALTY_TILES = 5  # extra tiles for each device group that someone else has to switch


def _span(lo, hi, size, count):
    """Tile indices covered by [lo, hi]: tiles whose centre lies inside, or the middle tile of a span thinner than one tile."""
    if hi - lo < size:
        i = int(((lo + hi) / 2) // size);return [i] if 0 <= i < count else []
    return [i for i in range(count) if lo <= (i + .5) * size <= hi]


def _box(entity):
    vs = [v for f in entity.get('collision_fixture_snapshot') or [] if not f.get('sensor') for v in f['vertices_map_pixels']]
    if not vs:return None
    return min(v['x'] for v in vs), max(v['x'] for v in vs), min(v['y'] for v in vs), max(v['y'] for v in vs)


class DeviceRoutes:
    """Walking distance to each role's door that knows about the level's devices.

    LevelGrid ignores devices. Here every device group that a lever or pusher controls and that moves a platform or
    switches a fan becomes one bit of a layer index (at most MAX_DEVICE_GROUPS groups, in group order); a bit is set when
    the group is switched away from its starting state. Each layer has its own geometry:

    * sliding platforms (dx, dy in tiles) are solid floor at their start pose, or shifted by (dx, dy) when switched;
      rotating ones (dtheta) are floor at their start pose and gone when switched;
    * fans make the tiles of their air stream climbable while they blow (starting state XOR switched);
    * pulley platforms make their rope columns climbable, swinging platforms are floor at rest, and the columns that
      vertical sliding platforms sweep are climbable in every layer (riding them needs the partner, which is not modelled).

    Standing on a lever's or pusher's tile switches its group's bit at a cost of one tile. Pushers are treated like
    levers (the switch stays), which is optimistic: in the game a pusher only holds while someone stands on it. Distances
    are found by breadth-first search backwards from the door over (layer, tile). A tile with no route in its own layer
    (for example a gate whose pusher is on the partner's side) takes the best route of another layer plus
    SWITCH_PENALTY_TILES for each group that differs, so the team reward rises when the partner switches it; failing
    that, the plain open-tile distance (any layer, same penalty), and failing that LevelGrid's distance. Boxes, balls
    and the weight balance of pulleys are not modelled.
    """

    def __init__(self, level, base=None):
        self.base = base or LevelGrid(level);g = self.base;t = g.tile
        self.rows, self.cols, self.tile, self.doors = g.rows, g.cols, t, g.doors
        objects = [e for e in level['entities'] if e.get('layer') == 'Objects']
        controlled = sorted({e['properties']['group'] for e in objects if e['type'] in ('platform', 'wind') and 'group' in e['properties']}
                            & {e['properties']['group'] for e in objects if e['type'] in ('lever', 'pusher') and 'group' in e['properties']})
        self.groups = controlled[:MAX_DEVICE_GROUPS];bit = {grp: 1 << k for k, grp in enumerate(self.groups)}
        self.layers = 1 << len(self.groups);R, C, L = self.rows, self.cols, self.layers
        def mask(xs, ys):
            m = np.zeros((R, C), bool)
            for r in ys:
                for c in xs:m[r, c] = True
            return m
        def rect(x0, x1, y0, y1):return mask(_span(x0, x1, t, C), _span(y0, y1, t, R))
        # Per-layer floor added by devices, climbable tiles, and the members of each group for reading the live state.
        floor = np.repeat(g.floor[None], L, axis=0);lift = np.zeros((L, R, C), bool)
        self.members = {grp: [] for grp in self.groups};controls = {grp: np.zeros((R, C), bool) for grp in self.groups}
        for e in objects:
            p = e['properties'];grp = p.get('group');b = bit.get(grp, 0);box = _box(e)
            switched = np.array([bool(l & b) for l in range(L)])
            if e['type'] == 'platform' and box:
                rest = rect(*box)
                if b:self.members[grp].append((e['id'], e.get('initial_state', 0)))
                if p.get('dtheta'):
                    floor[~switched] |= rest
                else:
                    sign = -1 if e.get('initial_state') == 1 else 1;dx, dy = sign * p.get('dx', 0) * t, sign * p.get('dy', 0) * t
                    moved = rect(box[0] + dx, box[1] + dx, box[2] + dy, box[3] + dy)
                    if b:floor[~switched] |= rest;floor[switched] |= moved
                    if p.get('dy'):  # vertical slider: its column is a lift
                        top = min(box[2], box[2] + dy) - 2 * t;lift |= rect(box[0], box[1], top, max(box[3], box[3] + dy))[None]
            elif e['type'] == 'wind':
                air = [f for f in e.get('collision_fixture_snapshot') or [] if f.get('sensor') and f['vertices_map_pixels']]
                if not air:continue
                vs = air[0]['vertices_map_pixels'];stream = rect(min(v['x'] for v in vs), max(v['x'] for v in vs), min(v['y'] for v in vs), max(v['y'] for v in vs))
                start = e.get('initial_state', 1) == 1
                if b:self.members[grp].append((e['id'], e.get('initial_state', 1)))
                if b:lift[switched != start] |= stream
                elif start:lift |= stream
            elif e['type'] == 'pulley' and e.get('pulley'):
                q = e['pulley']
                for anchor, plat in zip(q['anchors'], q['platforms']):
                    if not anchor:continue
                    x0, x1 = (plat['left'], plat['right']) if plat else (anchor['x'] - 43, anchor['x'] + 43)
                    for c in _span(x0, x1, t, C):
                        for r in range(int(anchor['y'] // t) + 1, min(int((anchor['y'] + q['rope_px']) // t) + 1, R)):
                            if g.floor[r, c]:break
                            lift[:, r, c] = True
            elif e['type'] == 'hanging' and (e.get('hanging') or {}).get('platform'):
                h = e['hanging']['platform'];floor |= rect(h['left'], h['right'], h['top'], h['bottom'])[None]
            elif e['type'] in ('lever', 'pusher') and grp in bit:
                if e['type'] == 'lever':
                    x, y = e['authored_center']['x'], e['authored_center']['y'];cs = [int(x // t) + d for d in (-1, 0, 1)];top = y
                else:
                    x0, x1, top, _ = box or (e['authored_center']['x'] - 32, e['authored_center']['x'] + 32, e['authored_center']['y'], 0)
                    cs = _span(x0, x1, t, C)
                r = int((top - FOOT_OFFSET) // t)
                for c in cs:
                    if 0 <= r < R and 0 <= c < C:controls[grp][r, c] = True
        above = np.concatenate([np.ones((L, 1, C), bool), floor[:, :-1]], axis=1)
        self.floor, self.lift = floor, lift
        self.controls = [(bit[grp], controls[grp]) for grp in self.groups]
        grounded = np.stack([g._height_above_floor(floor[l]) <= JUMP_TILES for l in range(L)])
        self.support = grounded | lift
        self.distance, self.reachable = {}, {}
        for role in ROLES:
            closed = floor | above | (g._closed(role) & g.open)[None]  # occupied tiles, plus open tiles over a deadly liquid
            self.distance[role], self.reachable[role] = self._distances(role, closed)

    @staticmethod
    def _shift(a, dr, dc):
        """out[..., r, c] = a[..., r + dr, c + dc], False outside the map."""
        out = np.zeros_like(a);R, C = a.shape[-2:]
        out[..., max(-dr, 0):R - max(dr, 0), max(-dc, 0):C - max(dc, 0)] = a[..., max(dr, 0):R - max(-dr, 0), max(dc, 0):C - max(-dc, 0)]
        return out

    def _bfs(self, start, closed, step):
        distance = np.full(closed.shape, np.inf);frontier = start & ~closed;seen = frontier.copy();d = 0
        while frontier.any():
            distance[frontier] = d;d += 1
            frontier = step(frontier) & ~closed & ~seen;seen |= frontier
        return distance

    def _distances(self, role, closed):
        L = self.layers;support = self.support;sh = self._shift
        door = self.doors[role];goal = np.zeros(closed.shape, bool);goal[:, self.base.cell(door['x'], door['y'] - 32.)[0], self.base.cell(door['x'], door['y'] - 32.)[1]] = True
        def back(f):
            # predecessors p of frontier tiles q = p + move
            walk = sh(f, 0, -1) | sh(f, 0, 1) | sh(f, 1, 0) | sh(f & support, -1, 0)
            fall = sh(f, 1, 0) | sh(f, 1, -1) | sh(f, 1, 1)
            pred = (support & walk) | (~support & fall)
            for b, ctrl in self.controls:  # switching a group at one of its controls
                pred |= f[np.arange(L) ^ b] & ctrl[None]
            return pred
        distance = self._bfs(goal, closed, back)
        reachable = np.isfinite(distance)
        # A tile that cannot reach the door from its own layer (a device needs switching that this role cannot reach, such
        # as a gate held by a pusher on the partner's side) takes its best distance from another layer plus
        # SWITCH_PENALTY_TILES per group that differs, so the partner switching that group shortens this role's route.
        # Failing that, the plain open-tile distance (any layer, same penalty), and failing that LevelGrid's distance.
        plain = self._bfs(goal, closed, lambda f: sh(f, 0, -1) | sh(f, 0, 1) | sh(f, 1, 0) | sh(f, -1, 0))
        def borrow(d):
            out = d.copy()
            for l in range(L):
                for other in range(L):
                    if other != l:out[l] = np.minimum(out[l], d[other] + SWITCH_PENALTY_TILES * bin(l ^ other).count('1'))
            return out
        result = borrow(distance);fallback = borrow(plain)
        result = np.where(np.isfinite(result), result, fallback)
        result = np.where(np.isfinite(result), result, self.base.distance[role][None])
        result[closed] = np.inf
        return result, reachable

    def layer(self, snapshot):
        """Layer index of the live device state: bit k set when group k's platforms or fans have switched from their start."""
        devices = {d['id']: d for d in snapshot.get('devices', [])};layer = 0
        for k, grp in enumerate(self.groups):
            if any(devices.get(i, {}).get('raw_state') not in (None, start) for i, start in self.members[grp]):layer |= 1 << k
        return layer

    def door_distance(self, role, x, y, layer=0):
        """Tiles to the role's door in a device layer; the nearest finite tile within one step if its own tile is closed."""
        r, c = self.base.cell(x, y);d = self.distance[role][layer]
        if np.isfinite(d[r, c]):return float(d[r, c])
        best = np.inf
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.rows and 0 <= cc < self.cols:best = min(best, d[rr, cc] + 1)
        return float(best)

    def ascii(self, role, layer=0):
        d = self.distance[role][layer];reach = self.reachable[role][layer];lines = []
        ctrl = np.logical_or.reduce([m for _, m in self.controls]) if self.controls else np.zeros((self.rows, self.cols), bool)
        for r in range(self.rows):
            row = ''
            for c in range(self.cols):
                if self.base.solid[r, c]:row += '#'
                elif any(self.base.liquid[k][r, c] for k in LIQUIDS):row += {'fire': 'f', 'water': 'w', 'green': 'g'}[next(k for k in LIQUIDS if self.base.liquid[k][r, c])]
                elif self.floor[layer, r, c]:row += '='
                elif ctrl[r, c]:row += 'K'
                elif not np.isfinite(d[r, c]):row += ' '
                elif d[r, c] == 0:row += 'D'
                elif self.lift[layer, r, c]:row += '^' if reach[r, c] else '~'
                else:row += '.' if reach[r, c] else ':'
            lines.append(row)
        return '\n'.join(lines)
