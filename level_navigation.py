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

    def _height_above_floor(self):
        height = np.full((self.rows, self.cols), self.rows, int)
        for c in range(self.cols):
            gap = self.rows
            for r in range(self.rows - 1, -1, -1):
                if self.floor[r, c]:gap = -1
                else:gap = gap + 1 if gap < self.rows else gap
                height[r, c] = gap if gap >= 0 else self.rows
        near = height.copy()
        for shift in range(1, REACH_TILES + 1):
            near[:, shift:] = np.minimum(near[:, shift:], height[:, :-shift])
            near[:, :-shift] = np.minimum(near[:, :-shift], height[:, shift:])
        return near

    def _distances(self, role):
        closed = self._closed(role);grounded = self._height_above_floor() <= JUMP_TILES
        door = self.doors[role];goal = self.cell(door['x'], door['y'] - 32.)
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
        self.reachable = getattr(self, 'reachable', {});self.reachable[role] = np.isfinite(distance)
        return np.where(np.isfinite(distance), distance, plain)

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
        r, c = self.cell(x, y);d = self.distance[role]
        for _ in range(steps):
            options = [(d[rr, cc], rr, cc) for rr, cc in ((r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c))
                       if 0 <= rr < self.rows and 0 <= cc < self.cols and np.isfinite(d[rr, cc])]
            if not options:break
            best = min(options)
            if np.isfinite(d[r, c]) and best[0] >= d[r, c]:break
            r, c = best[1], best[2]
        return (c + .5) * self.tile - x, (r + .5) * self.tile - FOOT_OFFSET - y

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
