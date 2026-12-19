"""Per-episode progress records. Repeating a route never pays for it again."""
from __future__ import annotations

import math
from dataclasses import dataclass

from features import DOOR_HALF_WIDTH, ROLES


NAME = 'joint_progress_v1'
PARTS = ('route', 'together', 'doors', 'gems', 'switches', 'assist', 'time', 'outcome')
WIN = 50.0
MAX_SHAPING = 28.0


@dataclass(frozen=True)
class Frame:
    distance: tuple[float, float]
    at_door: tuple[bool, bool]
    positions: tuple[tuple[float, float], tuple[float, float]]

    @classmethod
    def read(cls, grid, snapshot):
        distances, doors, positions = [], [], []
        for role in ROLES:
            actor = snapshot['actors'][role]
            x, y = (actor['body']['position'][k] for k in ('x', 'y'))
            positions.append((x, y))
            alive = actor['alive'] is True and actor.get('is_dead') is not True
            distances.append(grid.door_distance(role, x, y) if alive else math.inf)
            door = grid.doors[role]
            doors.append(alive and abs(x - door['x']) <= DOOR_HALF_WIDTH and abs(y - door['y'] + 32) <= 16)
        return cls(tuple(distances), tuple(doors), tuple(positions))


class Progress:
    def __init__(self, start: Frame):
        self.start = start.distance
        self.best = [0., 0.]
        self.joint = 0.
        self.streak = [0, 0]
        self.hold = [0, 0]
        self.pending = {}
        self.seen = set()
        self.steps = self.last_gain = 0
        self.total = dict.fromkeys(PARTS, 0.)

    def _switches(self, devices, new_ids, frame):
        # A nearby operator followed by a teammate's new route record is a proxy for assistance.
        for device in devices:
            key = device['id']
            if key not in new_ids or key in self.seen:
                continue
            self.seen.add(key)
            self.total['switches'] = min(2., self.total['switches'] + .5)
            a = device.get('anchor_position')
            if not a:
                continue
            distances = [math.hypot(x - a['x'], y - a['y']) for x, y in frame.positions]
            if min(distances) <= 72 and abs(distances[0] - distances[1]) >= 16:
                partner = 1 - distances.index(min(distances))
                self.pending[key] = (self.steps + 40, partner, self.best[partner])

    def advance(self, frame, *, success=False, death=False, new_gems=0, devices=(), new_ids=()):
        """Return the incremental shared reward. Terminal frames can be stale browser snapshots."""
        self.steps += 1
        old = sum(self.total.values())
        self.total['time'] = -.002 * self.steps
        if success or death:
            self.total['outcome'] = WIN if success else -5.
            return sum(self.total.values()) - old

        current = []
        for i, (origin, distance) in enumerate(zip(self.start, frame.distance)):
            valid = math.isfinite(origin) and math.isfinite(distance)
            fraction = 1. - distance / max(1., origin) if valid else 0.
            current.append(max(0., min(1., fraction)))
            self.best[i] = max(self.best[i], current[i])
            self.streak[i] = self.streak[i] + 1 if frame.at_door[i] else 0
            self.hold[i] = max(self.hold[i], min(5, self.streak[i]))

        # The slower partner's progress must occur while the other is still close.
        self.joint = max(self.joint, min(current))
        self.total['route'] = 4. * sum(self.best)
        self.total['together'] = 6. * self.joint
        self.total['doors'] = sum(2. + .25 * (n - 1) for n in self.hold if n)
        self.total['gems'] = min(1., self.total['gems'] + .1 * new_gems)
        for key, (until, partner, before) in list(self.pending.items()):
            if self.steps > until:
                del self.pending[key]
            elif (self.best[partner] - before) * self.start[partner] >= 3:
                self.total['assist'] = min(5., self.total['assist'] + 2.5)
                del self.pending[key]
        self._switches(devices, new_ids, frame)
        gain = sum(self.total.values()) - old
        if gain > -.002 + 1e-9:
            self.last_gain = self.steps
        return gain

    def stalled(self, patience):
        return patience > 0 and self.steps - self.last_gain >= patience
