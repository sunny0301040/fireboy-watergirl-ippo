"""The door distance read by the C and B reward (train.py --no-wall): the same walking distance, never read through a wall.

LevelGrid.door_distance (level_navigation.py, unchanged) gives the walking distance of the tile under a role's foot
point. When that tile is closed (ground, or a tile right under a ledge) it takes the nearest of the 8 surrounding tiles
plus one, and those can lie behind a wall corner: next to forest_16's spawn it reads 5 tiles to Fireboy's door where
the walk is about 258. NoWall reads door_distance on a tile that has a walking distance of its own, and on a closed tile
it may not read closer than the last such tile the role stood on in this episode. A reading through a wall therefore
never pays, and progress made inside closed tiles pays once the role is back on an ordinary tile. NoWall never reads
closer than door_distance, so a reward fed with it pays at most what joint_progress_v1 pays, and less only on
closed-tile steps. The observation (features.py), evaluate_levels.py and the other trainers keep door_distance.
"""
from __future__ import annotations

from dataclasses import replace
import math

from features import ROLES
from team_ippo.reward import NAME as BASE_NAME, Frame

NAME = BASE_NAME + '_nowall'  # recorded as reward_condition by train.py --no-wall
LEAK_TILES = 10  # a closed-tile reading at least this much closer than the last ordinary tile counts as a wall read
FIELDS = ('nowall_progress', 'nowall_joint_progress',
          *(f'nowall_{kind}_{role}' for kind in ('capped', 'leaks') for role in ROLES))


class NoWall:
    """One episode's reader: frame(snapshot) -> (Frame with NoWall distances, Frame with door_distance's).

    Feed it every step's snapshot in order (a replayed prefix included), so it knows the last ordinary tile."""

    def __init__(self, grid):
        self.grid = grid
        self.last = [None, None]
        self.clear_counts()

    def clear_counts(self):
        """capped: closed-tile steps that read closer than the last ordinary tile; leaks: those LEAK_TILES or more closer."""
        self.counts = {'capped': [0, 0], 'leaks': [0, 0]}

    def frame(self, snapshot):
        plain = Frame.read(self.grid, snapshot)
        distances = []
        for i, role in enumerate(ROLES):
            reading = plain.distance[i]
            if math.isfinite(reading):  # alive, and the door can be reached from here
                own = self.grid.distance[role][self.grid.cell(*plain.positions[i])]
                if math.isfinite(own):
                    self.last[i] = float(own)  # an ordinary tile: door_distance read it directly
                elif self.last[i] is None:
                    self.last[i] = reading  # a closed tile before any ordinary one: nothing better to go on
                elif reading < self.last[i]:
                    self.counts['capped'][i] += 1
                    self.counts['leaks'][i] += self.last[i] - reading >= LEAK_TILES
                    reading = self.last[i]
            distances.append(reading)
        return replace(plain, distance=tuple(distances)), plain

    def fields(self, progress):
        """Episode-row fields: progress and joint progress of a team_ippo Progress fed with this reader's frames, and
        the capped and leaking steps of each role."""
        out = dict(nowall_progress=sum(progress.best) / 2, nowall_joint_progress=progress.joint)
        for kind, counts in self.counts.items():
            out.update({f'nowall_{kind}_{role}': counts[i] for i, role in enumerate(ROLES)})
        return out
