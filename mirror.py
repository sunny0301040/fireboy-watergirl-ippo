"""Left-right mirrored play: the policy sees every level flipped, which doubles the layouts it trains on.

The game itself is not changed. For a mirrored episode each ego or ego2 observation is flipped before the policy
sees it (horizontal offsets and velocities change sign; the tile window and the rays swap sides) and the chosen
actions are flipped back (left <-> right) before they reach the game.
"""
from __future__ import annotations
import re

import numpy as np

MIRROR_ACTION = (0, 2, 1, 3, 5, 4)  # none, left, right, up, left+up, right+up


def mirror_name(name):
    """(name of the input that holds this input's mirrored value, sign)."""
    tile = re.fullmatch(r'tile_(-?\d+)_(-?\d+)\.(\w+)', name)
    if tile:return f'tile_{tile[1]}_{-int(tile[2])}.{tile[3]}', 1.
    if name.startswith('ray_'):
        direction, channel = name[4:].split('.')
        swapped = {'left': 'right', 'right': 'left'}
        return 'ray_' + '_'.join(swapped.get(w, w) for w in direction.split('_')) + '.' + channel, 1.
    return name, -1. if name.split('.')[-1] in ('dx', 'vx', 'waypoint_dx') else 1.


class Mirror:
    def __init__(self, feature_names):
        names = list(feature_names)
        if 'own_door.waypoint_dx' not in names:raise ValueError('Mirrored play needs the ego or ego2 observation.')
        pairs = [mirror_name(n) for n in names];index = {n: i for i, n in enumerate(names)}
        self.source = np.array([index[n] for n, _ in pairs]);self.sign = np.array([s for _, s in pairs], dtype=np.float32)

    def observations(self, obs):
        return {role: values[self.source] * self.sign for role, values in obs.items()}

    def actions(self, actions):
        return tuple(MIRROR_ACTION[int(a)] for a in actions)
