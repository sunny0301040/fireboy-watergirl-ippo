"""Represent one of the three training streams in reflected horizontal coordinates."""
import numpy as np

from features import RAY_NAMES, egocentric_names
from finish_ippo.workers import Workers


def reflection(names):
    index = {name: i for i, name in enumerate(names)}
    columns, signs = [], []
    for name in names:
        prefix, _, quantity = name.partition('.')
        source = name
        if prefix.startswith('tile_'):
            _, row, col = prefix.split('_')
            source = f'tile_{row}_{-int(col)}.{quantity}'
        elif prefix.startswith('ray_'):
            direction = RAY_NAMES.index(prefix[4:])
            source = f'ray_{RAY_NAMES[(4-direction) % 8]}.{quantity}'
        columns.append(index[source])
        signs.append(-1 if quantity in ('dx','vx','waypoint_dx') else 1)
    return np.array(columns), np.array(signs, dtype=np.float32)


INDEX, SIGN = reflection(egocentric_names())
ACTION = (0, 2, 1, 3, 5, 4)


def flip(observations):
    return {role: x[INDEX] * SIGN for role,x in observations.items()}


class MirrorWorkers(Workers):
    """Do not augment stored rollouts. Sample actions directly in the agent's frame."""
    def start_maps(self, levels, mirror, length, names):
        self.mirror = mirror
        super().start_block(levels, 'control', length, names)
        if mirror is not None:
            self.observations[mirror] = flip(self.observations[mirror])

    def send(self, i, actions):
        if i == self.mirror:
            actions = tuple(ACTION[a] for a in actions)
        super().send(i, actions)

    def _receive(self, i, expected):
        msg = super()._receive(i, expected)
        if expected=='step' and i==self.mirror:
            # Bootstrap the last state of the previous episode in the same frame.
            msg['final_obs'] = flip(msg['final_obs'])
            msg['obs'] = flip(msg['obs'])
        return msg
