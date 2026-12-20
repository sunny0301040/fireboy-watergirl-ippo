"""Coarse joint-state cells for any captured level, and the checks a start state must pass.

A cell is both roles' positions on a 64 px grid, the state of every lever and pusher, and the 96 px position of every
other movable object (boxes, balls, pulleys, hanging and rotating platforms). Platforms driven by levers and pushers are
left out: their position follows the switch states. A state may be a start only when both roles are alive, outside
any liquid that kills them, and standing (slow vertical speed with ground just below), as in go_explore.py.
"""
from __future__ import annotations

import math

from features import ROLES, ExitRoute
from go_explore import safe as go_explore_safe

ACTOR_PX = 64
OBJECT_PX = 96
STATE_TYPES = ('lever', 'pusher')
STATIC_TYPES = ('platform', 'wind', 'diamond', 'door') + STATE_TYPES


def _number(value, default=-1):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return int(round(value)) if math.isfinite(value) else default


def _bin(value, size):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return -1
    return math.floor(value / size) if math.isfinite(value) else -1


class CellCoder:
    def __init__(self, level):
        self.route = ExitRoute(level)
        objects = [e for e in level['entities'] if e.get('layer') == 'Objects']
        self.state_ids = tuple(sorted(e['id'] for e in objects if e['type'] in STATE_TYPES))
        self.moving_ids = tuple(sorted(e['id'] for e in objects if e['type'] not in STATIC_TYPES))

    def key(self, snapshot):
        parts = []
        for role in ROLES:
            p = snapshot['actors'][role]['body']['position']
            parts += [_bin(p.get('x'), ACTOR_PX), _bin(p.get('y'), ACTOR_PX)]
        devices = {d['id']: d for d in snapshot['devices']}
        parts += [_number((devices.get(i) or {}).get('raw_state')) for i in self.state_ids]
        for i in self.moving_ids:
            p = ((devices.get(i) or {}).get('body') or {}).get('position') or {}
            parts += [_bin(p.get('x'), OBJECT_PX), _bin(p.get('y'), OBJECT_PX)]
        return ','.join(map(str, parts))

    def safe(self, snapshot):
        return go_explore_safe(snapshot, self.route)

    def standing(self, snapshot):
        devices = {d['id']: d for d in snapshot['devices']}
        return all(self.route.standing_y(snapshot['actors'][role], devices) is not None for role in ROLES)

    def startable(self, snapshot):
        """A state that a new episode may begin from."""
        return self.safe(snapshot) and self.standing(snapshot)


def positions(snapshot):
    """Exact body positions of both roles and every device, to compare a replay with the original run."""
    out = [snapshot['actors'][r]['body']['position'][k] for r in ROLES for k in ('x', 'y')]
    for d in sorted(snapshot['devices'], key=lambda d: d['id']):
        p = (d.get('body') or {}).get('position') or {}
        out += [p.get('x'), p.get('y'), d.get('raw_state')]
    return out


def largest_difference(a, b):
    """Largest absolute difference between two positions() lists; inf when they disagree in shape or presence."""
    if len(a) != len(b):
        return math.inf
    worst = 0.
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return math.inf
            continue
        worst = max(worst, abs(float(x) - float(y)))
    return worst
