"""Compare a bounded opening reward with the original door-position reward."""
from __future__ import annotations

import math

NAMES = ('fire', 'water')
FIELDS = ('old_doors', 'new_doors', 'best_overlap', 'open_fire_steps', 'open_water_steps')


class DoorScore:
    """Track each door's animation relative to its own closed frame."""

    def __init__(self, doors):
        self.closed = tuple(float(doors[k]['current_fraction']) for k in NAMES)
        self.best = [0., 0.]
        self.open_steps = [0, 0]
        self.overlap = self.total = self.adjustment = 0.

    def observe(self, doors, success=False, death=False):
        # Terminal snapshots may refer to the previous live frame.
        levels = []
        for i, key in enumerate(NAMES):
            if success:
                amount = 1.
            elif death:
                amount = 0.
            else:
                door = doors[key]
                delta = float(door['current_fraction']) - self.closed[i]
                if not math.isfinite(delta):
                    raise ValueError('Invalid door animation')
                # The measured animation spans about 21 frames, with distinct offsets.
                # Reserve the last 10% for the game's actual fully-open flag.
                amount = 1. if door['is_up'] is True else .9 * min(1., max(0., (delta - .5) / 20.))
                self.open_steps[i] += int(door['is_up'] is True)
            levels.append(amount)
            self.best[i] = max(self.best[i], amount)
        common = min(levels)
        self.overlap = max(self.overlap, common)
        # New records are paid once. The last term is reversible, so losing
        # synchronization cancels its bonus and closed loops yield no net points.
        self.total = sum(self.best) + 2.5 * self.overlap + 1.5 * common

    def replace(self, result, original, variant):
        """Adjust only the doors term. Keep both scoring rules in each episode log."""
        diff = self.total - original if variant == 'opening' else 0.
        result['reward'] += diff - self.adjustment
        self.adjustment = diff
        row = result['episode']
        if row:
            row.update(old_doors=original, new_doors=self.total, best_overlap=self.overlap,
                       open_fire_steps=self.open_steps[0], open_water_steps=self.open_steps[1])
            row['team_return'] += diff
            row['doors'] += diff
