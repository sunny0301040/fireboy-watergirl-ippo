"""Per-level archive of startable cells and the start pools drawn from it.

A cell keeps the shortest joint action string (games.encode) that reached it and both roles' progress there (share
of each role's spawn walking distance covered). Its score favours states far along the route for both roles together:
mean progress plus half the slower role's progress. Training pools are the highest-scoring cells, drawn less often the
more they were already chosen; explorer pools favour rarely visited cells, a little more the further along they lie.
A cell whose replay ended the episode or reached an unsafe state twice is no longer offered.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

CAP = 600          # cells kept per level; the lowest scores go first
FAILED_LIMIT = 2   # failed replays before a cell is no longer offered
MIN_SCORE = .05    # starts closer to the spawn than this add nothing over a spawn start


def score(cell):
    f, w = cell['progress']
    return (f + w) / 2 + .5 * min(f, w)


class Archive:
    def __init__(self, cells=None, found=0):
        self.cells = cells or {}
        self.found = found

    def add(self, report, source):
        """Merge the cells of one episode or exploration; return how many were new."""
        cells = self.cells.setdefault(report['level'], {})
        actions, new = report['actions'], 0
        for key, index, f, w in report['cells']:
            old = cells.get(key)
            if old is None:
                self.found += 1
                cells[key] = dict(key=key, actions=actions[:index], progress=[f, w], seen=1, chosen=0, failed=0,
                                  mismatched=0, source=source, found=self.found)
                new += 1
            else:
                old['seen'] += 1
                if index < len(old['actions']):
                    # A shorter route to the same cell; earlier replay failures referred to the old route.
                    old.update(actions=actions[:index], progress=[f, w], failed=0, mismatched=0)
        if len(cells) > CAP:
            for cell in sorted(cells.values(), key=lambda c: (score(c), -c['found']))[:len(cells) - CAP]:
                del cells[cell['key']]
        return new

    def record_start(self, restart):
        cell = self.cells.get(restart['level'], {}).get(restart['key'])
        if cell is None:
            return
        cell['chosen'] += 1
        if restart['outcome'] in ('ended', 'unsafe'):
            cell['failed'] += 1
        elif restart['outcome'] == 'mismatch':
            cell['mismatched'] += 1

    def usable(self, level):
        return [c for c in self.cells.get(level, {}).values() if c['failed'] < FAILED_LIMIT]

    def train_pool(self, level, size=24):
        cells = sorted((c for c in self.usable(level) if score(c) >= MIN_SCORE), key=lambda c: (-score(c), len(c['actions'])))
        return [dict(key=c['key'], actions=c['actions'], weight=1 / math.sqrt(c['chosen'] + 1)) for c in cells[:size]]

    def explore_pool(self, level, size=64):
        cells = sorted(self.usable(level), key=lambda c: -(.5 + score(c)) / math.sqrt(c['seen']))
        return [dict(key=c['key'], actions=c['actions'], weight=(.5 + score(c)) / math.sqrt(c['seen'])) for c in cells[:size]]

    def summary(self, level):
        cells = self.usable(level)
        if not cells:
            return dict(cells=0, best_score=0., best_progress=[0., 0.], pool_mean_prefix=0, failed=0, mismatched=0)
        pool = self.train_pool(level)
        return dict(cells=len(cells), best_score=round(max(score(c) for c in cells), 4),
                    best_progress=[round(max(c['progress'][i] for c in cells), 4) for i in range(2)],
                    pool_mean_prefix=round(sum(len(c['actions']) for c in pool) / len(pool)) if pool else 0,
                    failed=sum(c['failed'] > 0 for c in self.cells.get(level, {}).values()),
                    mismatched=sum(c['mismatched'] > 0 for c in cells))

    def save(self, path):
        path = Path(path)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'schema_version': 'frontier_ippo.archive.v1', 'found': self.found, 'cells': self.cells}),
                       encoding='utf-8')
        for attempt in range(20):  # Windows refuses to replace a file another process is reading
            try:
                tmp.replace(path)
                return
            except PermissionError:
                time.sleep(.25)
        raise PermissionError(f'Could not replace {path}')

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('schema_version') != 'frontier_ippo.archive.v1':
            raise ValueError('Unsupported archive')
        return cls(data['cells'], data['found'])
