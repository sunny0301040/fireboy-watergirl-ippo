"""Summarise diagnose_levels.py output: where each level's roles stall and which devices they never switched on.

Usage: python stall_report.py DIAG.json [--train TRAIN_DIAG.json]

Per level: clears, deaths, the median share of the walking distance each role closed, the share of its
lever/pusher -> platform groups switched on at least once per episode, the cell where each role most often got
closest to its door (with the device types within three tiles and the groups within five, marked * when the
episode never switched them on), and where deaths happened. With --train the same numbers for the training levels
are added, and for every device type of the levels in DIAG.json, how many training levels have it and how often
the training episodes switch their groups on.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def level_rows(diag):
    rows = []
    for lv in diag['levels']:
        eps = lv.get('episodes') or []
        if not eps:
            rows.append({'level': Path(lv['level']).stem, 'error': lv.get('error', 'no episodes')});continue
        groups = len(lv.get('groups') or {})
        row = {'level': Path(lv['level']).stem, 'episodes': len(eps), 'clears': sum(e['success'] for e in eps),
               'deaths': sum(e['died'] for e in eps), 'devices': lv.get('devices', []), 'groups': groups,
               'groups_on': (statistics.mean(len(e['groups_activated']) / groups for e in eps) if groups else None)}
        for role in ('fireboy', 'watergirl'):
            rs = [e['roles'][role] for e in eps]
            row[f'{role}_progress'] = statistics.median(1 - r['best_tiles'] / max(r['start_tiles'], 1) for r in rs)
            cell, n = Counter(tuple(r['best_cell']) for r in rs).most_common(1)[0]
            at = [r for r in rs if tuple(r['best_cell']) == cell][0]
            stuck = sorted(g + ('' if on else '*') for g, on in at.get('groups_near_best', {}).items())
            row[f'{role}_stall'] = f"{list(cell)} ×{n} {'/'.join(at['devices_near_best']) or '-'} {' '.join(stuck)}".strip()
            deaths = Counter(tuple(e['death_cell'][role]) for e in eps if e.get('death_cell', {}).get(role))
            row[f'{role}_deaths'] = ', '.join(f'{list(c)}×{k}' for c, k in deaths.most_common(2))
        rows.append(row)
    return rows


def show(rows):
    print('| 關卡 | 通關 | 死亡 | 機關組啟動 | Fireboy 進度 | Watergirl 進度 | Fireboy 停在 | Watergirl 停在 |')
    print('|---|---:|---:|---:|---:|---:|---|---|')
    for r in rows:
        if 'error' in r:print(f"| {r['level']} | {r['error']} |");continue
        on = '-' if r['groups_on'] is None else f"{r['groups_on']:.0%} of {r['groups']}"
        print(f"| {r['level']} | {r['clears']}/{r['episodes']} | {r['deaths']} | {on} | {r['fireboy_progress']:.2f} | "
              f"{r['watergirl_progress']:.2f} | {r['fireboy_stall']} | {r['watergirl_stall']} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('diag', type=Path);parser.add_argument('--train', type=Path)
    args = parser.parse_args()
    rows = level_rows(json.loads(args.diag.read_text(encoding='utf-8')));show(rows)
    if args.train:
        train = level_rows(json.loads(args.train.read_text(encoding='utf-8')))
        print('\nTraining levels');show(train)
        ok = [r for r in train if 'error' not in r]
        print('\n| 機關類型 | 有這種機關的訓練關 | 這些關的通關 | 這些關的機關組啟動 |')
        print('|---|---:|---:|---:|')
        for kind in sorted({d for r in rows if 'error' not in r for d in r['devices']}):
            have = [r for r in ok if kind in r['devices']];on = [r['groups_on'] for r in have if r['groups_on'] is not None]
            print(f"| {kind} | {len(have)}/{len(ok)} | {sum(r['clears'] for r in have)}/{sum(r['episodes'] for r in have)} | "
                  f"{statistics.mean(on):.0%} |" if on else f"| {kind} | {len(have)}/{len(ok)} | {sum(r['clears'] for r in have)}/{sum(r['episodes'] for r in have)} | - |")


if __name__ == '__main__':
    main()
