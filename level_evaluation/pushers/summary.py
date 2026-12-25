"""Clears and cooperation of evaluate_levels results on the pusher rooms (make_sets.py), per kind of room.

Usage: python level_evaluation/pushers/summary.py RESULT.json [RESULT.json ...] [--set variants/probe_pushers]

RESULT.json is an evaluate_levels.py (or ego_obs_v2.evaluate_levels) output. --set keeps only the rooms of that set
(default: every pusher room in the file, from either set), so a wider evaluation such as one on all of probe_devices can
be read too. Per file and kind of room: episodes cleared, deaths, path progress, and per episode the cooperation
measures of cooperation.CooperationTracker (lever/pusher -> platform groups):
  activations  a group switched on (someone stood on a pusher, or a box did);
  assists      while it was on, the partner of the role who switched it entered the platform's area;
  response     steps from switching on to the partner's entry (median over assists);
  waiting      steps the partner stood still near the platform before an assisted activation (mean);
  early        premature releases: the group switched off while the partner was in the platform's area;
  failures     premature releases after which the partner died within 30 steps.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_sets import SETS, kind  # noqa: E402


def rooms(set_name=None):
    names = [set_name[len('variants/'):]] if set_name else list(SETS)
    out = {}
    for name in names:
        out.update(json.loads((ROOT / 'level_variants' / name / 'index.json').read_text(encoding='utf-8'))['kept'])
    return out


def main():
    argv = sys.argv[1:];set_name = None
    if '--set' in argv:
        i = argv.index('--set');set_name = argv[i + 1];del argv[i:i + 2]
    if not argv:raise SystemExit(__doc__)
    keep = rooms(set_name)
    for path in argv:
        result = json.loads(Path(path).read_text(encoding='utf-8'))
        groups = defaultdict(list);per_room = []
        for level in result['levels']:
            if level['level'] not in keep:continue
            label = kind(json.loads((ROOT / 'level_variants' / level['level'][len('variants/'):]).read_text(encoding='utf-8')))[0]
            groups[label] += level['episodes'];groups['all'] += level['episodes']
            per_room.append((Path(level['level']).stem, label, sum(e['success'] for e in level['episodes']), len(level['episodes'])))
        print(f"== {path}: {result.get('source')} ({result.get('observation')}), {len(per_room)} pusher rooms")
        if not per_room:continue
        print('  | rooms | cleared | died | path progress | activations | assists | response | waiting | early | failures |')
        for label in ['all'] + sorted(k for k in groups if k != 'all'):
            E = groups[label];n = len(E);c = [e['cooperation'] for e in E]
            progress = sum(1 - e['closest_path_tiles'][r] / max(e['start_path_tiles'][r], 1) for e in E for r in ('fireboy', 'watergirl')) / (2 * n)
            response = [s for x in c for s in x.get('response_steps') or []];waiting = [s for x in c for s in x.get('wait_steps') or []]
            print(f"  | {label} | {sum(e['success'] for e in E)}/{n} | {sum(e['died'] for e in E)} | {progress:.3f} | "
                  f"{sum(x['activations'] for x in c) / n:.2f} | {sum(x['assists'] for x in c) / n:.2f} | "
                  f"{statistics.median(response) if response else '-'} | {round(statistics.mean(waiting), 1) if waiting else '-'} | "
                  f"{sum(x['premature_releases'] for x in c)} | {sum(x['coordination_failures'] for x in c)} |")
        print('  rooms cleared:', ', '.join(f'{stem} {a}/{b}' for stem, _, a, b in per_room))


if __name__ == '__main__':
    main()
