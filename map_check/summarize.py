"""Collect the per-level results of the map check into map_check/results/summary.json and summary.md.

Sources (all produced by the other map_check scripts, plus the repository's own stored episode results):
* results/compare.json      map and devices: cached capture vs fresh web capture vs the web game's Tiled level
* results/reach/<lvl>.json   route search over the fresh capture (reach.py)
* results/replays.json       recorded clears replayed in the current web game (replay_clears.py)
* every stored episode result in the repository (*.json with "level" and "success"): real-game clears by agents
Read only, except for the two summary files.
"""
from __future__ import annotations
import collections
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = HERE / 'results'
SKIP = ('map_check', 'parsed_level', '.git', '.venv', 'node_modules')
DEFAULT_START = {'wind': 1, 'platform': 0, 'lever': 0}   # what DeviceRoutes (level_navigation.py) assumes without initial_state


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def stored_wins():
    """{level stem: [files with a successful episode]} from the repository's stored episode results."""
    wins, episodes = collections.defaultdict(set), collections.Counter()

    def walk(o, f):
        if isinstance(o, dict):
            if isinstance(o.get('level'), str) and 'success' in o:
                stem = Path(o['level']).stem;episodes[stem] += 1
                if o['success'] in (1, True):wins[stem].add(f)
            for v in o.values():walk(v, f)
        elif isinstance(o, list):
            for v in o:walk(v, f)
    for dirpath, dirs, files in os.walk(ROOT):
        rel = Path(dirpath).relative_to(ROOT)
        if rel.parts and rel.parts[0] in SKIP:dirs[:] = [];continue
        for name in files:
            if not name.endswith('.json'):continue
            f = Path(dirpath) / name
            if f.stat().st_size > 60e6:continue
            try:
                walk(load(f), str(f.relative_to(ROOT)))
            except (ValueError, UnicodeDecodeError, OSError):
                continue
    return wins, episodes


def start_state_gaps(stem):
    """Devices whose true start state (fresh capture) differs from what DeviceRoutes assumes for the cached capture."""
    cached = ROOT / 'parsed_level' / 'levels' / f'{stem}.json'
    runtime = HERE / 'web' / 'runtime' / f'{stem}.json'
    if not cached.exists():return []
    c = {e['id']: e for e in load(cached)['entities']};out = []
    for e in load(runtime)['entities']:
        if e['type'] in DEFAULT_START and 'initial_state' in e and 'initial_state' not in c.get(e['id'], {}):
            if int(e['initial_state']) != DEFAULT_START[e['type']]:out.append(f"{e['type']} {e['id']} starts {e['initial_state']}")
    return out


def main():
    compare = load(RES / 'compare.json')
    sets = load(ROOT / 'level_sets.json')
    split = {Path(f).stem: name for name in ('train', 'validation', 'test') for f in sets[name]}
    replays = load(RES / 'replays.json') if (RES / 'replays.json').exists() else []
    wins, episodes = stored_wins()
    rows = []
    for stem, lv in compare['levels'].items():
        reach = load(RES / 'reach' / f'{stem}.json') if (RES / 'reach' / f'{stem}.json').exists() else {}
        missing = sorted({k for d in lv['cached_vs_runtime'] for k in ('initial_state', 'starts', 'pulley', 'hanging')
                          if k in json.dumps(d, ensure_ascii=False)})
        rp = [r for r in replays if r['level'] == stem]
        rows.append({
            'level': stem, 'split': split.get(stem),
            'web_level_vs_fresh_capture': 'same' if not lv['raw_vs_runtime'] else lv['raw_vs_runtime'],
            'notes': lv['raw_notes'], 'summary': lv['summary'],
            'cached_capture': lv.get('cached_capture_time'), 'cached_missing_fields': missing,
            'cached_other_differences': [d for d in lv['cached_vs_runtime']
                                         if not any(k in json.dumps(d, ensure_ascii=False) for k in ('initial_state', 'starts', 'pulley', 'hanging'))],
            'start_state_gaps_for_device_routes': start_state_gaps(stem),
            'route_model': reach.get('passable'), 'route_reason': reach.get('reason'),
            'route_moves': len(reach.get('route', [])), 'model_moved': reach.get('moved_by_the_model'),
            'model_kept_still': reach.get('kept_still'), 'model_notes': reach.get('notes'),
            'replay_clears_now': sum(r['cleared'] for r in rp), 'replays': len(rp),
            'stored_real_game_wins': len(wins.get(stem, ())), 'stored_episodes': episodes.get(stem, 0),
            'stored_win_files': sorted(wins.get(stem, ()))[:3]})
    (RES / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    yes = lambda v: {True: '有', False: '無', None: '未完成'}.get(v, '—')
    lines = ['| 關卡 | 分組 | 網頁關卡 vs 現擷取 | 快取 | 模型路徑 | 實機證據 |', '| --- | --- | --- | --- | --- | --- |']
    for r in rows:
        cache = '相同' if not r['cached_missing_fields'] and not r['cached_other_differences'] else \
            ('缺 ' + '/'.join(r['cached_missing_fields'])) + ('（影響：' + '；'.join(r['start_state_gaps_for_device_routes']) + '）'
                                                             if r['start_state_gaps_for_device_routes'] else '')
        real = []
        if r['replays']:real.append(f"重播 {r['replay_clears_now']}/{r['replays']} 通關")
        if r['stored_real_game_wins']:real.append(f"既有紀錄 {r['stored_real_game_wins']} 檔有通關")
        lines.append(f"| {r['level']} | {r['split']} | {'一致' if r['web_level_vs_fresh_capture'] == 'same' else '不一致'} | {cache} | "
                     f"{yes(r['route_model'])} | {'；'.join(real) or '—'} |")
    (RES / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
