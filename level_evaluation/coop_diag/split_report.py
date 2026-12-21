"""Cooperation of the eight coop_diag pairs, reported separately on training, validation and test levels.

Usage (from the repository root): .venv/Scripts/python.exe level_evaluation/coop_diag/split_report.py [NEW_DIR]

Reads the first diagnosis (level_evaluation/coop_diag/<pair>.json: four training levels and two validation levels)
and the runs in NEW_DIR (default level_evaluation/coop_diag/by_split, run_pairs.py outputs on more validation and
test levels), assigns every level to its set with level_sets.json, and writes NEW_DIR/report.md and report.json.
Metrics and tests are the ones of analyze.py (cooperation.py definitions; permutation test on per-episode progress,
Fisher's exact test on episodes with an assist). Levels still running are left out and listed as missing.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(ROOT))  # after this folder, so analyze is the one next to this file
from analyze import ROLES, fisher_p, fmt_p, mean, permutation_p, progress, short, stats, table  # noqa: E402
from cooperation import CooperationTracker  # noqa: E402

PAIRS = ['mixed_mixed', 'pure960k_pure960k', 'bc960k_bc960k', 'pure960k_bc960k', 'bc960k_pure960k',
         'mixed_random', 'random_mixed', 'random_random']
SETS = ('train', 'validation', 'test')
COLS = [('pair (F+W)', 'pair'), ('levels', 'levels'), ('episodes', 'episodes'), ('wins', 'wins'), ('deaths', 'deaths'),
        ('steps', 'mean_steps'), ('prog F', 'progress_fireboy'), ('prog W', 'progress_watergirl'),
        ('activ', 'activations'), ('by F', 'activations_fireboy'), ('by W', 'activations_watergirl'),
        ('no op', 'activations_no_operator'), ('assists', 'assists'), ('assist/activ', 'assists_per_activation'),
        ('eps w/ assist', 'episodes_with_assist'), ('premature', 'premature_releases'),
        ('coord fail', 'coordination_failures'), ('resp med', 'median_response_steps')]
SPECS = [('Fireboy dependence (partner mixed -> Random)', 'mixed_mixed', 'mixed_random', 'fireboy'),
         ('Watergirl dependence (partner mixed -> Random)', 'mixed_mixed', 'random_mixed', 'watergirl'),
         ('960k pair: pure vs BC+IPPO', 'pure960k_pure960k', 'bc960k_bc960k', None),
         ('pure Fireboy, partner pure -> BC', 'pure960k_pure960k', 'pure960k_bc960k', 'fireboy'),
         ('pure Watergirl, partner pure -> BC', 'pure960k_pure960k', 'bc960k_pure960k', 'watergirl'),
         ('BC Fireboy, partner BC -> pure', 'bc960k_bc960k', 'bc960k_pure960k', 'fireboy'),
         ('BC Watergirl, partner BC -> pure', 'bc960k_bc960k', 'pure960k_bc960k', 'watergirl')]


def level_sets():
    sets = json.loads((ROOT / 'level_sets.json').read_text(encoding='utf-8'))
    return {short(f): name for name in SETS for f in sets[name]}


def devices(level):
    """Device count by type (the evaluator's 'devices': every Objects-layer entity) and lever/pusher -> platform groups."""
    lv = json.loads((ROOT / 'parsed_level' / 'levels' / f'{level}.json').read_text(encoding='utf-8'))
    kinds = {}
    for e in lv['entities']:
        if e.get('layer') == 'Objects':
            kinds[e['type']] = kinds.get(e['type'], 0) + 1
    return {'devices': sum(kinds.values()), 'kinds': kinds, 'groups': len(CooperationTracker(lv).groups)}


def collect(new_dir, set_of):
    """episodes[pair][set] = list of (level, episode); sources[level] = file it came from; expected levels per set."""
    episodes = {p: {s: [] for s in SETS} for p in PAIRS}
    levels = {s: [] for s in SETS}
    missing, errors = [], []
    for folder in (HERE, new_dir):
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        per_level = manifest['episodes_per_level']
        for lv in map(short, manifest['levels']):
            if lv not in levels[set_of[lv]]:
                levels[set_of[lv]].append(lv)
        for pair in PAIRS:
            p = folder / f'{pair}.json'
            run = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'levels': []}
            done = {short(l['level']): l for l in run['levels']}
            for lv in map(short, manifest['levels']):
                l = done.get(lv)
                if l and l.get('error'):
                    errors.append(f'{pair} {lv}: {l["error"]}')
                if not l or len(l['episodes']) < per_level:
                    missing.append(f'{pair} {lv}')
                    continue
                episodes[pair][set_of[lv]] += [(lv, e) for e in l['episodes']]
    return episodes, levels, missing, errors


def main():
    new_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'by_split'
    new_dir = new_dir if new_dir.is_absolute() else ROOT / new_dir
    set_of = level_sets()
    episodes, levels, missing, errors = collect(new_dir, set_of)
    result = {'levels': {s: {lv: devices(lv) for lv in levels[s]} for s in SETS}, 'per_set': {}, 'per_level': {},
              'comparisons': [], 'missing': missing, 'errors': errors}
    md = ['# Cooperation by level set', '',
          'Pairs are Fireboy+Watergirl. Training and validation levels forest_05/13 come from the first diagnosis '
          '(level_evaluation/coop_diag), the rest from ' + str(new_dir.relative_to(ROOT)).replace('\\', '/') + '.', '']
    md += ['## Levels and devices', '', table(
        [{'set': s, 'level': lv, **d, 'kinds': ', '.join(f'{k} {v}' for k, v in sorted(d['kinds'].items()))}
         for s in SETS for lv, d in result['levels'][s].items()],
        [('set', 'set'), ('level', 'level'), ('devices', 'devices'), ('kinds', 'kinds'), ('lever/pusher groups', 'groups')]), '']
    md += [f'Total devices: ' + ', '.join(f"{s} {sum(d['devices'] for d in result['levels'][s].values())}" for s in SETS)
           + '; groups: ' + ', '.join(f"{s} {sum(d['groups'] for d in result['levels'][s].values())}" for s in SETS), '']
    if missing:
        md += [f'Not finished yet ({len(missing)} pair-levels): ' + ', '.join(missing), '']
    if errors:
        md += ['Errors: ' + '; '.join(errors), '']
    for s in SETS:
        rows = []
        for pair in PAIRS:
            eps = [e for _, e in episodes[pair][s]]
            if eps:
                st = stats(eps)
                st['levels'] = len({lv for lv, _ in episodes[pair][s]})
                result['per_set'].setdefault(s, {})[pair] = st
                rows.append({'pair': pair, **st})
        md += [f'## {s}', '', table(rows, COLS), '']
        for lv in levels[s]:
            for pair in PAIRS:
                eps = [e for l, e in episodes[pair][s] if l == lv]
                if eps:
                    result['per_level'].setdefault(lv, {})[pair] = stats(eps)

    def compare(title, a, b, role, s):
        ea, eb = [e for _, e in episodes[a][s]], [e for _, e in episodes[b][s]]
        if not ea or not eb:
            return None
        row = {'set': s, 'comparison': title, 'a': a, 'b': b}
        for r in ([role] if role else ROLES):
            pa, pb = [progress(e, r) for e in ea], [progress(e, r) for e in eb]
            row[f'progress_{r}'] = f'{mean(pa)} vs {mean(pb)} (p={fmt_p(permutation_p(pa, pb))})'
        ka, kb = (sum(e['cooperation']['assists'] > 0 for e in x) for x in (ea, eb))
        row['episodes_with_assist'] = f'{ka}/{len(ea)} vs {kb}/{len(eb)} (p={fmt_p(fisher_p(ka, len(ea), kb, len(eb)))})'
        result['comparisons'].append(row)
        return row

    specs = [('vs Random+Random', p, 'random_random', None) for p in PAIRS if p != 'random_random'] + SPECS
    rows = [x for s in SETS for t, a, b, role in specs if (x := compare(t, a, b, role, s))]
    md += ['## Comparisons (a vs b; permutation test on progress, Fisher test on episodes with an assist)', '',
           table(rows, [(k, k) for k in ('set', 'comparison', 'a', 'b', 'progress_fireboy', 'progress_watergirl',
                                         'episodes_with_assist')]), '']
    md += ['## Per level', '']
    for s in SETS:
        for lv in levels[s]:
            rows = [{'pair': p, **st} for p, st in result['per_level'].get(lv, {}).items()]
            if rows:
                md += [f'### {lv} ({s})', '', table(rows, [c for c in COLS if c[1] not in ('levels',)]), '']
    (new_dir / 'report.md').write_text('\n'.join(md), encoding='utf-8')
    (new_dir / 'report.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('\n'.join(md[:40]))


if __name__ == '__main__':
    main()
