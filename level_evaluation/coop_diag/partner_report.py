"""Partner-replacement report for run_pairs.py outputs: does each model need its partner, and do its cooperation events
exceed chance?

Usage (from the repository root):
  python level_evaluation/coop_diag/partner_report.py RUN_DIR [--baseline level_evaluation/coop_diag] [--demos DIR]
         [--levels forest_07 forest_13 ...]

Runs are named FIRE_WATER (final_final, final_random, idle_final, ...). A run missing from RUN_DIR is taken from the
baseline directory (random_random and mixed_* from run_diagnosis.py). For every model tag X with a self-play run:
- chance: X_X against random_random (each role's path progress, episodes with an assist, wins);
- Fireboy needs its partner: X_X against X_random and X_idle (Fireboy's progress);
- Watergirl needs its partner: X_X against random_X and idle_X (Watergirl's progress).
A role that does as well with an idle or random partner plays an individual strategy; cooperation shows as a drop.
--demos adds demo_control.py's summary: the same metrics on recorded demonstrations, as a reference for play that
does cooperate. --levels keeps only those levels in every run (baseline runs included), so runs played on more
levels are compared on the same ones. Writes RUN_DIR/report.md and report.json. Tests: two-sided permutation test on per-episode progress,
Fisher's exact test on episodes with an assist and on wins.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import ROLES, episodes, fisher_p, fmt_p, mean, permutation_p, progress, short, stats, table  # noqa: E402

PARTNERS = ('random', 'idle')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--baseline', type=Path, default=HERE)
    parser.add_argument('--demos', type=Path)
    parser.add_argument('--levels', nargs='+', help='Only these levels (stems) in every run.')
    args = parser.parse_args()
    runs = {}
    for directory in (args.baseline, args.run_dir):  # the run directory wins when both hold a run
        for path in sorted(directory.glob('*.json')):
            if path.stem.count('_') != 1 or path.stem in ('analysis',):
                continue
            data = json.loads(path.read_text(encoding='utf-8'))
            if 'levels' in data:
                if args.levels:
                    data['levels'] = [l for l in data['levels'] if short(l['level']) in args.levels]
                runs[path.stem] = data
    tags = sorted({n.split('_')[0] for n in runs} - set(PARTNERS))
    result = {'levels': args.levels, 'runs': {}, 'comparisons': []}
    rows = []
    for name in sorted(runs):
        s = stats(episodes(runs[name]))
        result['runs'][name] = s
        rows.append({'run': name, **s})
    cols = [('run', 'run'), ('wins', 'wins'), ('deaths', 'deaths'), ('steps', 'mean_steps'), ('prog F', 'progress_fireboy'),
            ('prog W', 'progress_watergirl'), ('activ', 'activations'), ('by F', 'activations_fireboy'),
            ('by W', 'activations_watergirl'), ('assists', 'assists'), ('eps w/ assist', 'episodes_with_assist'),
            ('premature', 'premature_releases'), ('coord fail', 'coordination_failures')]

    def compare(title, a, b, roles):
        if a not in runs or b not in runs:
            return None
        ea, eb = episodes(runs[a]), episodes(runs[b])
        row = {'comparison': title, 'a': a, 'b': b}
        for r in roles:
            pa, pb = [progress(e, r) for e in ea], [progress(e, r) for e in eb]
            row[f'progress {r}'] = f'{mean(pa)} vs {mean(pb)} (p={fmt_p(permutation_p(pa, pb))})'
        ka, kb = (sum(e['cooperation']['assists'] > 0 for e in x) for x in (ea, eb))
        row['episodes with assist'] = f'{ka}/{len(ea)} vs {kb}/{len(eb)} (p={fmt_p(fisher_p(ka, len(ea), kb, len(eb)))})'
        wa, wb = (sum(e['success'] for e in x) for x in (ea, eb))
        row['wins'] = f'{wa}/{len(ea)} vs {wb}/{len(eb)} (p={fmt_p(fisher_p(wa, len(ea), wb, len(eb)))})'
        result['comparisons'].append(row)
        return row

    comparisons = []
    for x in tags:
        own = f'{x}_{x}'
        if own not in runs:
            continue
        comparisons.append(compare(f'{x}: against two random roles (chance)', own, 'random_random', ROLES))
        for partner in PARTNERS:
            comparisons.append(compare(f'{x} Fireboy: partner {x} -> {partner}', own, f'{x}_{partner}', ('fireboy',)))
            comparisons.append(compare(f'{x} Watergirl: partner {x} -> {partner}', own, f'{partner}_{x}', ('watergirl',)))
    comparisons = [c for c in comparisons if c]
    md = ['# Partner replacement and chance', '', f'Runs: {", ".join(sorted(runs))}.',
          f'Levels: {", ".join(args.levels) if args.levels else "all levels of each run"}.', '', table(rows, cols), '',
          '## Comparisons (a vs b; permutation test on per-episode progress, Fisher test on episodes with an assist and wins)',
          '', table(comparisons, [(k, k) for k in ('comparison', 'a', 'b', 'progress fireboy', 'progress watergirl',
                                                   'episodes with assist', 'wins')]), '']
    if args.demos and (args.demos/'summary.json').exists():
        demos = json.loads((args.demos/'summary.json').read_text(encoding='utf-8'))
        result['demos'] = demos
        md += ['## Recorded demonstrations (reference for play that cooperates)', '',
               table([r for r in demos['files'] if 'error' not in r],
                     [(k, k) for k in ('file', 'level', 'source', 'reproduced', 'groups', 'activations', 'assists',
                                       'premature_releases', 'door_arrival_gap')]), '',
               f"Overall: {demos['overall']}", '']
    (args.run_dir/'report.md').write_text('\n'.join(md), encoding='utf-8')
    (args.run_dir/'report.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('\n'.join(md), flush=True)


if __name__ == '__main__':
    main()
