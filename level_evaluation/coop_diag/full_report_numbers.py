"""Numbers of the complete cooperation report (完整版合作評估報告) that split_report.py does not print.

Usage (from the repository root): .venv/Scripts/python.exe level_evaluation/coop_diag/full_report_numbers.py

Reads the same per-episode files as split_report.py: level_evaluation/coop_diag/<pair>.json (four training levels and
validation forest_05/13) and level_evaluation/coop_diag/by_split/<pair>.json (the other six levels), plus
by_split/report.json for the p-values. Prints:
- episodes with an assist: the five model-only pairs pooled against Random+Random, per level set and overall
  (Fisher's exact test, as in analyze.py), with Wilson 95% intervals per pair and set;
- per level: wins, deaths, mean steps, activations and episodes with an assist (model pairs, pairs with one Random,
  Random+Random), and which role operated the device in each assist;
- door arrivals (cooperation.py: first step within 40 px of the role's own door) and the forest_07 episodes;
- how many p-values report.json holds and the smallest one.
Nothing is written to disk.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from analyze import fisher_p, short  # noqa: E402

PAIRS = ['mixed_mixed', 'pure960k_pure960k', 'bc960k_bc960k', 'pure960k_bc960k', 'bc960k_pure960k',
         'mixed_random', 'random_mixed', 'random_random']
MODEL_PAIRS, ONE_RANDOM = PAIRS[:5], ['mixed_random', 'random_mixed']
SETS = ('train', 'validation', 'test')


def load():
    """[(pair, level, set, episode)] from both runs."""
    sets = json.loads((ROOT / 'level_sets.json').read_text(encoding='utf-8'))
    set_of = {short(f): s for s in SETS for f in sets[s]}
    out = []
    for folder in (HERE, HERE / 'by_split'):
        for pair in PAIRS:
            run = json.loads((folder / f'{pair}.json').read_text(encoding='utf-8'))
            for level in run['levels']:
                lv = short(level['level'])
                out += [(pair, lv, set_of[lv], e) for e in level['episodes']]
    return out


def assisted(e):
    return e['cooperation']['assists'] > 0


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (p + z * z / (2 * n) - h) / d), (p + z * z / (2 * n) + h) / d


def main():
    rows = load()
    print('Episodes with an assist: five model pairs pooled vs Random+Random')
    for s in SETS + ('all',):
        sel = [r for r in rows if s in (r[2], 'all')]
        km, nm = sum(assisted(e) for p, _, _, e in sel if p in MODEL_PAIRS), sum(p in MODEL_PAIRS for p, *_ in sel)
        kr, nr = sum(assisted(e) for p, _, _, e in sel if p == 'random_random'), sum(p == 'random_random' for p, *_ in sel)
        print(f'  {s:10} {km}/{nm} vs {kr}/{nr}  p={fisher_p(km, nm, kr, nr)}')
    print('\nEpisodes with an assist per pair and set (Wilson 95% interval)')
    for s in SETS:
        for pair in PAIRS:
            eps = [e for p, _, ss, e in rows if p == pair and ss == s]
            k = sum(map(assisted, eps))
            lo, hi = wilson(k, len(eps))
            print(f'  {s:10} {pair:18} {k}/{len(eps)}  [{lo:.3f}, {hi:.3f}]')

    print('\nPer level: wins, deaths, mean steps, activations, episodes with an assist (model/one Random/Random+Random)')
    for s in SETS:
        for lv in sorted({lv for _, lv, ss, _ in rows if ss == s}):
            sel = [(p, e) for p, l, _, e in rows if l == lv]
            ops = {'fireboy': 0, 'watergirl': 0}
            for _, e in sel:
                for role, n in e['cooperation']['assists_by_operator'].items():
                    ops[role] += n
            print(f'  {s:10} {lv:15} wins {sum(e["success"] for _, e in sel)}/{len(sel)}'
                  f'  deaths {sum(e["died"] for _, e in sel)}  steps {round(sum(e["steps"] for _, e in sel) / len(sel))}'
                  f'  activations {sum(e["cooperation"]["activations"] for _, e in sel)}'
                  f'  assist episodes {sum(assisted(e) for p, e in sel if p in MODEL_PAIRS)}'
                  f'/{sum(assisted(e) for p, e in sel if p in ONE_RANDOM)}'
                  f'/{sum(assisted(e) for p, e in sel if p == "random_random")}'
                  f'  assists by operator {ops}')

    print('\nDoor arrivals per pair and set (episodes: Fireboy, Watergirl, both)')
    arrived = lambda e, role: e['cooperation']['door_arrival_step'][role] is not None  # noqa: E731
    for s in SETS:
        for pair in PAIRS:
            eps = [e for p, _, ss, e in rows if p == pair and ss == s]
            both = sum(arrived(e, 'fireboy') and arrived(e, 'watergirl') for e in eps)
            print(f'  {s:10} {pair:18} {sum(arrived(e, "fireboy") for e in eps)} {sum(arrived(e, "watergirl") for e in eps)} {both}')
    print('\nforest_07 episodes (win, death, steps, door arrival steps, gap)')
    for p, lv, _, e in rows:
        if lv == 'forest_07':
            c = e['cooperation']
            print(f'  {p:18} win={e["success"]} died={e["died"]} steps={e["steps"]} arrival={c["door_arrival_step"]} gap={c["door_arrival_gap"]}')

    report = json.loads((HERE / 'by_split' / 'report.json').read_text(encoding='utf-8'))
    ps = [float(cell.rsplit('p=', 1)[1].rstrip(')')) for row in report['comparisons']
          for key, cell in row.items() if key.startswith(('progress_', 'episodes_')) and 'p=' in cell
          and cell.rsplit('p=', 1)[1].rstrip(')') not in ('n/a', '<0.001')]
    print(f'\np-values in by_split/report.json: {len(ps)} from {len(report["comparisons"])} comparisons, smallest {min(ps)}')


if __name__ == '__main__':
    main()
