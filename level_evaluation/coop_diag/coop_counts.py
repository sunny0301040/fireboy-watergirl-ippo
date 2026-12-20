"""Per-level cooperation counts for the complete cooperation report.

For each of the 12 levels and each pair group (model pairs, one Random, Random+Random) it prints the assists with
the episodes that had one, and the re-toggles within REOPEN_STEPS (cooperation.py merges those into the same
activation). Reads the per-pair JSON of both evaluation runs and prints the markdown table used in the report.

Usage: .venv/Scripts/python.exe level_evaluation/coop_diag/coop_counts.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = [ROOT / 'level_evaluation/coop_diag', ROOT / 'level_evaluation/coop_diag/by_split']
GROUPS = {'模型搭配': ['mixed_mixed', 'pure960k_pure960k', 'bc960k_bc960k', 'pure960k_bc960k', 'bc960k_pure960k'],
          '一方 Random': ['mixed_random', 'random_mixed'],
          'Random＋Random': ['random_random']}
SPLITS = {'train': 'training', 'validation': 'validation', 'test': 'test'}


def load():
    episodes = {}
    for run in RUNS:
        for pairs in GROUPS.values():
            for pair in pairs:
                for level in json.loads((run / f'{pair}.json').read_text(encoding='utf-8'))['levels']:
                    episodes.setdefault(Path(level['level']).stem, {})[pair] = [e['cooperation'] for e in level['episodes']]
    return episodes


def main():
    episodes = load()
    sets = json.loads((ROOT / 'level_sets.json').read_text(encoding='utf-8'))
    split = {Path(f).stem: label for key, label in SPLITS.items() for f in sets[key]}
    order = list(SPLITS.values())
    names = sorted(episodes, key=lambda n: (order.index(split[n]), n))
    per_level = {g: sum(len(episodes[names[0]][p]) for p in pairs) for g, pairs in GROUPS.items()}
    head = [f'{g}（每關 {n} 局）' for g, n in per_level.items()]
    print('| 組別 | 關卡 | ' + ' | '.join(head) + ' | 30 步內反覆開關（' + '／'.join(GROUPS) + '） |')
    print('|' + '---|' * (len(head) + 3))
    total = {g: [0, 0, 0] for g in GROUPS}
    for name in names:
        cells, toggles = [], []
        for g, pairs in GROUPS.items():
            c = [x for p in pairs for x in episodes[name][p]]
            v = [sum(x['assists'] for x in c), sum(x['assists'] > 0 for x in c), sum(x['toggles'] for x in c)]
            total[g] = [a + b for a, b in zip(total[g], v)]
            cells.append(f'{v[0]}（{v[1]}）' if v[0] else '0')
            toggles.append(v[2])
        tog = '／'.join(f'{t:,}' for t in toggles) if any(toggles) else '0'
        print(f'| {split[name]} | {name} | ' + ' | '.join(cells) + f' | {tog} |')
    cells = [f'{a}（{e}）' for a, e, _ in total.values()]
    print(f'| 合計 | {len(names)} 關 | ' + ' | '.join(cells) + ' | ' + '／'.join(f'{t:,}' for _, _, t in total.values()) + ' |')


if __name__ == '__main__':
    main()
