"""Level sets for the pusher cooperation test: device rooms whose puzzles all need one role to hold a pusher for the other.

From level_variants/train_devices and level_variants/probe_devices (device_rooms.py), the rooms with at most 2 storeys
whose puzzles are only pusher gates (a pusher on each side of a gate, held only while someone stands on it, so the roles
take turns holding it for each other) and whose link between storeys, if any, is stairs or a lift (a pusher above and
below it, held for the partner too), with at least one pusher gate or lift. Writes

  level_variants/train_pushers/index.json   (from train_devices: for training)
  level_variants/probe_pushers/index.json   (from probe_devices: never trained on, for evaluation)

Their kept lists point at the rooms in their own sets (no room is copied or changed), so train_levels.py --levels
variants/train_pushers and evaluate_levels.py ... variants/probe_pushers load them like any variant set.

Usage: python level_evaluation/pushers/make_sets.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / 'level_variants'
SETS = {'train_pushers': 'train_devices', 'probe_pushers': 'probe_devices'}
MAX_STOREYS = 2
PUZZLES = {'plain', 'pusher_gate'}
LINKS = {'stairs', 'lift'}


def kind(doc):
    """('1 storey', ...) description of a device room, and whether it belongs in the pusher sets."""
    change = doc['changes'][0];puzzles = set(change.get('puzzles', []));links = set(change.get('links', []))
    keep = (doc.get('kind') == 'device_room' and change.get('storeys', 0) <= MAX_STOREYS and puzzles <= PUZZLES and links <= LINKS
            and ('pusher_gate' in puzzles or 'lift' in links))
    parts = [f"{change.get('storeys')} storey" + ('s' if change.get('storeys') != 1 else '')]
    parts += [f"{change['puzzles'].count('pusher_gate')} pusher gate" + ('s' if change['puzzles'].count('pusher_gate') != 1 else '')] if 'pusher_gate' in puzzles else []
    parts += ['lift'] if 'lift' in links else []
    return ', '.join(parts), keep


def main():
    for name, source in SETS.items():
        index = json.loads((VARIANTS / source / 'index.json').read_text(encoding='utf-8'))
        kept, kinds = {}, Counter()
        for file, value in index['kept'].items():
            label, keep = kind(json.loads((VARIANTS / file[len('variants/'):]).read_text(encoding='utf-8')))
            if keep:kept[file] = value;kinds[label] += 1
        out = {'description': f'Pusher cooperation test (level_evaluation/pushers/make_sets.py): the rooms of {source} with at most '
                              f'{MAX_STOREYS} storeys whose puzzles are only pusher gates and whose links are stairs or lifts, with at '
                              'least one pusher gate or lift. The files stay in their own set.',
               'source': f'variants/{source}', 'seed': index.get('seed'), 'kinds': dict(kinds.most_common()), 'kept': kept, 'rejected': {}}
        (VARIANTS / name).mkdir(exist_ok=True)
        (VARIANTS / name / 'index.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(f'variants/{name}: {len(kept)} of {len(index["kept"])} rooms from variants/{source}:', dict(kinds.most_common()))


if __name__ == '__main__':
    main()
