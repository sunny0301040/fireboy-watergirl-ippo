"""Paired frozen-policy comparison. Both models get the full 2,000 steps on each trial."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

from workflow_utils import HERE
from .games import browser_game
from .train import BASE, PURE_SHA, digest


# The four V8 training levels with maximum path progress and two high-return failures.
DIAGNOSTICS = ('forest_06_1', 'forest_07', 'forest_12', 'forest_26', 'forest_16', 'forest_bonus_3')


def evaluate_level(job):
    import torch
    from ippo_core import IndependentPPO
    torch.set_num_threads(1)
    paths, level, count, first, out = job
    models = {}
    for label, path in paths.items():
        pair, _ = IndependentPPO.load(path)
        for model in pair.models.values():
            model.eval()
        models[label] = pair
    cfg = dict(max_steps=2000, action_repeat=8, stall_steps=0)
    stem = Path(level).stem
    rows = []
    for attempt in range(3):
        try:
            with browser_game(out/'maps'/stem, cfg) as game:
                for i in range(count):
                    seed = first + i
                    for label, pair in models.items():
                        if any(r['seed'] == seed and r['model'] == label for r in rows):
                            continue
                        obs = game.reset(level)
                        if pair.feature_names != game.env.encoder.names:
                            raise ValueError('Observation schema mismatch')
                        torch.manual_seed(seed)
                        while True:
                            result = game.step(pair.act(obs)[0])
                            if result['episode']:
                                rows.append(dict(seed=seed, model=label, **result['episode']))
                                break
                            obs = result['obs']
            break
        except Exception:
            if attempt == 2:
                raise
    (out/(stem+'.json')).write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print(stem, len(rows), 'episodes', flush=True)
    return rows


def summarize(rows):
    return dict(episodes=len(rows), wins=sum(r['success'] for r in rows),
                deaths=sum(r['reason']=='death' for r in rows), timeouts=sum(r['reason']=='timeout' for r in rows),
                mean_path_progress=mean(r['progress'] for r in rows),
                mean_joint_progress=mean(r['joint_progress'] for r in rows),
                mean_gems=mean(r['gems_collected'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--skip-baseline', action='store_true', help='Run only this checkpoint on the same seeds.')
    parser.add_argument('--out', type=Path, help='New directory for a separate evaluation.')
    args = parser.parse_args()
    if not args.skip_baseline and digest(BASE) != PURE_SHA:
        parser.error('The V8 baseline has changed.')
    paths = {} if args.skip_baseline else {'v8': BASE}
    paths['continued'] = args.checkpoint
    out = args.out or args.checkpoint.parent.parent / ('eval_' + args.checkpoint.stem)
    out.mkdir(exist_ok=False)
    sets = json.loads((HERE/'level_sets.json').read_text(encoding='utf-8'))
    selected = [level for level in sets['train'] if Path(level).stem in DIAGNOSTICS]
    groups = [('validation', sets['validation'], 5, 13026), ('diagnostics', selected, 3, 14026)]
    summary = {'base_sha256': None if args.skip_baseline else PURE_SHA, 'continued_sha256': digest(args.checkpoint)}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for group, levels, n, first in groups:
            jobs = [(paths, level, n, first+i*n, out) for i, level in enumerate(levels)]
            trials = [r for records in executor.map(evaluate_level, jobs) for r in records]
            summary[group] = {label: summarize([r for r in trials if r['model']==label])
                              for label in paths}
            print(group, summary[group], flush=True)
            (out/'comparison.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
