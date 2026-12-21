"""Frozen-policy evaluation from the spawn: clear rate per level for one or more checkpoints on the same seeds.

Usage: python -m frontier_ippo.evaluate OUT_DIR LABEL=CHECKPOINT [LABEL=CHECKPOINT ...] --levels forest_03 forest_07
       [--episodes 4] [--mode sample|greedy|both] [--workers 6] [--seed 21026] [--cooperation]

Every episode starts at the spawn and runs up to 2,000 steps with no stall cutoff (as team_ippo.evaluate does).
"sample" draws actions from the policy, "greedy" takes the most likely action. Each level runs in its own process
with a private map cache. Writes OUT_DIR/<level>.json with every episode and OUT_DIR/summary.json and summary.md.
--cooperation also feeds every step's snapshot to cooperation.py's tracker, as evaluate_levels.py does, and adds each
episode's cooperation events and their totals (activations, assists, premature releases, coordination failures).

progress and joint_progress come from team_ippo's game and read LevelGrid.door_distance, as in every earlier evaluation.
Every episode also gets them as nowall.py reads the distance (never through a wall): nowall_progress and
nowall_joint_progress, with each role's capped and leaking steps; summary.md shows the no-wall progress next to the
progress.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

from features import ROLES
from team_ippo.games import browser_game
from team_ippo.reward import Progress
from workflow_utils import HERE
from .nowall import NoWall


def evaluate_level(job):
    import torch
    from ippo_core import IndependentPPO
    torch.set_num_threads(1)
    paths, level, count, first, out, modes, max_steps, cooperation = job
    if cooperation:
        from cooperation import CooperationTracker
    models = {}
    for label, path in paths.items():
        pair, _ = IndependentPPO.load(path)
        for model in pair.models.values():
            model.eval()
        models[label] = pair
    cfg = dict(max_steps=max_steps, action_repeat=8, stall_steps=0)
    stem = Path(level).stem
    rows = []
    for attempt in range(3):
        try:
            with browser_game(out/'maps'/stem, cfg) as game:
                for i in range(count):
                    seed = first + i
                    for mode in modes:
                        for label, pair in models.items():
                            if any(r['seed'] == seed and r['model'] == label and r['mode'] == mode for r in rows):
                                continue
                            obs = game.reset(level)
                            if pair.feature_names != game.env.encoder.names:
                                raise ValueError('Observation schema mismatch')
                            torch.manual_seed(seed)
                            tracker = CooperationTracker(game.env.level) if cooperation else None
                            nowall = NoWall(game.env.encoder.grid)
                            walled = Progress(nowall.frame(game.env._last_live)[0])  # measures only; pays nothing
                            while True:
                                result = game.step(pair.act(obs, deterministic=mode == 'greedy')[0])
                                if tracker:
                                    tracker.observe(game.env._last_live)  # the step's live snapshot (info['snapshot'])
                                if not result['terminated']:  # Progress skips terminal frames as well
                                    walled.advance(nowall.frame(game.env._last_live)[0])
                                if result['episode']:
                                    row = dict(seed=seed, model=label, mode=mode, **result['episode'], **nowall.fields(walled))
                                    if tracker:
                                        actors = (game.env._last_live or {}).get('actors') or {}
                                        row['cooperation'] = tracker.summary(
                                            bool(row['success']), {r: (actors.get(r) or {}).get('collected_diamonds') for r in ROLES})
                                    rows.append(row)
                                    break
                                obs = result['obs']
            break
        except Exception as error:
            print(stem, 'attempt', attempt + 1, 'failed:', type(error).__name__, error, flush=True)
            if attempt == 2:
                raise
    (out/(stem + '.json')).write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print(stem, len(rows), 'episodes', flush=True)
    return rows


def summarize(rows):
    out = dict(episodes=len(rows), wins=sum(r['success'] for r in rows), deaths=sum(r['reason'] == 'death' for r in rows),
               timeouts=sum(r['reason'] == 'timeout' for r in rows),
               mean_path_progress=round(mean(r['progress'] for r in rows), 4) if rows else None,
               mean_joint_progress=round(mean(r['joint_progress'] for r in rows), 4) if rows else None)
    if rows and all('nowall_progress' in r for r in rows):
        out.update(mean_nowall_path_progress=round(mean(r['nowall_progress'] for r in rows), 4),
                   mean_nowall_joint_progress=round(mean(r['nowall_joint_progress'] for r in rows), 4),
                   nowall_leak_steps=sum(r[f'nowall_leaks_{role}'] for r in rows for role in ROLES),
                   episodes_with_nowall_leak=sum(any(r[f'nowall_leaks_{role}'] for role in ROLES) for r in rows))
    coop = [r['cooperation'] for r in rows if 'cooperation' in r]
    if coop:
        out.update(activations=sum(c['activations'] for c in coop), assists=sum(c['assists'] for c in coop),
                   episodes_with_assist=sum(c['assists'] > 0 for c in coop),
                   premature_releases=sum(c['premature_releases'] for c in coop),
                   coordination_failures=sum(c['coordination_failures'] for c in coop))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('models', nargs='+', help='LABEL=CHECKPOINT')
    parser.add_argument('--levels', nargs='+', required=True)
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--mode', choices=('sample', 'greedy', 'both'), default='sample')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=21026)
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--cooperation', action='store_true', help="Record cooperation.py's events for every episode.")
    args = parser.parse_args()
    paths = {}
    for item in args.models:
        label, _, path = item.partition('=')
        if not path or not Path(path).exists():
            parser.error(f'Expected LABEL=CHECKPOINT with an existing file: {item}')
        paths[label] = str(Path(path).resolve())
    sets = json.loads((HERE/'level_sets.json').read_text(encoding='utf-8'))
    by_stem = {Path(f).stem: f for name in ('train', 'validation', 'test') for f in sets[name]}
    levels = [by_stem.get(Path(name).stem, name) for name in args.levels]
    modes = ('sample', 'greedy') if args.mode == 'both' else (args.mode,)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(paths, level, args.episodes, args.seed + 100 * i, args.out, modes, args.max_steps, args.cooperation)
            for i, level in enumerate(levels)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = [r for records in executor.map(evaluate_level, jobs) for r in records]
    summary = dict(models=paths, episodes_per_level=args.episodes, modes=list(modes), levels=levels, per_level={}, overall={})
    lines = ['| level | ' + ' | '.join(f'{label} {mode}' for mode in modes for label in paths) + ' |',
             '|---|' + '---|' * (len(modes) * len(paths))]
    for level in levels:
        stem = Path(level).stem
        summary['per_level'][stem] = {f'{label}/{mode}': summarize([r for r in rows if r['level'] == level and r['model'] == label
                                                                   and r['mode'] == mode]) for mode in modes for label in paths}
        cells = [summary['per_level'][stem][f'{label}/{mode}'] for mode in modes for label in paths]
        lines.append(f'| {stem} | ' + ' | '.join(f"{c['wins']}/{c['episodes']} wins, {c['deaths']} deaths, "
                                                  f"progress {c['mean_path_progress']}"
                                                  + (f" (no-wall {c['mean_nowall_path_progress']})"
                                                     if 'mean_nowall_path_progress' in c else '') for c in cells) + ' |')
    for mode in modes:
        for label in paths:
            per = [summary['per_level'][Path(l).stem][f'{label}/{mode}'] for l in levels]
            summary['overall'][f'{label}/{mode}'] = dict(
                summarize([r for r in rows if r['model'] == label and r['mode'] == mode]),
                levels_cleared_half=sum(p['episodes'] and p['wins'] / p['episodes'] >= .5 for p in per),
                levels_cleared_once=sum(p['wins'] > 0 for p in per))
    lines += ['', '| model | wins | levels cleared at least half the time | levels cleared at least once | '
                  'progress (no-wall) | episodes with a reading capped by 10+ tiles |', '|---|---|---|---|---|---|']
    lines += [f"| {key} | {v['wins']}/{v['episodes']} | {v['levels_cleared_half']} | {v['levels_cleared_once']} | "
              f"{v['mean_path_progress']} ({v.get('mean_nowall_path_progress')}) | {v.get('episodes_with_nowall_leak')} |"
              for key, v in summary['overall'].items()]
    if args.cooperation:
        lines += ['', '| model | activations | assists | episodes with an assist | premature releases | coordination failures |',
                  '|---|---|---|---|---|---|']
        lines += [f"| {key} | {v.get('activations')} | {v.get('assists')} | {v.get('episodes_with_assist')} | "
                  f"{v.get('premature_releases')} | {v.get('coordination_failures')} |" for key, v in summary['overall'].items()]
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.out/'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
