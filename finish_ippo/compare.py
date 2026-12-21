"""Frozen, matched evaluations on 6 training probes and the 6 validation maps."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from team_ippo.evaluate import DIAGNOSTICS, evaluate_level, summarize
from team_ippo.train import digest
from workflow_utils import HERE, save_json_new
from .train import PARENT, PARENT_SHA, ARMS

COUNT = 5
SEEDS = {'diagnostics': 32000, 'validation': 33000}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checkpoints(root):
    if digest(PARENT) != PARENT_SHA:
        raise ValueError('Original checkpoint mismatch')
    paths = {'parent': PARENT}
    configs = []
    for name in ARMS:
        cfg = read(root/name/'config.json')
        stats = read(root/name/'training_summary.json')
        if (stats['status']!='complete' or stats['env_steps']!=1_766_464 or cfg['fork_sha256']!=PARENT_SHA
                or cfg['arm']!=name or cfg['reward_condition']!=ARMS[name] or cfg['smoke']):
            raise ValueError(f'Incomplete training for {name}')
        paths[name] = root/name/'checkpoints'/Path(stats['latest_checkpoint']).name
        configs.append(cfg)
    for key in ('schedule','block_steps','ppo','start_steps','total_steps','levels','environment_fingerprint'):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f'Unmatched training parameter {key}')
    return paths


def tasks(paths, out):
    splits = read(HERE/'level_sets.json')
    groups = {'diagnostics':[f for f in splits['train'] if Path(f).stem in DIAGNOSTICS],
              'validation':splits['validation']}
    for group, levels in groups.items():
        if len(levels)!=6 or set(levels).intersection(splits['test']):
            raise ValueError('Unexpected evaluation split')
        for i, level in enumerate(levels):
            keys = list(paths)
            off = i % len(keys)
            order = {k:paths[k] for k in keys[off:]+keys[:off]}
            yield group, (order, level, COUNT, SEEDS[group]+i*COUNT, out)


def check(job):
    order, level, count, start, out = job
    rows = read(out/(Path(level).stem+'.json'))
    keys = {(k,seed) for k in order for seed in range(start,start+count)}
    if len(rows)!=len(keys) or {(r['model'],r['seed']) for r in rows}!=keys:
        raise ValueError(f'Incorrect seeds for {level}')
    for r in rows:
        if (r['error'] or r['level']!=level or r['reason'] not in ('timeout','win','death')
                or not 0<r['episode_steps']<=2000 or (r['reason']=='timeout' and r['episode_steps']!=2000)
                or r['success']!=int(r['reason']=='win')):
            raise ValueError(f'Unexpected result on {level}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    paths = checkpoints(args.root)
    out = args.root/'comparison'
    spec = dict(models={k:digest(v) for k,v in paths.items()}, trials=COUNT, seed_start=SEEDS,
                stall_steps=0, max_steps=2000, action_repeat=8, scoring='joint_progress_v1')
    if out.exists():
        if read(out/'settings.json') != spec:
            raise ValueError('Existing trials were produced under different settings')
    else:
        out.mkdir()
        save_json_new(out/'settings.json',spec)
    all_jobs = list(tasks(paths,out))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in SEEDS:
            jobs = [j for g,j in all_jobs if g==group]
            missing = [j for j in jobs if not (out/(Path(j[1]).stem+'.json')).exists()]
            for _ in pool.map(evaluate_level,missing):
                pass
            rows = [row for job in jobs for row in check(job)]
            summary = {k:summarize([r for r in rows if r['model']==k]) for k in paths}
            print(group, summary, flush=True)
            report = out/(group+'.json')
            if not report.exists():
                save_json_new(report,summary)
            elif read(report)!=summary:
                raise ValueError('Inconsistent summary')


if __name__ == '__main__':
    main()
