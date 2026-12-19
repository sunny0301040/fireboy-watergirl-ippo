"""Short independent continuation from the same parent, using its original reward."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from finish_ippo.workers import Workers
from finish_ippo.compare import check
from refine_ippo.assess import store, run_jobs
from team_ippo.train import digest
from workflow_utils import CsvLog, HERE, StopRequest
from .train import (BASE, BASE_SHA, START, UPDATES, BLOCK, N, LENGTH, ENVS, ROLLOUT,
                    FAMILIAR, read, restore, train_block)
from .assess import train_level, prior_rows, batches, report


def plan():
    groups = [('07','12',other) for other in ('06_1','26')*3]
    assert {c for group in groups for c in group} == set(FAMILIAR)
    return [dict(levels=[train_level(c) for c in group]) for group in groups]


def resume(path, sha, b, cfg):
    from ippo_core import IndependentPPO
    if digest(path) != sha:
        raise ValueError('Wrong checkpoint')
    pair, data = IndependentPPO.load(path, restore_rng=True)
    if data['steps']!=START+b*BLOCK or data['updates']!=UPDATES+b*N or data['run_config']!=cfg:
        raise ValueError('Mismatched continuation')
    return pair


def train(root):
    import torch
    torch.set_num_threads(1)
    root.mkdir(exist_ok=True)
    pair, data = restore(BASE,0,BASE_SHA)
    cfg = data['run_config'].copy()
    schedule = plan()
    target = START + len(schedule)*BLOCK
    sources = ['curriculum_ippo/consolidate.py','curriculum_ippo/train.py','curriculum_ippo/assess.py',
               'team_ippo/games.py','team_ippo/reward.py','finish_ippo/doors.py',
               'finish_ippo/train.py','finish_ippo/workers.py','ippo_core.py']
    cfg.update(trainer='curriculum_ippo.consolidate', resume=str(BASE), parent_sha256=BASE_SHA,
               envs=ENVS, start_steps=START, start_updates=UPDATES, total_steps=target,
               schedule=schedule, levels=sorted(train_level(c) for c in FAMILIAR),
               rollout=ROLLOUT, block_steps=LENGTH, training_source={p:digest(HERE/p) for p in sources})
    store(root/'config.json', cfg)
    previous, parent = BASE, BASE_SHA
    episodes, metrics = [], []
    games = None
    try:
        with StopRequest() as stop:
            for b, item in enumerate(schedule):
                steps, updates = START+(b+1)*BLOCK, UPDATES+(b+1)*N
                tag = 'final' if steps==target else 'block'
                path = root/'checkpoints'/f'step_{steps:09d}_u{updates:05d}_{tag}.pt'
                record = root/f'block_{b+1:02d}.json'
                if not record.exists():
                    if stop.requested or (root/'STOP').exists():
                        return None
                    for attempt in range(3):
                        try:
                            if games is None:
                                games = Workers(cfg,root/'maps')
                            rows, logs = train_block(pair,games,item,b,len(episodes),target)
                            break
                        except (RuntimeError,EOFError,OSError) as exc:
                            print('Interrupted block', b+1, exc, flush=True)
                            if games:
                                games.close()
                                games = None
                            if attempt==2:
                                raise
                            pair = resume(previous,parent,b,cfg) if b else restore(BASE,0,BASE_SHA)[0]
                    tmp = path.with_suffix(f'.{time.time_ns()}.tmp')
                    pair.save(tmp,steps=steps,updates=updates,run_config=cfg)
                    tmp.replace(path)
                    store(record,dict(episodes=rows, updates=logs, sha256=digest(path), parent_sha256=parent))
                block = read(record)
                if block['parent_sha256'] != parent:
                    raise ValueError('Parent mismatch')
                previous, parent = path, block['sha256']
                pair = resume(path,parent,b+1,cfg)
                episodes.extend(block['episodes'])
                metrics.extend(block['updates'])
                print('Checked', path, flush=True)
    finally:
        if games:
            games.close()
    for filename, records in [('episodes.csv',episodes), ('updates.csv',metrics)]:
        if not (root/filename).exists():
            with CsvLog(root/filename, tuple(records[0])) as log:
                for row in records:
                    log.write(row)
    finished = [r for r in episodes if r['reason']!='block_cut']
    stats = dict(status='complete', env_steps=target, steps_added=target-START, updates_completed=updates,
                 episodes_completed=len(finished), successful_episodes=sum(r['success'] for r in finished),
                 block_cuts=len(episodes)-len(finished), outcomes=dict(Counter(r['reason'] for r in finished)),
                 latest_checkpoint=path.name, sha256=parent)
    store(root/'training_summary.json', stats)
    print(stats, flush=True)
    return path


def evaluate(root, workers):
    summary = read(root/'training_summary.json')
    path = root/'checkpoints'/summary['latest_checkpoint']
    if (digest(path)!=summary['sha256'] or summary['env_steps']!=START+len(plan())*BLOCK
            or digest(BASE)!=BASE_SHA or summary['status']!='complete'):
        raise ValueError('Incomplete or inconsistent model')
    store(root/'assessment.json', dict(final=digest(path),parent=BASE_SHA,choice='fixed final',
          max_steps=2000,action_repeat=8,stall_steps=0, fresh_seeds=[81000,81008],trials_per_fresh_level=8))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Both the old and new policy play eight fresh trials on each focal level.
        jobs = [({'parent':BASE,'continued':path},train_level(c),8,81000+8*i,root/'fresh')
                for i,c in enumerate(('07','12'))]
        run_jobs(pool,jobs)
        rows = [r for j in jobs for r in check(j)]
        report(root,'fresh',[r for r in rows if r['model']=='parent'],
               [r for r in rows if r['model']=='continued'])
        for group in ('diagnostics','validation'):
            jobs = batches(root, {'continued':path}, group)
            run_jobs(pool,jobs)
            report(root,group,prior_rows(group),[r for j in jobs for r in check(j)])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--eval-only',action='store_true')
    args = parser.parse_args()
    root = args.out/'consolidation'
    if args.eval_only or train(root):
        evaluate(root,args.workers)
