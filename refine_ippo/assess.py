"""Choose by sampled training wins, then score once on the prior matched seeds."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from finish_ippo.compare import tasks, check
from team_ippo.evaluate import evaluate_level, summarize
from team_ippo.train import digest
from workflow_utils import save_json_new
from .train import BASE, BASE_SHA, START, END, BLOCK, read

SCREEN = ('07', '06_1', '12', '26')
MILESTONES = (2, 4, 6)
TRIALS = 3


def candidates(root):
    summary = read(root/'training_summary.json')
    if summary['status']!='complete' or summary['env_steps']!=END or digest(BASE)!=BASE_SHA:
        raise ValueError('Check completed steps and parent model')
    models = {}
    for block in MILESTONES:
        steps = START + block*BLOCK
        path, = (root/'checkpoints').glob(f'step_{steps:09d}_*.pt')
        if digest(path)!=read(root/f'block_{block:02d}.json')['sha256']:
            raise ValueError('Candidate hash mismatch')
        models[str(steps)] = path
    return models


def run_jobs(pool, jobs):
    futures = {}
    for job in jobs:
        paths,level,count,seed,out = job
        out.mkdir(parents=True,exist_ok=True)
        file = out/(Path(level).stem+'.json')
        if not file.exists():
            futures[pool.submit(evaluate_level,job)] = job
        else:
            check(job)
    for future in as_completed(futures):
        future.result()
        check(futures[future])


def store(file, data):
    if file.exists():
        if data!=read(file):
            raise ValueError(f'Existing result does not match {file}')
    else:
        save_json_new(file,data)


def ranking(rows):
    # Failures have a fixed cost so dying early cannot improve the tie-break.
    return (sum(r['success'] for r in rows), -sum(r['episode_steps'] if r['success'] else 2000 for r in rows))


def select(pool, root, models):
    jobs = [({k:p}, f'forest/levels/forest_{name}.json', TRIALS, 41000+i*TRIALS, root/'screen'/k)
            for i,name in enumerate(SCREEN) for k,p in models.items()]
    run_jobs(pool, jobs)
    records=[r for job in jobs for r in check(job)]
    by_model={k:[r for r in records if r['model']==k] for k in models}
    key=max(models,key=lambda k:ranking(by_model[k]))
    result=dict(selected_steps=int(key), selected_sha256=digest(models[key]), selected=models[key].name,
                scores={k:dict(**summarize(rows), cost=-ranking(rows)[1]) for k,rows in by_model.items()})
    print('Training-map selection', result, flush=True)
    store(root/'selection.json', result)
    return models[key]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    root=args.root
    models=candidates(root)
    parent=BASE.parents[2]/'comparison'
    settings=read(parent/'settings.json')
    if settings['models']['control']!=BASE_SHA:
        raise ValueError('Wrong comparison baseline')
    store(root/'assessment.json',dict(models={k:digest(v) for k,v in models.items()},
        baseline=BASE_SHA, screen=list(SCREEN), count=TRIALS, screen_start=41000, evaluation=settings['seed_start']))
    targets={'refined':None}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        targets['refined']=select(pool,root,models)
        jobs=list(tasks(targets,root/'comparison'))
        old_jobs=list(tasks(settings['models'],parent))
        for group in ('diagnostics','validation'):
            selected=[j for g,j in jobs if g==group]
            original=[j for g,j in old_jobs if g==group]
            run_jobs(pool,selected)
            old=[r for j in original for r in check(j) if r['model']=='control']
            new=[r for j in selected for r in check(j)]
            score=comparison(old,new)
            print(group,score,flush=True)
            store(root/'comparison'/(group+'.json'),score)


def comparison(old,new):
    a={(r['level'],r['seed']):r['success'] for r in old}
    b={(r['level'],r['seed']):r['success'] for r in new}
    if a.keys()!=b.keys() or len(a)!=len(old) or len(b)!=len(new):
        raise ValueError('Unmatched evaluation seeds')
    return dict(baseline=summarize(old), refined=summarize(new),
                gained=sum(b[k]>a[k] for k in a), lost=sum(b[k]<a[k] for k in a))


if __name__=='__main__':
    main()
