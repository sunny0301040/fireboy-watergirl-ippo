"""Select on training maps only. Evaluate one selected snapshot using the previous trials' seeds."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from finish_ippo.compare import tasks, check
from refine_ippo.assess import run_jobs, store, comparison
from team_ippo.evaluate import summarize
from team_ippo.train import digest
from workflow_utils import HERE
from .train import BASE, BASE_SHA, START, BLOCK, FAMILIAR, RESERVE, MILESTONES, read, schedule


def candidates(out):
    s=read(out/'training_summary.json')
    plan=read(out/'config.json')['schedule']
    mixed=plan==schedule(True)
    if not mixed and plan!=schedule():
        raise ValueError('Unknown curriculum')
    if s['status']!='complete' or s['env_steps']!=START+len(plan)*BLOCK or digest(BASE)!=BASE_SHA:
        raise ValueError('Check continuation state')
    result={}
    for b in ((2,4,6) if mixed else MILESTONES):
        steps=START+b*BLOCK
        file,=(out/'checkpoints').glob(f'step_{steps:09d}_*.pt')
        if digest(file)!=read(out/f'block_{b:02d}.json')['sha256']:
            raise ValueError('Invalid checkpoint')
        result[str(steps)]=file
    return result


def screen_jobs(out, paths):
    levels=read(HERE/'level_sets.json')['train']
    for codes,n,start in ((RESERVE,2,51000),(FAMILIAR,3,52000)):
        for i,code in enumerate(codes):
            file=f'forest/levels/forest_{code}.json'
            if file not in levels:
                raise ValueError('Only training levels can be used for selection')
            for k,p in paths.items():
                yield ({k:p},file,n,start+i*n,out/'screen'/k)


def score(records):
    reserve=[r for r in records if Path(r['level']).stem.removeprefix('forest_') in RESERVE]
    if len(reserve)!=12 or len(records)!=24:
        raise ValueError('Incomplete selection trials')
    return dict(reserve=summarize(reserve),all=summarize(records))


def rank(m):
    # Give highest priority to first wins outside this continuation's curriculum.
    return (m['reserve']['wins'],m['all']['wins'],-m['reserve']['deaths'],m['reserve']['mean_joint_progress'])


def select(out,paths):
    rows=[r for j in screen_jobs(out,paths) for r in check(j)]
    summary={tag:score([r for r in rows if r['model']==tag]) for tag in paths}
    key=max(paths,key=lambda k:rank(summary[k]))
    return dict(selected_steps=int(key),selected=paths[key].name,selected_sha256=digest(paths[key]),scores=summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    out=args.out
    models=candidates(out)
    parent=BASE.parent.parent
    if read(parent/'selection.json')['selected_sha256']!=BASE_SHA:
        raise ValueError('Baseline mismatch')
    store(out/'assessment.json',dict(models={k:digest(p) for k,p in models.items()},baseline=BASE_SHA,
         reserve=list(RESERVE),familiar=list(FAMILIAR),reserve_seed=51000,familiar_seed=52000))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        run_jobs(pool,list(screen_jobs(out,models)))
        result=select(out,models)
        store(out/'selection.json',result)
        print('Selected',result,flush=True)
        picked={'continued':out/'checkpoints'/result['selected']}
        original=list(tasks({'refined':BASE},parent/'comparison'))
        current=list(tasks(picked,out/'comparison'))
        for group in ('validation','diagnostics'):
            jobs=[j for g,j in current if g==group]
            run_jobs(pool,jobs)
            new=[r for j in jobs for r in check(j)]
            old=[r for g,j in original if g==group for r in check(j)]
            pair=comparison(old,new)
            print(group,pair,flush=True)
            store(out/'comparison'/(group+'.json'),pair)


if __name__=='__main__':
    main()
