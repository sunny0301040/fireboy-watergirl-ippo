"""One additional paired check with unseen policy seeds. Does not update or select weights."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from finish_ippo.compare import tasks, check
from refine_ippo.assess import comparison, run_jobs, store
from team_ippo.train import digest
from .train import BASE, BASE_SHA, read


SEEDS = {'diagnostics':61000, 'validation':62000}
TRIALS = 3


def fresh_jobs(folder):
    info = read(folder/'selection.json')
    target = folder/'checkpoints'/info['selected']
    if digest(BASE)!=BASE_SHA or digest(target)!=info['selected_sha256']:
        raise ValueError('Evaluation models changed')
    models = {'baseline':BASE,'continued':target}
    counters = dict.fromkeys(SEEDS,0)
    for group,(order,level,_,_,out) in tasks(models,folder/'confirmation'):
        i=counters[group]
        counters[group]+=1
        yield group,(order,level,TRIALS,SEEDS[group]+TRIALS*i,out)


def result(jobs):
    rows = [r for j in jobs for r in check(j)]
    return comparison([r for r in rows if r['model']=='baseline'],
                      [r for r in rows if r['model']=='continued'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    out=args.folder/'confirmation'
    out.mkdir(exist_ok=True)
    jobs=list(fresh_jobs(args.folder))
    store(out/'settings.json',dict(baseline=BASE_SHA,continued=read(args.folder/'selection.json')['selected_sha256'],
                                    trials=TRIALS,seeds=SEEDS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in SEEDS:
            subset=[j for g,j in jobs if g==group]
            run_jobs(pool,subset)
            summary=result(subset)
            print(group,summary,flush=True)
            store(out/(group+'.json'),summary)


if __name__=='__main__':
    main()
