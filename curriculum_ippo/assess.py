"""Choose by train-split clears, then compare fixed policies on all prior evaluation seeds."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from finish_ippo.compare import check, tasks
from refine_ippo.assess import comparison, run_jobs, store
from team_ippo.evaluate import summarize
from team_ippo.train import digest
from workflow_utils import HERE
from .train import (BASE, BASE_SHA, START, BLOCK, END, MILESTONES, FAMILIAR, PRACTICE,
                    read, schedule)

PARENT = BASE.parents[1]
CONFIRM = {'diagnostics': 61000, 'validation': 62000}
SCREEN = [(c, 2, 71000+2*i) for i,c in enumerate(PRACTICE)] + [
          (c, 3, 72000+3*i) for i,c in enumerate(FAMILIAR)]


def candidates(out):
    cfg = read(out/'config.json')
    stats = read(out/'training_summary.json')
    if (cfg['schedule'] != schedule() or stats['status'] != 'complete'
            or stats['env_steps'] != END or digest(BASE) != BASE_SHA):
        raise ValueError('Unexpected curriculum, parent or training status')
    parent = BASE_SHA
    result = {}
    for i in range(1, len(cfg['schedule'])+1):
        block = read(out/f'block_{i:02d}.json')
        steps = START+i*BLOCK
        file, = (out/'checkpoints').glob(f'step_{steps:09d}_*.pt')
        if block['parent_sha256'] != parent or digest(file) != block['sha256']:
            raise ValueError('Invalid checkpoint chain')
        parent = block['sha256']
        if i in MILESTONES:
            result[str(steps)] = file
    return result


def train_level(code):
    f = f'forest/levels/forest_{code}.json'
    split = read(HERE/'level_sets.json')
    if f not in split['train'] or f in split['heldout']:
        raise ValueError('Only training levels allowed')
    return f


def screen_jobs(paths, out):
    for code, count, seed in SCREEN:
        for key, file in paths.items():
            yield {key:file}, train_level(code), count, seed, out/'screen'/key


def scores(rows):
    passed = Counter(r['level'] for r in rows if r['success'])
    practice = [r for r in rows if Path(r['level']).stem[7:] in PRACTICE]
    return dict(wins_by_level=dict(passed), cleared_levels=len(passed),
                all=summarize(rows), practice=summarize(practice),
                cost=sum(r['episode_steps'] if r['success'] else 2000 for r in rows))


def rank(s):
    return (s['cleared_levels'], s['all']['wins'], s['practice']['wins'],
            -s['all']['deaths'], -s['cost'])


def select(pool, paths, out):
    jobs = list(screen_jobs(paths, out))
    run_jobs(pool, jobs)
    results = {k:scores([r for j in jobs if k in j[0] for r in check(j)]) for k in paths}
    best = max(paths, key=lambda k:rank(results[k]))
    data = dict(selected_steps=int(best), selected=paths[best].name,
                selected_sha256=digest(paths[best]), scores=results)
    store(out/'selection.json', data)
    print('Selected', best, {k:rank(v) for k,v in results.items()}, flush=True)
    return paths[best]


def batches(root, paths, group, prior=False):
    initial = [j for g,j in tasks(paths, root/'comparison') if g == group]
    labels = {'baseline':None, **paths} if prior else paths
    confirm = [(labels, j[1], 3, CONFIRM[group]+3*i, root/'confirmation')
               for i,j in enumerate(initial)]
    return initial+confirm


def prior_rows(group):
    cfg = read(PARENT/'confirmation/settings.json')
    if (cfg['continued'] != BASE_SHA or cfg['trials'] != 3 or cfg['seeds'] != CONFIRM
            or read(PARENT/'selection.json')['selected_sha256'] != BASE_SHA):
        raise ValueError('Reference mismatch')
    jobs = batches(PARENT, {'continued':BASE}, group, prior=True)
    rows = [r for j in jobs for r in check(j) if r['model']=='continued']
    if len(rows)!=48:
        raise ValueError('Incomplete reference')
    return rows


def report(out, group, old, new):
    result = comparison(old,new)
    result['per_level'] = {
        Path(level).stem:comparison([r for r in old if r['level']==level],
                                    [r for r in new if r['level']==level])
        for level in sorted({r['level'] for r in old})}
    store(out/(group+'.json'), result)
    print(group, result['baseline'], result['refined'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    out = args.out
    paths = candidates(out)
    store(out/'assessment.json', dict(models={k:digest(p) for k,p in paths.items()},
          parent=BASE_SHA, screen=[list(v) for v in SCREEN], code=digest(Path(__file__)),
          max_steps=2000, action_repeat=8, stall_steps=0, scoring='joint_progress_v1'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        best = select(pool, paths, out)
        for group in ('diagnostics','validation'):
            old = prior_rows(group)
            jobs = batches(out, {'continued':best}, group)
            run_jobs(pool, jobs)
            report(out, group, old, [r for j in jobs for r in check(j)])
        extra = [({'parent':BASE,'continued':best}, train_level(c), 3, 73000+3*i, out/'extra')
                 for i,c in enumerate(('12_1','27'))]
        run_jobs(pool, extra)
        both = [r for j in extra for r in check(j)]
        report(out,'extra', [r for r in both if r['model']=='parent'],
               [r for r in both if r['model']=='continued'])


if __name__ == '__main__':
    main()
