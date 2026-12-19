"""Continue a pure checkpoint on a broad or mixed training curriculum."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
import math
import random
import time
import traceback

from features import ROLES, egocentric_names
from finish_ippo.doors import FIELDS
from finish_ippo.train import rollout
from refine_ippo.train import read
from team_ippo.train import COLUMNS, PURE_SHA, digest
from workflow_utils import HERE, CsvLog, StopRequest, environment_fingerprint, save_json_new
from .mirror import MirrorWorkers


BASE = HERE/'ippo_levels_run_refine_20261219_0452/checkpoints/step_001791040_u02333_block.pt'
BASE_SHA = '09b0d3f796908c6eaa72b463f4a91b8eb7007edfe75ca8c058db47357e79c8a1'
START, UPDATES = 1_791_040, 2333
ENVS, LENGTH, ROLLOUT = 3, 2048, 256
BLOCK, N = ENVS*LENGTH, LENGTH//ROLLOUT
RESERVE = ('04','04_1','16','18','20','bonus_3')
FAMILIAR = ('06_1','07','12','26')
# Additional exposure to switches, moving platforms and liquid crossings.
PRACTICE = ('01','02','03','06','08','10','11','15','19','22','23','27','28','30','31','32')
MILESTONES = (6,12,18)
END = START + BLOCK*MILESTONES[-1]
MIXED = (('07','12','22'), ('27','07','26'), ('06_1','08','12'),
         ('26','07','31'), ('12','11','06_1'), ('22','26','07'))


def schedule(mixed=False):
    split = read(HERE/'level_sets.json')
    train = {Path(p).stem.removeprefix('forest_'):p for p in split['train']}
    if mixed:
        selected={train[c] for group in MIXED for c in group}
        if (selected.intersection(split['validation']+split['test'])
                or any(c in RESERVE for row in MIXED for c in row)):
            raise ValueError('Unexpected level in the mixed schedule')
        return [dict(levels=[train[c] for c in codes],mirror=None) for codes in MIXED]
    remaining = sorted(set(train).difference(RESERVE, FAMILIAR))
    rng = random.Random(2029)
    rng.shuffle(remaining)
    pool = remaining + list(PRACTICE)
    # One group of three per block. In each third, include four familiar levels.
    for _ in range(500):
        rng.shuffle(pool)
        plan = []
        for phase in range(3):
            group = pool[14*phase:14*(phase+1)] + list(FAMILIAR)
            rng.shuffle(group)
            plan.extend([group[i:i+3] for i in range(0,len(group),3)])
        if all(len(set(block))==3 for block in plan):
            break
    else:
        raise ValueError('Cannot assign levels')
    codes = {code for block in plan for code in block}
    if (len(plan)!=18 or len(codes)!=30 or codes!=set(train)-set(RESERVE)
            or set(train.values()).intersection(split['validation']+split['test'])):
        raise ValueError('Unexpected training split')
    # Each repeated map gets at least one ordinary presentation.
    presentations = Counter()
    result = []
    for block in plan:
        mirror = min(range(3), key=lambda i:(presentations[block[i]], rng.random()))
        presentations[block[mirror]] += 1
        result.append(dict(levels=[train[c] for c in block], mirror=mirror))
    return result


def restore(file, b, required_hash):
    from ippo_core import IndependentPPO
    if digest(file)!=required_hash:
        raise ValueError('Unexpected checkpoint digest')
    pair, data = IndependentPPO.load(file,restore_rng=True)
    old = data['run_config']
    if (data['steps']!=START+b*BLOCK or data['updates']!=UPDATES+b*N or
        old.get('pure_origin_sha256')!=PURE_SHA or old.get('demo_actions') or old.get('pool_demo_episodes')
        or old.get('demonstration_pretraining') or old['reward_condition']!='joint_progress_v1'
        or pair.feature_names!=egocentric_names() or old['environment_fingerprint']!=environment_fingerprint()
        or (b and old.get('parent_sha256')!=BASE_SHA)):
        raise ValueError('Unexpected pure IPPO parent, observation layout or optimizer step')
    return pair,data


def train_block(pair, games, item, b, completed, target):
    games.start_maps(item['levels'],item['mirror'],LENGTH,pair.feature_names)
    pending, logs = [], []
    for j in range(N):
        absolute = START+b*BLOCK+j*ROLLOUT*ENVS
        def episode(i,offset,row):
            pending.append(dict(episode=completed+len(pending)+1,worker=i,env_steps=absolute+offset,
                                block=b+1,mirrored=int(i==item['mirror']),**row))
        result = pair.update(rollout(pair,games,ROLLOUT,episode))
        for role in ROLES:
            if not all(math.isfinite(v) for v in result[role].values()):
                raise FloatingPointError('Invalid PPO metrics')
            logs.append(dict(update=UPDATES+b*N+j+1,role=role,env_steps=absolute+ENVS*ROLLOUT,
                             rollout_steps=ENVS*ROLLOUT,**result[role]))
        print('Block',b+1,'step',absolute+ENVS*ROLLOUT,'/',target,'wins in block',
              sum(r['success'] for r in pending),flush=True)
    for i,level in enumerate(item['levels']):
        rows = [r for r in pending if r['worker']==i]
        if sum(r['episode_steps'] for r in rows)!=LENGTH or any(r['level']!=level for r in rows):
            raise ValueError('Invalid map or environment budget')
    return pending,logs


def run(out, mixed=False):
    import torch
    from train_levels import UPDATE_FIELDS
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    plan = schedule(mixed)
    target = START+len(plan)*BLOCK
    pair,data = restore(BASE,0,BASE_SHA)
    old = data['run_config']
    cfg = {k:old[k] for k in ('seed','pure_origin_sha256','reward_condition','observation','observation_size',
           'environment_fingerprint','action_repeat','max_steps','entropy_coef','ppo')}
    sources = [Path(__file__).resolve(), HERE/'transfer_ippo/mirror.py',HERE/'team_ippo/reward.py',
               HERE/'team_ippo/games.py',HERE/'finish_ippo/workers.py',HERE/'finish_ippo/train.py',HERE/'ippo_core.py']
    cfg.update(trainer='transfer_ippo.train',resume=str(BASE),parent_sha256=BASE_SHA,
         start_steps=START,start_updates=UPDATES,total_steps=target,envs=ENVS,block_steps=LENGTH,
         levels=sorted({p for row in plan for p in row['levels']}),schedule=plan,rollout=ROLLOUT,
         stall_steps=400,stall_disabled_at_joint=.8,pool_demo_episodes=0,demo_actions=0,
         training_source={p.relative_to(HERE).as_posix():digest(p) for p in sources})
    if not (out/'config.json').exists():
        save_json_new(out/'config.json',cfg)
    elif cfg!=read(out/'config.json'):
        raise ValueError('Config does not match interrupted run')
    stats = dict(status='running',block=0,env_steps=START,steps_added=0,updates_completed=UPDATES,
        episodes_completed=0,successful_episodes=0,worker_errors=0,block_cuts=0,
        level_episodes=Counter(),level_successes=Counter(),outcomes=Counter(),latest_checkpoint=str(BASE))
    games = None
    parent = BASE_SHA
    begun = time.monotonic()
    rows,metrics=[],[]

    def summary():
        stats['elapsed_seconds']=time.monotonic()-begun
        tmp=out/'summary.tmp'
        tmp.write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf-8')
        tmp.replace(out/'training_summary.json')

    def publish():
        for name,fields,items in [('episodes',(*COLUMNS,*FIELDS,'block','mirrored'),rows),('updates',UPDATE_FIELDS,metrics)]:
            tmp=out/f'{name}.{time.time_ns()}.tmp'
            with CsvLog(tmp,fields) as stream:
                for row in items:
                    stream.write(row)
            tmp.replace(out/(name+'.csv'))
        summary()

    try:
        summary()
        with StopRequest() as stop:
            for b,item in enumerate(plan):
                t,u=START+BLOCK*(b+1),UPDATES+N*(b+1)
                tag='final' if t==target else 'block'
                file=out/'checkpoints'/f'step_{t:09d}_u{u:05d}_{tag}.pt'
                record=out/f'block_{b+1:02d}.json'
                if record.exists():
                    entry=read(record)
                    if entry['parent_sha256']!=parent:
                        raise ValueError('Invalid parent chain')
                    pair,_=restore(file,b+1,entry['sha256'])
                else:
                    if stop.requested or (out/'STOP').exists():
                        stats['status']='stopped'
                        return
                    print('Starting',b+1,item,flush=True)
                    for attempt in range(3):
                        try:
                            if games is None:
                                games=MirrorWorkers(cfg,out/'maps')
                            pending,logs=train_block(pair,games,item,b,len(rows),target)
                            break
                        except (RuntimeError,EOFError,BrokenPipeError,OSError):
                            stats['worker_errors']+=1
                            print(traceback.format_exc(),flush=True)
                            if games:
                                games.close()
                                games=None
                            if attempt==2:
                                raise
                            pair,_=restore(Path(stats['latest_checkpoint']),b,parent)
                    tmp=file.with_suffix(f'.{time.time_ns()}.tmp')
                    pair.save(tmp,steps=t,updates=u,run_config=cfg)
                    tmp.replace(file)
                    entry=dict(episodes=pending,updates=logs,sha256=digest(file),parent_sha256=parent)
                    save_json_new(record,entry)
                parent=entry['sha256']
                rows.extend(entry['episodes'])
                metrics.extend(entry['updates'])
                for r in entry['episodes']:
                    if r['reason']=='block_cut':
                        stats['block_cuts']+=1
                        continue
                    key=Path(r['level']).stem
                    stats['episodes_completed']+=1
                    stats['level_episodes'][key]+=1
                    stats['outcomes'][r['reason']]+=1
                    if r['success']:
                        stats['successful_episodes']+=1
                        stats['level_successes'][key]+=1
                stats.update(env_steps=t,steps_added=t-START,updates_completed=u,block=b+1,latest_checkpoint=str(file.resolve()))
                publish()
                print('Saved',file,stats['successful_episodes'],'wins',flush=True)
            stats['status']='complete'
    except BaseException:
        stats.update(status='error',error=traceback.format_exc())
        raise
    finally:
        summary()
        if games:
            games.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--mixed',action='store_true')
    args=parser.parse_args()
    run(args.out,args.mixed)
