"""Continue the matched control arm. Commit a full block before counting its steps."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import traceback

from features import ROLES, egocentric_names
from finish_ippo.doors import FIELDS
from finish_ippo.train import rollout
from finish_ippo.workers import Workers
from team_ippo.train import COLUMNS, PURE_SHA, digest
from workflow_utils import HERE, CsvLog, StopRequest, environment_fingerprint, save_json_new

BASE = HERE/'ippo_levels_run_finish_20261218_1834/results/control/checkpoints/step_001766464_u02301_final.pt'
BASE_SHA = 'a72f8ce83ac3ed143790069276c617729e5f63ab3da780f9c6b77a585cf78316'
START = 1_766_464
LENGTH = 4096
ROLLOUT = 256
ENV_COUNT = 3
BLOCK = LENGTH * ENV_COUNT
RATE = 2e-5
ENTROPY = .01
# Four maps with actual openings. Add four more with joint progress of at least 80%.
PLAN = (('07','12','26'), ('06_1','27','08'), ('07','06_1','27_1'),
        ('12','26','12_1'), ('07','12','06_1'), ('26','12','07'))
END = START + len(PLAN)*BLOCK


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def schedule():
    splits = read(HERE/'level_sets.json')
    levels = [[f'forest/levels/forest_{code}.json' for code in group] for group in PLAN]
    selected = {s for group in levels for s in group}
    if (not selected.issubset(splits['train']) or selected.intersection(splits['validation']+splits['test'])
            or any(len(set(row))!=ENV_COUNT for row in levels)):
        raise ValueError('Invalid training schedule')
    return levels


def load(path, index):
    from ippo_core import IndependentPPO
    if not index and (path!=BASE or digest(path)!=BASE_SHA):
        raise ValueError('Unexpected original checkpoint')
    pair, data = IndependentPPO.load(path, restore_rng=True)
    cfg = data['run_config']
    if (cfg['pure_origin_sha256']!=PURE_SHA or cfg['reward_condition']!='joint_progress_v1'
            or cfg.get('demo_actions') or cfg.get('demonstration_pretraining') or cfg.get('pool_demo_episodes')
            or pair.feature_names!=egocentric_names() or cfg['environment_fingerprint']!=environment_fingerprint()
            or data['steps']!=START+index*BLOCK or data['updates']!=2301+index*(LENGTH//ROLLOUT)
            or (index and cfg.get('refine_origin_sha256')!=BASE_SHA)):
        raise ValueError('Checkpoint does not match the pure control policy or schedule')
    pair.cfg.learning_rate = RATE
    pair.cfg.entropy_coef = ENTROPY
    for optimizer in pair.optimizers.values():
        for group in optimizer.param_groups:
            group['lr'] = RATE
    return pair, data


def run(out):
    import torch
    from train_levels import UPDATE_FIELDS
    torch.set_num_threads(1)
    plan = schedule()
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out/'config.json'
    pair, data = load(BASE, 0)
    prev = data['run_config']
    cfg = {k:prev[k] for k in ('pure_origin_sha256','seed','observation','observation_size',
        'max_steps','action_repeat','reward_condition','environment_fingerprint')}
    cfg.update(trainer='refine_ippo.train', resume=str(BASE), parent_sha256=BASE_SHA,
        refine_origin_sha256=BASE_SHA, arm='control', levels=sorted({s for group in plan for s in group}),
        schedule=plan, envs=ENV_COUNT, rollout=ROLLOUT, block_steps=LENGTH, start_steps=START,
        start_updates=data['updates'], total_steps=END, ppo=asdict(pair.cfg), entropy_coef=ENTROPY,
        stall_steps=400, stall_disabled_at_joint=.8, demo_actions=0, pool_demo_episodes=0,
        training_source={str(p.relative_to(HERE)):digest(p) for p in
            (Path(__file__).resolve(), HERE/'finish_ippo'/'workers.py', HERE/'finish_ippo'/'train.py',
             HERE/'team_ippo'/'reward.py', HERE/'team_ippo'/'games.py')})
    if cfg_path.exists():
        if read(cfg_path)!=cfg:
            raise ValueError('Training configuration changed')
    else:
        save_json_new(cfg_path,cfg)
    stats = dict(status='running', env_steps=START, updates_completed=data['updates'], steps_added=0,
        episodes_completed=0, successful_episodes=0, outcomes=Counter(), level_episodes=Counter(),
        level_successes=Counter(), block_cuts=0, block=0, latest_checkpoint=str(BASE), worker_errors=0)
    begun = time.monotonic()
    games = None
    rows, metrics = [], []

    def summary():
        stats['elapsed_seconds'] = time.monotonic()-begun
        temp = out/'summary.tmp'
        temp.write_text(json.dumps(stats, indent=2, allow_nan=False),encoding='utf8')
        temp.replace(out/'training_summary.json')

    def publish():
        for name, fields, records in [('episodes',(*COLUMNS,*FIELDS,'block'),rows),('updates',UPDATE_FIELDS,metrics)]:
            temp = out/(name+f'.{time.time_ns()}.tmp')
            with CsvLog(temp,fields) as csv:
                for r in records:
                    csv.write(r)
            temp.replace(out/(name+'.csv'))
        summary()

    try:
        with StopRequest() as stop:
            for b, maps in enumerate(plan):
                tag = 'final' if b==len(plan)-1 else 'block'
                step, update = START+(b+1)*BLOCK, data['updates']+(b+1)*(LENGTH//ROLLOUT)
                path = out/'checkpoints'/f'step_{step:09d}_u{update:05d}_{tag}.pt'
                record = out/f'block_{b+1:02d}.json'
                parent = Path(stats['latest_checkpoint'])
                if record.exists():
                    entry = read(record)
                    if digest(path)!=entry['sha256'] or digest(parent)!=entry['parent_sha256']:
                        raise ValueError('Saved block hash mismatch')
                    pair, _ = load(path, b+1)
                else:
                    if (out/'STOP').exists() or stop.requested:
                        stats['status']='stopped'
                        return
                    print('Starting', b+1, maps,flush=True)
                    for attempt in range(3):
                        pending, logs = [], []
                        try:
                            if games is None:
                                games = Workers(cfg,out/'maps')
                            games.start_block(maps,'control',LENGTH,pair.feature_names)
                            for j in range(LENGTH//ROLLOUT):
                                absolute = START+b*BLOCK+j*ROLLOUT*ENV_COUNT
                                def episode(i, offset, row):
                                    pending.append(dict(episode=len(rows)+len(pending)+1,worker=i,
                                        env_steps=absolute+offset,block=b+1,**row))
                                result = pair.update(rollout(pair,games,ROLLOUT,episode))
                                for role in ROLES:
                                    if not all(math.isfinite(v) for v in result[role].values()):
                                        raise FloatingPointError('Invalid update')
                                    logs.append(dict(update=stats['updates_completed']+j+1,role=role,
                                        env_steps=absolute+ROLLOUT*ENV_COUNT,rollout_steps=ROLLOUT*ENV_COUNT,
                                        **result[role]))
                                print('Block',b+1,'step',absolute+ROLLOUT*ENV_COUNT,'/',END,
                                      'block wins',sum(r['success'] for r in pending),flush=True)
                            break
                        except (RuntimeError, EOFError, BrokenPipeError, OSError):
                            stats['worker_errors']+=1
                            print(traceback.format_exc(), flush=True)
                            summary()
                            if games:
                                games.close()
                                games = None
                            if attempt==2:
                                raise
                            pair, _ = load(parent,b)
                    if sum(r['episode_steps'] for r in pending)!=BLOCK:
                        raise ValueError('Incorrect step count')
                    tmp=path.with_suffix(f'.{time.time_ns()}.tmp')
                    pair.save(tmp,steps=step,updates=update,run_config=cfg)
                    tmp.replace(path)
                    entry = dict(episodes=pending,updates=logs,sha256=digest(path),parent_sha256=digest(parent))
                    save_json_new(record,entry)
                rows.extend(entry['episodes'])
                metrics.extend(entry['updates'])
                for row in entry['episodes']:
                    if row['reason']=='block_cut':
                        stats['block_cuts']+=1
                        continue
                    key=Path(row['level']).stem
                    stats['level_episodes'][key]+=1
                    stats['episodes_completed']+=1
                    stats['outcomes'][row['reason']]+=1
                    if row['success']:
                        stats['successful_episodes']+=1
                        stats['level_successes'][key]+=1
                stats.update(env_steps=step, steps_added=step-START, updates_completed=update,
                             block=b+1, latest_checkpoint=str(path.resolve()))
                publish()
                print('Saved',path,stats['successful_episodes'],'wins',flush=True)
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
    run(parser.parse_args().out)
