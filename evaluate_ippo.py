"""Evaluate Random and optionally a frozen IPPO pair under the same horizon."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch

from features import REWARD_CONDITIONS, REWARD_V1, REWARD_V2, ROLES
from ippo_core import IndependentPPO
from workflow_utils import (ASSIST_FIELDS, EpisodeRewards, EPISODE_PROGRESS_FIELDS, POOL_CROSSING_OUTCOMES, CsvLog,
    environment_fingerprint, episode_progress, game_environment, new_directory, pool_crossing_flags,
    load_explored_starts, reset_episode, save_json_new)

WATER_CROSSING_POLICY_LIMIT = 160


def wilson(successes,count):
    if not count:return None
    z=1.959963984540054;p=successes/count;den=1+z*z/count
    center=(p+z*z/(2*count))/den
    half=z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/den
    return [0. if successes==0 else max(0.,center-half),1. if successes==count else min(1.,center+half)]


def aggregate(rows):
    n=len(rows);successes=sum(r['success'] for r in rows);complete=[r['physics_seconds'] for r in rows if r['success']]
    average=lambda key:float(np.mean([r[key] for r in rows])) if rows else None
    milestone_counts={role:sum(row[f'{role}_first_milestone'] for row in rows) for role in ROLES}
    milestone_counts['both']=sum(all(row[f'{role}_first_milestone'] for role in ROLES) for row in rows)
    crossing_stats={}
    for event,flag in POOL_CROSSING_OUTCOMES.items():
        count=sum(row.get(flag,0) for row in rows)
        crossing_stats[f'{event}_count']=count
        crossing_stats[f'{event}_rate']=count/n if n else None
    attempts = sum(row['assist_attempts'] for row in rows)
    events = sum(row['assist_count'] for row in rows)
    return {'average_episode_steps': average('episode_steps'), 'assist_attempts': attempts, 'assist_count': events,
        'assist_success_rate': events / attempts if attempts else None,
        'assisted_episode_rate': sum(row['assist_count'] > 0 for row in rows)/n if n else None,
        'missing_assist_frames': sum(row['missing_assist_frames'] for row in rows),
        'average_agent_returns': {r: average(r+'_return') for r in ROLES},
        'episodes':n,'successes':successes,'success_rate':successes/n if n else None,
        'success_rate_wilson_95':wilson(successes,n),'average_team_return':average('team_return'),
        'average_gems':average('gems_collected'),'average_switches_activated':average('switches_activated'),
        'average_episode_physics_seconds':average('physics_seconds'),
        'average_successful_completion_seconds':float(np.mean(complete)) if complete else None,
        'truncation_rate':average('truncated'),
        'average_progress_px':{role:average(f'{role}_progress_px') for role in ROLES},
        'maximum_progress_px':{role:max((row[f'{role}_progress_px'] for row in rows),default=None) for role in ROLES},
        'first_milestone_counts':milestone_counts,
        'first_milestone_rates':{role:count/n if n else None for role,count in milestone_counts.items()},
        **crossing_stats}


def plot_comparison(folder,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(results);fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,key,title in zip(axes,('success_rate','average_team_return','average_gems'),('Success rate','Mean episode return','Mean gems')):
        values=[results[n][key] for n in names];ax.bar(names,values,color=['#8a9aaf','#327da8'][:len(names)])
        ax.set_title(title);ax.grid(axis='y',alpha=.25)
    lo=[max(0.,results[n]['success_rate']-results[n]['success_rate_wilson_95'][0]) for n in names]
    hi=[max(0.,results[n]['success_rate_wilson_95'][1]-results[n]['success_rate']) for n in names]
    axes[0].errorbar(range(len(names)),[results[n]['success_rate'] for n in names],yerr=[lo,hi],fmt='none',ecolor='black',capsize=4)
    axes[0].set_ylim(0,1.05);fig.savefig(folder/'comparison.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--episodes',type=int,default=20)
    parser.add_argument('--max-steps',type=int,default=1200)
    parser.add_argument('--action-repeat',type=int,default=8)
    parser.add_argument('--seed',type=int,default=12026)
    parser.add_argument('--stochastic',action='store_true',help='Sample learned policies; default uses argmax.')
    parser.add_argument('--reward-condition',choices=REWARD_CONDITIONS,
        help='Defaults to the checkpoint reward, or the progress reward when evaluating only Random.')
    starts=parser.add_mutually_exclusive_group()
    starts.add_argument('--start-near-water',action='store_true',
        help='Evaluate both policies in the short water-pool practice episode.')
    starts.add_argument('--start-on-stairs',action='store_true',
        help='Evaluate both policies from the right-hand stairs after both pool crossings (at most 400 steps).')
    starts.add_argument('--explore-archive',type=Path,
        help='Evaluate from a go_explore.py archive\'s selected starts, episode i using start i mod count (at most 400 steps).')
    crossing_checks=parser.add_mutually_exclusive_group()
    crossing_checks.add_argument('--water-crossing-check',action='store_true',
        help='Stop each trial at the first safe pool landing or after 160 policy steps.')
    crossing_checks.add_argument('--both-crossing-check',action='store_true',
        help='Stop each trial once both roles have crossed their pools or after 160 policy steps.')
    parser.add_argument('--headless',action='store_true',help='Open forest_01 automatically in Chrome without a window.')
    parser.add_argument('--close-on-error',action='store_true')
    args=parser.parse_args()
    if args.episodes<1 or args.max_steps<1:parser.error('Positive episode/horizon counts required.')
    if (args.start_on_stairs or args.explore_archive) and (args.water_crossing_check or args.both_crossing_check or args.action_repeat!=8):
        parser.error('Stair and explored starts already include both crossings and require --action-repeat 8.')
    explored_starts=load_explored_starts(args.explore_archive) if args.explore_archive else []
    evaluation_scope='full_episode'
    crossing_target=None
    if args.water_crossing_check:
        evaluation_scope='water_crossing'
        crossing_target=('fireboy_water_crossed','safe_water_crossing')
    elif args.both_crossing_check:
        evaluation_scope='both_pool_crossings'
        crossing_target=('both_pools_crossed','both_pools_crossed')
    torch.set_num_threads(1);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed%(2**32))
    out=new_directory('ippo_evaluation');path=out/'evaluation_summary.json';written=False
    summary={'schema_version':'firewater.evaluation.v1','status':'starting','conditions':{},
        'config':json.loads(json.dumps(vars(args),default=str)),'environment_fingerprint':environment_fingerprint(),
        'learned_action_selection':'sample' if args.stochastic else 'argmax',
        'cooperation_note':'Switch activation is measured; causal cooperation is not measured by this evaluation.',
        'start_mode':('near_water' if args.start_near_water else 'stairs' if args.start_on_stairs else
            'explored' if explored_starts else 'normal'),
        'evaluation_scope':evaluation_scope,
        'policy_step_limit':WATER_CROSSING_POLICY_LIMIT if crossing_target else None,
        'episode_in_progress':None}
    def save():
        nonlocal written
        if not written:save_json_new(path,summary);written=True
    def on_error(error,diag):
        summary.update(status='error',error=str(error),traceback=traceback.format_exc(),failure_state=diag);save();print('Report:',path.resolve(),flush=True)
    fields=('condition','episode','seed','team_return','success','truncated','episode_steps','gems_collected',
        'switches_activated','physics_seconds',*EPISODE_PROGRESS_FIELDS,*ASSIST_FIELDS,'start_mode','evaluation_cutoff')
    try:
        pair=None
        reward_condition=args.reward_condition or REWARD_V2
        if args.checkpoint:
            pair,data=IndependentPPO.load(args.checkpoint)
            for model in pair.models.values():model.eval()
            checkpoint_reward=data['run_config'].get('reward_condition') or REWARD_V1
            reward_condition=args.reward_condition or checkpoint_reward
            summary['checkpoint_reward_condition']=checkpoint_reward
            summary['checkpoint_steps']=data['steps']
            summary['checkpoint_policy_seed']=data['run_config'].get('policy_seed_origin',data['run_config'].get('seed'))
            summary['training_max_steps']=data['run_config']['max_steps']
            summary['environment_matches_checkpoint']=data['run_config'].get('environment_fingerprint')==summary['environment_fingerprint']
        if reward_condition not in REWARD_CONDITIONS:
            raise ValueError(f'Unsupported evaluation reward condition: {reward_condition}.')
        summary['reward_condition']=reward_condition
        summary['config']['reward_condition']=reward_condition
        with CsvLog(out/'episodes.csv',fields) as log:
            with game_environment(max_steps=args.max_steps,action_repeat=args.action_repeat,on_error=on_error,
                close_on_error=args.close_on_error,headless=args.headless,reward_condition=reward_condition) as env:
                if pair and pair.feature_names!=env.encoder.names:raise ValueError('Checkpoint observation schema differs.')
                modes=['random']+(['ippo'] if pair else [])
                summary['status']='running'
                for mode in modes:
                    rows=[]
                    for episode in range(args.episodes):
                        ledger=EpisodeRewards()
                        seed=args.seed+episode;torch.manual_seed(seed)
                        obs,start_mode=reset_episode(env,seed=seed,start_near_water=args.start_near_water,
                            start_on_stairs=args.start_on_stairs,
                            start_actions=explored_starts[episode%len(explored_starts)] if explored_starts else None)
                        team_return=0.;cutoff=None
                        while True:
                            actions=env.action_space.sample() if mode=='random' else pair.act(obs,deterministic=not args.stochastic)[0]
                            obs,reward,terminated,truncated,info=env.step(actions);team_return+=reward;ledger.add(info)
                            start_mode=info.get('start_mode',start_mode)
                            summary['start_mode']=start_mode
                            crossings=pool_crossing_flags(info)
                            summary['episode_in_progress']={'condition':mode,'episode':episode,'steps':info['episode_steps'],
                                'team_return':team_return,'progress_px':info['progress_px'].copy(),
                                'milestone_roles':list(info['milestone_roles']),
                                'start_mode':start_mode,**crossings}
                            if crossing_target:
                                target_flag,completion_label=crossing_target
                                if crossings[target_flag]:
                                    cutoff=completion_label
                                elif not (terminated or truncated) and info['episode_steps']>=WATER_CROSSING_POLICY_LIMIT:
                                    cutoff='policy_step_limit'
                            if terminated or truncated or cutoff:break
                        row={'condition':mode,'episode':episode,'seed':seed,'team_return':team_return,
                            'success':int(terminated and info['success'] is True),'truncated':int(truncated),
                            'episode_steps':info['episode_steps'],'gems_collected':info['gems_collected'],
                            'switches_activated':len(env.rewards.activated),'physics_seconds':info['episode_physics_seconds'],
                            **episode_progress(info),**ledger.row(info,cutoff),'start_mode':start_mode,'evaluation_cutoff':cutoff}
                        rows.append(row);log.write(row);summary['conditions'][mode]=aggregate(rows)
                        summary['episode_in_progress']=None
                        print(f"{mode} {episode+1}/{args.episodes}: success={row['success']}, return={team_return:.3f}, gems={row['gems_collected']}, water_crossed={row['fireboy_water_crossed']}, lava_crossed={row['watergirl_lava_crossed']}, both_crossed={row['both_pools_crossed']}",flush=True)
                summary['status']='complete'
    except KeyboardInterrupt:summary['status']='interrupted'
    except Exception as error:
        if not written:on_error(error,None)
    finally:
        if summary['conditions']:
            try:plot_comparison(out,summary['conditions'])
            except Exception as error:summary['plot_error']=str(error)
        save();print('Summary:',path.resolve(),flush=True)
    return 0 if summary['status']=='complete' else 1


if __name__=='__main__':raise SystemExit(main())
