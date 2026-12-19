"""Train two independent PPO agents on one synchronized FirewaterEnv."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import random
import time
import traceback

import numpy as np
import torch

from features import OBSERVATIONS, REWARD_CONDITIONS, REWARD_V1, REWARD_V2, REWARD_V3, REWARD_V4, REWARD_V6, REWARD_V8, REWARD_V9, REWARD_V10
from ippo_core import IndependentPPO,PPOConfig,ROLES,Rollout
from workflow_utils import (EPISODE_PROGRESS_FIELDS, POOL_CROSSING_OUTCOMES, CsvLog, StopRequest,
    environment_fingerprint, episode_progress, game_environment, new_directory, pool_crossing_flags,
    load_explored_starts, reset_episode, save_json_new, switch_level)
SET_NAMES=('train','validation','test','heldout')  # list names in level_sets.json; heldout = validation + test

EPISODE_FIELDS=('episode','env_steps','episode_steps','team_return','terminated','truncated','success',
    'gems_collected','switches_activated','physics_seconds','wall_seconds',*EPISODE_PROGRESS_FIELDS,'start_mode','level')
UPDATE_FIELDS=('update','env_steps','rollout_steps','role','policy_loss','value_loss','entropy','approx_kl',
    'clip_fraction','grad_norm','minibatches','early_stop','actor_parameter_change','critic_parameter_change')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--total-steps',type=int,default=2048)
    parser.add_argument('--rollout',type=int,default=512)
    parser.add_argument('--max-steps',type=int,default=2000)
    parser.add_argument('--action-repeat',type=int,default=8)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    parser.add_argument('--checkpoint-every',type=int,default=5,help='Save every N paired PPO updates, plus initial and final.')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--init-weights-from',type=Path,
        help='Initialize both models from a checkpoint with fresh optimizers and step counters.')
    parser.add_argument('--pool-demo-episodes',type=int,default=0,
        help='Pretrain the selected role on this many successful native-game demonstrations, then run PPO.')
    parser.add_argument('--pool-demo-role',choices=ROLES,default='fireboy',
        help='Role to pretrain with pool demonstrations (default: Fireboy).')
    parser.add_argument('--reward-condition',choices=REWARD_CONDITIONS,
        help='Defaults to the checkpoint reward when resuming, or the progress reward for fresh training.')
    parser.add_argument('--pool-practice-steps',type=int,
        help='Start near the pool until this cumulative step, then switch at the next episode. Defaults to the checkpoint setting or zero.')
    parser.add_argument('--stair-start-prob',type=float,
        help='Chance that an episode starts on the right-hand stairs after both pool crossings (at most 400 steps). Defaults to the checkpoint setting or zero.')
    parser.add_argument('--explore-archive',type=Path,nargs='+',
        help='go_explore.py archive.json or starts files whose selected starts are replayed for explored-start episodes.')
    parser.add_argument('--explore-start-prob',type=float,default=0.,
        help='Chance that an episode starts from a uniformly chosen explored start (at most 400 steps).')
    parser.add_argument('--lift-demos',type=Path,nargs='+',
        help='lift_demo.py demo.json files: clone both roles on them before PPO, and add their lever/lift practice starts to the explored starts.')
    parser.add_argument('--goo-demos',type=Path,nargs='+',
        help='With --lift-demos or --preserve-init: a goo_demonstrations.py or goo_takeover.py file whose green-goo jumps are cloned.')
    parser.add_argument('--preserve-init',action='store_true',
        help='Clone only --goo-demos and keep the --init-weights-from policy elsewhere, before and during PPO. '
             'Needs a lift_demonstrations.py starts file in --explore-archive.')
    parser.add_argument('--anchor-coef',type=float,default=.5,
        help='--preserve-init only: weight of the goo-cloning and policy-keeping loss in each PPO minibatch (default 0.5).')
    parser.add_argument('--death-penalty',type=float,
        help='Shaped rewards only: penalty when an episode ends without success (default 2).')
    parser.add_argument('--start-curriculum',action='store_true',
        help='With a lift_demonstrations.py starts file: begin with the starts nearest the end of their demonstration and '
             'unlock earlier ones linearly until 75%% of --total-steps.')
    parser.add_argument('--novelty-beta',type=float,
        help='V6 only: novelty bonus per visit, beta/sqrt(visits) (default 0.05).')
    parser.add_argument('--observation',choices=OBSERVATIONS,default='forest01',
        help='forest01: the 108-value forest_01 layout; ego: the level-independent egocentric layout (needed for --levels).')
    parser.add_argument('--levels',nargs='+',
        help='Game level files to train on, or train, validation, test or heldout (validation+test) for the lists in level_sets.json. Each episode plays one of them.')
    parser.add_argument('--level-switch-every',type=int,default=3,
        help='With --levels: draw a new level (uniformly) every N episodes; switching reloads the game (about 5 s).')
    parser.add_argument('--headless',action='store_true',help='Open forest_01 automatically in Chrome without a window.')
    parser.add_argument('--close-on-error',action='store_true')
    args=parser.parse_args()
    if args.total_steps<2 or args.rollout<2 or args.max_steps<2 or args.checkpoint_every<1:parser.error('Step counts/rollout must be >=2; checkpoint interval >=1.')
    if args.pool_demo_episodes<0:parser.error('--pool-demo-episodes must be nonnegative.')
    if args.resume and (args.init_weights_from or args.pool_demo_episodes):
        parser.error('Use a fresh run with --init-weights-from for demonstration pretraining.')
    if args.pool_demo_episodes and (args.action_repeat!=8 or args.max_steps<36):
        parser.error('Pool demonstrations require --action-repeat 8 and --max-steps of at least 36.')
    if args.pool_practice_steps is not None:
        if args.pool_practice_steps<0:parser.error('--pool-practice-steps must be nonnegative.')
        if not args.resume and args.pool_practice_steps>=args.total_steps:
            parser.error('Fresh training requires --pool-practice-steps below --total-steps.')
    if args.stair_start_prob is not None:
        if not 0<=args.stair_start_prob<=1:parser.error('--stair-start-prob must be between 0 and 1.')
        if args.stair_start_prob and args.action_repeat!=8:parser.error('Stair starts require --action-repeat 8.')
    if not 0<=args.explore_start_prob<=1 or (args.stair_start_prob or 0)+args.explore_start_prob>1:
        parser.error('--explore-start-prob must be between 0 and 1, and at most 1 together with --stair-start-prob.')
    if args.explore_start_prob and (not (args.explore_archive or args.lift_demos) or args.action_repeat!=8):
        parser.error('Explored starts require --explore-archive or --lift-demos, and --action-repeat 8.')
    if args.lift_demos and (args.resume or args.pool_demo_episodes or args.action_repeat!=8):
        parser.error('Lift demonstrations need a fresh run without pool demonstrations and --action-repeat 8.')
    if args.goo_demos and not (args.lift_demos or args.preserve_init):parser.error('--goo-demos needs --lift-demos or --preserve-init.')
    if args.preserve_init and (not (args.init_weights_from and args.goo_demos and args.explore_archive) or args.lift_demos or args.pool_demo_episodes or args.action_repeat!=8):
        parser.error('--preserve-init needs --init-weights-from, --goo-demos, --explore-archive and --action-repeat 8, without --lift-demos or pool demonstrations.')
    if args.anchor_coef<0:parser.error('--anchor-coef must be nonnegative.')
    if args.levels:
        sets=json.loads((Path(__file__).resolve().parent/'level_sets.json').read_text(encoding='utf-8'))
        args.levels=[f for name in args.levels for f in (sets[name] if name in SET_NAMES else [name])]
        if args.reward_condition is None:args.reward_condition=REWARD_V8
        if args.observation!='ego':parser.error('--levels needs --observation ego.')
        if not args.headless:parser.error('--levels needs --headless.')
        if args.reward_condition not in (REWARD_V1,REWARD_V8,REWARD_V9,REWARD_V10):parser.error('--levels needs --reward-condition '+REWARD_V8+', '+REWARD_V9+' or '+REWARD_V10+' (or the plain task reward).')
        if args.pool_demo_episodes or args.stair_start_prob or args.explore_start_prob or args.lift_demos or args.preserve_init or args.pool_practice_steps:
            parser.error('Practice starts and demonstrations are recorded on forest_01; leave them out with --levels.')
        if args.level_switch_every<1:parser.error('--level-switch-every must be at least 1.')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA is unavailable; use --device cpu.')
    torch.set_num_threads(1);random.seed(args.seed);np.random.seed(args.seed%(2**32));torch.manual_seed(args.seed)
    out=new_directory('ippo_run');summary_path=out/'training_summary.json'
    run_config=json.loads(json.dumps(vars(args),default=str))
    run_config.update(run_directory=str(out.resolve()),environment_fingerprint=environment_fingerprint(),python=platform.python_version(),
        torch=str(torch.__version__),seed_scope='Python/NumPy/Torch seeded; original JavaScript Math.random is not controlled.',
        policy_seed_origin=args.seed,ppo=asdict(PPOConfig()))
    summary={'schema_version':'firewater.training_summary.v1','status':'starting','run_directory':str(out.resolve()),
        'env_steps':0,'last_paired_update_step':0,'updates_completed':0,'episodes_completed':0,
        'successful_episodes':0,'new_gem_events':0,'new_switch_events':0,'latest_checkpoint':None,'elapsed_seconds':0.,'policy':'two independent PPO actor/critic/optimizer sets'}
    progress_summary={
        'maximum_px':dict.fromkeys(ROLES,0.),
        'first_milestone_events':dict.fromkeys(ROLES,0),
        'mean_completed_episode_px':dict.fromkeys(ROLES,None),
        'completed_episode_milestone_counts':dict.fromkeys((*ROLES,'both'),0),
        'completed_episode_milestone_rates':dict.fromkeys((*ROLES,'both'),None),
    }
    start_modes={mode:{'steps':0,'episodes_completed':0} for mode in ('near_water','stairs','explored','normal')}
    for event in POOL_CROSSING_OUTCOMES:
        summary[f'new_{event}_events']=0
        progress_summary[f'completed_episode_{event}_count']=0
        progress_summary[f'completed_episode_{event}_rate']=None
        for mode_stats in start_modes.values():
            mode_stats.update({f'{event}_events':0,f'{event}_count':0,f'{event}_rate':None})
    summary.update(progress=progress_summary,episode_in_progress=None,start_modes=start_modes)
    completed_progress_px=dict.fromkeys(ROLES,0.)
    summary_written=False;pair=None;start=time.perf_counter();episode=0;previous_run=None
    def write_summary():
        nonlocal summary_written
        summary['elapsed_seconds']=time.perf_counter()-start
        if not summary_written:save_json_new(summary_path,summary);summary_written=True
    def on_error(error,diag):
        summary.update(status='error',error=str(error),traceback=traceback.format_exc(),failure_state=diag)
        write_summary();print('訓練中止，安全 checkpoint 與報告：',summary_path.resolve(),flush=True)
    def checkpoint(label):
        path=out/'checkpoints'/f"step_{summary['env_steps']:09d}_u{summary['updates_completed']:05d}_{label}.pt"
        pair.save(path,steps=summary['env_steps'],updates=summary['updates_completed'],run_config=run_config)
        summary['latest_checkpoint']=str(path.resolve());summary['checkpoint_step']=summary['env_steps']
        print('Checkpoint:',path.resolve(),flush=True)
    try:
        reward_condition=args.reward_condition
        if reward_condition is None:
            reward_condition=REWARD_V2
            if args.pool_demo_episodes:
                reward_condition=REWARD_V4 if args.pool_demo_role=='watergirl' else REWARD_V3
        pool_practice_steps=args.pool_practice_steps or 0
        stair_start_prob=args.stair_start_prob or 0.
        if args.resume:
            pair,data=IndependentPPO.load(args.resume,device=args.device,restore_rng=True)
            old=data['run_config']
            checkpoint_reward=old.get('reward_condition') or REWARD_V1
            if checkpoint_reward not in REWARD_CONDITIONS:
                raise ValueError(f'Unsupported checkpoint reward condition: {checkpoint_reward}.')
            if args.reward_condition and args.reward_condition!=checkpoint_reward:
                raise ValueError(f'Resume requires --reward-condition {checkpoint_reward}. Start a fresh run to change it.')
            reward_condition=checkpoint_reward
            if args.pool_practice_steps is None:
                pool_practice_steps=old.get('pool_practice_steps') or 0
            if args.stair_start_prob is None:
                stair_start_prob=old.get('stair_start_prob') or 0.
        run_config['reward_condition']=reward_condition
        run_config['pool_practice_steps']=pool_practice_steps
        run_config['stair_start_prob']=stair_start_prob
        summary['reward_condition']=reward_condition
        summary['pool_practice_steps']=pool_practice_steps
        summary['stair_start_prob']=stair_start_prob
        explored_starts=[s for path in (args.explore_archive or []) for s in load_explored_starts(path)] if args.explore_start_prob else []
        if args.lift_demos:
            from lift_demonstrations import practice_starts
            explored_starts+=[(s['fireboy'],s['watergirl']) for s in practice_starts(args.lift_demos)]
        run_config['explored_starts']=explored_starts
        summary['explored_start_count']=len(explored_starts)
        curriculum=None
        if args.start_curriculum:
            if not args.explore_archive or not args.explore_start_prob:parser.error('--start-curriculum needs --explore-archive and --explore-start-prob.')
            from lift_demonstrations import load_demo
            raw=[s for path in args.explore_archive for s in json.loads(path.read_text(encoding='utf-8'))['starts']]
            if not all('demo' in s and 'steps' in s for s in raw):parser.error('--start-curriculum needs a lift_demonstrations.py starts file.')
            lengths={d:len(load_demo(d)['fireboy']) for d in {s['demo'] for s in raw}}
            curriculum=sorted(((lengths[s['demo']]-s['steps'],(s['fireboy'],s['watergirl'])) for s in raw),key=lambda c:c[0])
            run_config['start_curriculum']=summary['start_curriculum']={'remaining_steps':[c[0] for c in curriculum],'unlock_fraction':0.75}
        if args.death_penalty is not None:
            if reward_condition==REWARD_V1 or args.death_penalty<0:parser.error('--death-penalty needs a shaped reward and a non-negative value.')
            run_config['death_penalty']=summary['death_penalty']=args.death_penalty
        if args.novelty_beta is not None:
            if reward_condition!=REWARD_V6 or args.novelty_beta<0:parser.error('--novelty-beta needs the V6 reward and a non-negative value.')
            run_config['novelty_beta']=summary['novelty_beta']=args.novelty_beta
        # A separate stream keeps start choices from shifting the seeded policy sampling.
        start_rng=random.Random(args.seed+1)
        level_counts={}
        def next_episode(**kwargs):
            if args.levels and summary['episodes_completed']%args.level_switch_every==0:
                switch_level(env,start_rng.choice(args.levels))
            if args.levels:
                level_counts[env.level_file]=level_counts.get(env.level_file,0)+1;summary['level_episodes']=level_counts
            if summary['env_steps']<pool_practice_steps:return reset_episode(env,start_near_water=True,**kwargs)
            draw=start_rng.random()
            if draw<stair_start_prob:return reset_episode(env,start_on_stairs=True,**kwargs)
            if draw<stair_start_prob+args.explore_start_prob:
                if curriculum:
                    nearest,farthest=curriculum[0][0],curriculum[-1][0]
                    limit=nearest+(farthest-nearest)*min(1.,summary['env_steps']/(0.75*args.total_steps))
                    summary['curriculum_remaining_limit']=limit
                    return reset_episode(env,start_actions=start_rng.choice([c[1] for c in curriculum if c[0]<=limit]),**kwargs)
                return reset_episode(env,start_actions=start_rng.choice(explored_starts),**kwargs)
            return reset_episode(env,**kwargs)
        save_json_new(out/'config.json',run_config)
        with CsvLog(out/'episodes.csv',EPISODE_FIELDS) as episode_log,CsvLog(out/'updates.csv',UPDATE_FIELDS) as update_log:
            with game_environment(max_steps=args.max_steps,action_repeat=args.action_repeat,on_error=on_error,
                close_on_error=args.close_on_error,headless=args.headless,reward_condition=reward_condition,
                observation=args.observation,level_file=args.levels[0] if args.levels else None) as env:
                if args.novelty_beta is not None:env.rewards.novelty.beta=args.novelty_beta
                if args.death_penalty is not None:env.rewards.death_penalty=args.death_penalty
                if args.resume:
                    if pair.feature_names!=env.encoder.names:raise ValueError('Checkpoint observation schema differs.')
                    run_config['policy_seed_origin']=old.get('policy_seed_origin',old.get('seed'))
                    run_config['resume_rng_restored']=True
                    for key in ('max_steps','action_repeat'):
                        if old[key]!=getattr(args,key):raise ValueError(f'Resume requires the same {key}={old[key]}.')
                    summary['env_steps']=int(data['steps']);summary['last_paired_update_step']=int(data['steps']);summary['updates_completed']=int(data['updates'])
                    summary['resume_from']=str(args.resume.resolve());summary['resume_starts_fresh_episode']=True
                    if old.get('run_directory'):
                        previous_run=Path(old['run_directory']);summary['previous_run_directory']=str(previous_run)
                    summary['environment_matches_checkpoint']=old.get('environment_fingerprint')==run_config['environment_fingerprint']
                elif args.init_weights_from:
                    source,source_data=IndependentPPO.load(args.init_weights_from,device=args.device)
                    if source.feature_names!=env.encoder.names:raise ValueError('Checkpoint observation schema differs.')
                    pair=IndependentPPO(env.encoder.size,env.encoder.names,cfg=source.cfg,device=args.device)
                    for role in ROLES:
                        pair.models[role].load_state_dict(source.models[role].state_dict())
                    summary['weights_initialized_from']=str(args.init_weights_from.resolve())
                    run_config['init_weights_from']=summary['weights_initialized_from']
                    source_config=source_data['run_config']
                    run_config['policy_seed_origin']=source_config.get('policy_seed_origin',source_config.get('seed'))
                else:pair=IndependentPPO(env.encoder.size,env.encoder.names,device=args.device)
                if args.total_steps<=summary['env_steps']:raise ValueError('--total-steps must exceed the checkpoint step count.')
                run_config['ppo']=asdict(pair.cfg)
                run_config['observation_size']=env.encoder.size
                if args.pool_demo_episodes:
                    from pool_demonstrations import pretrain_pool_crossing
                    checkpoint('initial')
                    pretraining=pretrain_pool_crossing(pair,env,role=args.pool_demo_role,
                        demonstration_episodes=args.pool_demo_episodes,seed=args.seed)
                    summary['demonstration_pretraining']=pretraining
                    run_config['demonstration_pretraining']=pretraining
                    print(f'{args.pool_demo_role} demonstration pretraining:',pretraining,flush=True)
                    checkpoint('demo_pretrained')
                if args.lift_demos:
                    from lift_demonstrations import pretrain_lift
                    checkpoint('initial')
                    pretraining=pretrain_lift(pair,env,args.lift_demos,goo_path=args.goo_demos)
                    summary['lift_demonstration_pretraining']=pretraining
                    run_config['lift_demonstration_pretraining']=pretraining
                    print('Lift demonstration pretraining:',pretraining['metrics'],flush=True)
                    checkpoint('lift_demo_pretrained')
                anchors=None
                if args.preserve_init:
                    from policy_preservation import fit_with_preservation,recording_starts
                    checkpoint('initial')
                    anchors,pretraining=fit_with_preservation(pair,env,args.goo_demos,recording_starts(args.explore_archive))
                    summary['policy_preservation']=run_config['policy_preservation']=pretraining
                    print('Goo cloning with policy preservation:',pretraining,flush=True)
                    checkpoint('goo_preserved')
                save_json_new(out/'effective_config.json',run_config)
                obs,start_mode=next_episode(seed=args.seed)
                summary['status']='running'
                if not args.pool_demo_episodes and not args.lift_demos and not args.preserve_init:checkpoint('initial')
                updates_at_start=summary['updates_completed']
                episode_return=0.;episode_started=time.perf_counter();recent_returns=[];training_started=time.perf_counter();session_steps=0
                both_pools_crossed=False
                with StopRequest() as stop:
                    while summary['env_steps']<args.total_steps and not stop.requested:
                        capacity=min(args.rollout,args.total_steps-summary['env_steps'])
                        buffers={role:Rollout(capacity,env.encoder.size) for role in ROLES}
                        for _ in range(capacity):
                            actions,logp,values=pair.act(obs)
                            next_obs,reward,terminated,truncated,info=env.step(actions)
                            # Bootstrap from the final observation BEFORE reset.
                            learning_terminal=terminated or info.get('pool_practice_complete',False)
                            next_values={r:0. for r in ROLES} if learning_terminal else pair.values(next_obs)
                            for i,role in enumerate(ROLES):
                                buffers[role].add(obs[role],actions[i],logp[role],values[role],reward,
                                    next_values[role],learning_terminal,truncated and not learning_terminal)
                            summary['env_steps']+=1;session_steps+=1;episode_return+=reward;obs=next_obs
                            summary['new_gem_events']+=len(info.get('new_gem_ids',[]))
                            summary['new_switch_events']+=len(info.get('new_switch_ids',[]))
                            start_mode=info.get('start_mode',start_mode)
                            mode_stats=start_modes[start_mode]
                            mode_stats['steps']+=1
                            crossings=pool_crossing_flags(info)
                            crossing_events={
                                'fireboy_water_crossing':info.get('new_fireboy_water_crossing',False),
                                'watergirl_lava_crossing':info.get('new_watergirl_lava_crossing',False),
                                'both_pools_crossing':crossings['both_pools_crossed'] and not both_pools_crossed,
                            }
                            both_pools_crossed=crossings['both_pools_crossed']
                            for event,occurred in crossing_events.items():
                                summary[f'new_{event}_events']+=int(occurred)
                                mode_stats[f'{event}_events']+=int(occurred)
                            progress_px=info['progress_px']
                            milestones=info['milestone_roles']
                            summary['episode_in_progress']={'episode':episode,'steps':info['episode_steps'],
                                'team_return':episode_return,'progress_px':progress_px.copy(),'milestone_roles':list(milestones),
                                'start_mode':start_mode,**crossings}
                            for role in ROLES:
                                progress_summary['maximum_px'][role]=max(progress_summary['maximum_px'][role],progress_px[role])
                            for role in info['first_milestone_roles']:
                                progress_summary['first_milestone_events'][role]+=1
                            if terminated or truncated:
                                success=bool(terminated and info['success'] is True)
                                episode_log.write({'episode':episode,'env_steps':summary['env_steps'],'episode_steps':info['episode_steps'],
                                    'team_return':episode_return,'terminated':terminated,'truncated':truncated,'success':int(success),
                                    'gems_collected':info['gems_collected'],'switches_activated':len(env.rewards.activated),
                                    'physics_seconds':info['episode_physics_seconds'],'wall_seconds':time.perf_counter()-episode_started,
                                    **episode_progress(info),'start_mode':start_mode,'level':env.level_file})
                                summary['episodes_completed']+=1;summary['successful_episodes']+=int(success)
                                mode_stats['episodes_completed']+=1
                                completed_episodes=summary['episodes_completed']
                                for event,flag in POOL_CROSSING_OUTCOMES.items():
                                    count=f'{event}_count'
                                    mode_stats[count]+=int(crossings[flag])
                                    mode_stats[f'{event}_rate']=mode_stats[count]/mode_stats['episodes_completed']
                                    completed_count=f'completed_episode_{count}'
                                    progress_summary[completed_count]+=int(crossings[flag])
                                    progress_summary[f'completed_episode_{event}_rate']=progress_summary[completed_count]/completed_episodes
                                counts=progress_summary['completed_episode_milestone_counts']
                                for role in ROLES:
                                    completed_progress_px[role]+=progress_px[role]
                                    progress_summary['mean_completed_episode_px'][role]=completed_progress_px[role]/completed_episodes
                                    counts[role]+=int(role in milestones)
                                counts['both']+=int(all(role in milestones for role in ROLES))
                                progress_summary['completed_episode_milestone_rates']={role:count/completed_episodes for role,count in counts.items()}
                                summary['episode_in_progress']=None
                                recent_returns.append(episode_return);recent_returns=recent_returns[-20:]
                                print(f"Episode {episode} ({start_mode}, {Path(env.level_file).stem}): return={episode_return:.3f}, gems={info['gems_collected']}, success={success}, truncated={truncated}",flush=True)
                                episode+=1;episode_return=0.;episode_started=time.perf_counter();both_pools_crossed=False
                                if not stop.requested and summary['env_steps']<args.total_steps:
                                    obs,start_mode=next_episode()
                            if stop.requested:break
                        size=buffers[ROLES[0]].size
                        if size>=2:
                            statistics=pair.update(buffers,anchors,args.anchor_coef)
                            summary['updates_completed']+=1;summary['last_paired_update_step']=summary['env_steps']
                            for role in ROLES:update_log.write({'update':summary['updates_completed'],'env_steps':summary['env_steps'],'rollout_steps':size,'role':role,**statistics[role]})
                            summary['last_update_metrics']=statistics
                            speed=session_steps/max(time.perf_counter()-training_started,1e-9)
                            average=f'{np.mean(recent_returns):.3f}' if recent_returns else 'waiting for first episode'
                            best_x=progress_summary['maximum_px']
                            print(f"Update {summary['updates_completed']} | joint steps={summary['env_steps']}/{args.total_steps} | return20={average} | steps/s={speed:.1f} | entropy={statistics['fireboy']['entropy']:.3f}/{statistics['watergirl']['entropy']:.3f} | max forward px={best_x['fireboy']:.0f}/{best_x['watergirl']:.0f}",flush=True)
                            if summary['updates_completed']==updates_at_start+1 or summary['updates_completed']%args.checkpoint_every==0:checkpoint('periodic')
                        else:summary['untrained_tail_steps']=size
                    summary['status']='stopped' if stop.requested else 'complete'
                # A one-step tail remains untrained; save metadata at last safe
                # paired-update step rather than pretending it was optimized.
                if summary.get('untrained_tail_steps'):
                    summary['env_steps_collected']=summary['env_steps'];summary['env_steps']=summary['last_paired_update_step']
                checkpoint('final')
                summary['success_rate_training']=summary['successful_episodes']/summary['episodes_completed'] if summary['episodes_completed'] else None
    except KeyboardInterrupt:
        summary['status']='interrupted';summary['note']='Use the last complete checkpoint; an unfinished collection/update is not saved.'
    except Exception as error:
        if not summary_written:on_error(error,None)
    finally:
        try:
            from plot_training import plot_run
            plot_run(out,previous_run=previous_run)
            summary['curves']=str((out/'training_curves.png').resolve())
        except Exception as plot_error:summary['plot_error']=str(plot_error)
        write_summary()
        print('Summary:',summary_path.resolve(),flush=True)
    return 0 if summary['status'] in ('complete','stopped') else 1


if __name__=='__main__':raise SystemExit(main())
