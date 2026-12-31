"""Multi-level IPPO training with several headless games collecting experience in parallel.

Each of --envs worker processes runs its own Chrome and draws its own levels, so one update sees
experience from several levels at once. Checkpoints use the same format as train_ippo.py, so
evaluate_levels.py reads them directly.
"""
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

from features import REWARD_V1, REWARD_V8, REWARD_V9, REWARD_V10, REWARD_V11
from ippo_core import IndependentPPO,ROLES,Rollout
from vector_env import GameWorkers
from workflow_utils import CsvLog,StopRequest,environment_fingerprint,expand_levels,new_directory,save_json_new
SET_NAMES=('train','validation','test','heldout')  # list names in level_sets.json; heldout = validation + test

EPISODE_FIELDS=('episode','worker','env_steps','episode_steps','team_return','success','gems_collected',
    'switches_activated','wall_seconds','progress','level','error','near_door','start','mirrored')
UPDATE_FIELDS=('update','env_steps','rollout_steps','role','policy_loss','value_loss','entropy','approx_kl',
    'clip_fraction','grad_norm','minibatches','early_stop','actor_parameter_change','critic_parameter_change')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--levels',nargs='+',default=['train'],help='Game level files, or train, validation, test or heldout (validation+test) for the lists in level_sets.json.')
    parser.add_argument('--envs',type=int,default=6,help='Parallel games, one Chrome each (default 6).')
    parser.add_argument('--total-steps',type=int,default=1_000_000,help='Joint steps summed over all games.')
    parser.add_argument('--rollout',type=int,default=128,help='Steps per game between PPO updates (default 128).')
    parser.add_argument('--max-steps',type=int,default=1200,help='Episode limit in steps (default 1200; runs before 2026-12-18 used 2000).')
    parser.add_argument('--action-repeat',type=int,default=8)
    parser.add_argument('--level-switch-every',type=int,default=3,help='Each game draws a new level every N episodes.')
    parser.add_argument('--weight-levels',action='store_true',
        help='Draw levels with weight floor + (1 - recent door progress), so weak levels get more episodes and cleared ones fewer.')
    parser.add_argument('--weight-floor',type=float,default=.25,help='--weight-levels: weight of a level with full progress (default 0.25).')
    parser.add_argument('--near-door-prob',type=float,default=0.,help='Reverse curriculum: share of episodes that start with both roles moved near their doors '
                        '(vector_env.near_door_start). Each level keeps its own start distance in walking tiles: a clear from there moves it '
                        '--near-door-step tiles further out, a failure --near-door-back tiles closer. Default 0 (off).')
    parser.add_argument('--near-door-start',type=float,default=8.,help='--near-door-prob: first start distance in walking tiles (default 8).')
    parser.add_argument('--near-door-step',type=float,default=4.,help='--near-door-prob: tiles added after a clear (default 4).')
    parser.add_argument('--near-door-back',type=float,default=1.,help='--near-door-prob: tiles removed after a failure (default 1). The start distance '
                        'settles where the clear rate is back/(step+back): 0.2 with the defaults, 0.5 when both are equal.')
    parser.add_argument('--near-door-mix',type=float,default=0.,help='--near-door-prob: share of near-door episodes that start at a random distance between '
                        'the minimum (4) and the current one, to keep practising the closer starts; they do not move the distance. Default 0.')
    parser.add_argument('--device-start-prob',type=float,default=0.,help='Share of episodes that start around one lever/pusher -> platform '
                        'group (vector_env.device_start): one role next to a lever or pusher, the other next to a platform of the same group, '
                        'like a short level cut out around that device. Levels without such groups start normally. They do not count toward '
                        'level weights or start distances. Default 0.')
    parser.add_argument('--device-curriculum',action='store_true',help='--device-start-prob: each level keeps its own start radius around the device '
                        '(first 3 tiles); a clear from a device start moves it --device-step tiles out, a failure --device-back tiles in, up to --device-max.')
    parser.add_argument('--device-step',type=float,default=2.,help='--device-curriculum: tiles added after a clear (default 2).')
    parser.add_argument('--device-back',type=float,default=.5,help='--device-curriculum: tiles removed after a failure (default 0.5).')
    parser.add_argument('--device-advance',choices=('clear','pass'),default='clear',help='--device-curriculum: what moves the radius out: '
                        'clear = clearing the level (default); pass = clearing it, or switching the start group while the partner (the role '
                        'placed by its platforms) ends vector_env.DEVICE_PASS_TILES walking tiles closer to its door.')
    parser.add_argument('--device-max',type=float,default=60.,help='--device-curriculum: largest radius (default 60).')
    parser.add_argument('--scatter-prob',type=float,default=0.,help='Share of episodes that start with each role on a random standing tile anywhere along its '
                        'routes, at independent distances (vector_env.near_door_start). They do not count toward level weights or start distances. Default 0.')
    parser.add_argument('--mirror-prob',type=float,default=0.,help='Share of episodes played left-right mirrored (mirror.py): the policy sees the flipped level '
                        'and its actions are flipped back. Default 0.')
    parser.add_argument('--lr-final-fraction',type=float,default=1.,help='Lower the learning rate linearly over the run to this fraction of its start value (default 1: constant).')
    parser.add_argument('--reward-condition',choices=(REWARD_V8,REWARD_V9,REWARD_V10,REWARD_V11,REWARD_V1),default=REWARD_V8,
        help='V8 door distance (default), V9 = V8 plus a per-episode novelty bonus for entering rarely visited tiles, V10 = V8 with device-aware walking distance (levers, pushers, platforms, fans, pulleys), V11 = V8 that pays only for new closest door distances (a detour to a device costs nothing) plus DEVICE_GROUP_REWARD once per episode for each device group switched, or V1.')
    parser.add_argument('--entropy-coef',type=float,help='PPO entropy bonus (default 0.01, or the checkpoint value).')
    parser.add_argument('--entropy-final',type=float,help='Change the entropy bonus linearly over the run to this value (default: constant), so the policy can settle, e.g. to stand still at a door.')
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--checkpoint-every',type=int,default=10,help='Save every N paired PPO updates, plus initial and final.')
    parser.add_argument('--resume',type=Path,help='Continue a checkpoint with its optimizers and step count.')
    parser.add_argument('--init-weights-from',type=Path,help='Start from a checkpoint\'s weights with fresh optimizers and steps '
                        '(an ego checkpoint can start an ego2 run: the subgoal inputs start with zero weights).')
    parser.add_argument('--observation',choices=('ego','ego2','ego3'),default='ego',help='ego2 adds walking routes to levers and pushers; ego3 adds six devices with their types, travel and switch links (features.EgocentricEncoder).')
    parser.add_argument('--bc-demos',nargs='+',type=Path,help='record_demo.py files or folders: fit both actors to them before PPO and keep a cross-entropy term during PPO (level_demos.py).')
    parser.add_argument('--bc-pretrain-updates',type=int,default=1000,help='--bc-demos: minibatches of behaviour cloning before PPO (default 1000; 0 skips).')
    parser.add_argument('--bc-coef',type=float,default=.1,help='--bc-demos: weight of the demonstration cross-entropy in every PPO minibatch (default 0.1; 0 turns it off).')
    parser.add_argument('--bc-include-failed',action='store_true',help='--bc-demos: also use episodes that did not reach the doors.')
    args=parser.parse_args()
    if args.envs<1 or args.rollout<2 or args.total_steps<2 or args.checkpoint_every<1 or args.level_switch_every<1:
        parser.error('--envs, --checkpoint-every and --level-switch-every must be >=1; --rollout and --total-steps >=2.')
    if args.resume and args.init_weights_from:parser.error('Use either --resume or --init-weights-from.')
    if args.entropy_coef is not None and args.entropy_coef<0:parser.error('--entropy-coef must be nonnegative.')
    if not 0<=args.near_door_prob<=1 or not 0<=args.near_door_mix<=1 or args.near_door_step<0 or args.near_door_back<0:
        parser.error('--near-door-prob and --near-door-mix must be between 0 and 1; --near-door-step and --near-door-back nonnegative.')
    if args.scatter_prob<0 or args.device_start_prob<0 or args.near_door_prob+args.scatter_prob+args.device_start_prob>1:
        parser.error('--scatter-prob and --device-start-prob must be nonnegative, and at most 1 together with --near-door-prob.')
    if not 0<=args.mirror_prob<=1:parser.error('--mirror-prob must be between 0 and 1.')
    if args.entropy_final is not None and args.entropy_final<0:parser.error('--entropy-final must be nonnegative.')
    if not 0<args.lr_final_fraction<=1:parser.error('--lr-final-fraction must be above 0 and at most 1.')
    if args.bc_pretrain_updates<0 or args.bc_coef<0:parser.error('--bc-pretrain-updates and --bc-coef must be nonnegative.')
    args.levels=expand_levels(args.levels)
    if args.device_curriculum and not args.device_start_prob:parser.error('--device-curriculum needs --device-start-prob.')
    if args.device_step<0 or args.device_back<0 or args.device_max<3:parser.error('--device-step and --device-back must be nonnegative, --device-max at least 3.')
    if args.device_start_prob:
        # Device starts cut a training level down to one device: only training levels may be cut, never held-out ones.
        held=set(expand_levels(['validation','test']))&set(args.levels)
        if held:parser.error('--device-start-prob: held-out levels in --levels: '+', '.join(sorted(held)))
    torch.set_num_threads(1);random.seed(args.seed);np.random.seed(args.seed%(2**32));torch.manual_seed(args.seed)

    out=new_directory('ippo_levels_run');summary_path=out/'training_summary.json'
    run_config=json.loads(json.dumps(vars(args),default=str))
    run_config.update(run_directory=str(out.resolve()),environment_fingerprint=environment_fingerprint(),
        python=platform.python_version(),torch=str(torch.__version__),trainer='train_levels.py',
        seed_scope='Python/NumPy/Torch and level draws seeded; browser game randomness is not controlled.')
    summary={'schema_version':'firewater.levels_training_summary.v1','status':'starting','run_directory':str(out.resolve()),
        'env_steps':0,'updates_completed':0,'episodes_completed':0,'successful_episodes':0,'worker_errors':0,
        'level_episodes':{},'level_successes':{},'latest_checkpoint':None,'elapsed_seconds':0.}
    start=time.perf_counter();pair=None;workers=None

    def write_summary():
        summary['elapsed_seconds']=time.perf_counter()-start
        path=out/'training_summary.tmp.json';path.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        path.replace(summary_path)

    def checkpoint(label):
        path=out/'checkpoints'/f"step_{summary['env_steps']:09d}_u{summary['updates_completed']:05d}_{label}.pt"
        pair.save(path,steps=summary['env_steps'],updates=summary['updates_completed'],run_config=run_config)
        summary['latest_checkpoint']=str(path.resolve());print('Checkpoint:',path.resolve(),flush=True)

    try:
        workers=GameWorkers(args.envs,levels=args.levels,seed=args.seed,max_steps=args.max_steps,action_repeat=args.action_repeat,
            reward_condition=args.reward_condition,observation=args.observation,level_switch_every=args.level_switch_every,
            near_door_prob=args.near_door_prob,near_door_start=args.near_door_start,near_door_step=args.near_door_step,
            near_door_back=args.near_door_back,near_door_mix=args.near_door_mix,
            scatter_prob=args.scatter_prob,mirror_prob=args.mirror_prob,device_start_prob=args.device_start_prob,
            device_curriculum=args.device_curriculum,device_step=args.device_step,device_back=args.device_back,device_max=args.device_max,device_advance=args.device_advance)
        if args.resume or args.init_weights_from:
            source,data=IndependentPPO.load(args.resume or args.init_weights_from,device='cpu',restore_rng=bool(args.resume))
            if args.resume and source.feature_names!=workers.names:raise ValueError('Checkpoint observation schema differs from --observation.')
            if not set(source.feature_names)<=set(workers.names):raise ValueError('The checkpoint has inputs this observation does not.')
            if args.resume:
                pair=source;summary['env_steps']=int(data['steps']);summary['updates_completed']=int(data['updates'])
            else:
                pair=IndependentPPO(workers.size,workers.names,cfg=source.cfg)
                pair.copy_weights_from(source)
            summary['weights_from']=run_config['weights_from']=str((args.resume or args.init_weights_from).resolve())
        else:pair=IndependentPPO(workers.size,workers.names)
        if args.entropy_coef is not None:pair.cfg.entropy_coef=args.entropy_coef
        anchors=None
        if args.bc_demos:
            from level_demos import Demonstrations
            demos=Demonstrations(args.bc_demos,workers.names,include_failed=args.bc_include_failed,max_steps=args.max_steps)
            run_config['demonstrations']=summary['demonstrations']=demos.summary()
            print(f"Demonstrations: {len(demos.episodes)} episodes, {demos.size} steps per role",flush=True)
            if args.bc_pretrain_updates:
                fit=demos.pretrain(pair,args.bc_pretrain_updates);run_config['bc_pretrain']=summary['bc_pretrain']=fit
                print('BC pretrain accuracy:',{r:f"{fit['before'][r]['accuracy']:.2f} -> {fit['after'][r]['accuracy']:.2f}" for r in ROLES},flush=True)
            if args.bc_coef:anchors=demos.anchors()
        level_progress={};summary['level_progress']=level_progress
        def reweight(level,progress):
            # Exponential average of the episode's door progress (1 for a clear); unseen levels keep weight 1.
            stem=Path(level).stem
            level_progress[stem]=progress if stem not in level_progress else .8*level_progress[stem]+.2*progress
            if args.weight_levels and level in workers.levels:
                workers.weights[workers.levels.index(level)]=args.weight_floor+1-max(0.,min(1.,level_progress[stem]))
                summary['level_weights']={Path(l).stem:round(w,3) for l,w in zip(workers.levels,workers.weights)}
        if args.total_steps<=summary['env_steps']:raise ValueError('--total-steps must exceed the checkpoint step count.')
        run_config['ppo']=asdict(pair.cfg);run_config['observation_size']=workers.size
        save_json_new(out/'config.json',run_config)
        checkpoint('initial');summary['status']='running'
        first_step=summary['env_steps'];first_entropy=pair.cfg.entropy_coef
        recent=[];session_steps=0;collect_started=time.perf_counter();episode=0
        with CsvLog(out/'episodes.csv',EPISODE_FIELDS) as episode_log,CsvLog(out/'updates.csv',UPDATE_FIELDS) as update_log,StopRequest() as stop:
            while summary['env_steps']<args.total_steps and not stop.requested:
                target=min(args.rollout*args.envs,args.total_steps-summary['env_steps'])
                buffers=[{role:Rollout(target,workers.size) for role in ROLES} for _ in range(args.envs)]
                in_flight={};collected=0
                def launch(i):
                    obs=workers.observations[i];decision=pair.act(obs)
                    in_flight[i]=(obs,decision);workers.send(i,decision[0])
                for i in range(min(args.envs,target)):launch(i)
                # Games run asynchronously: a game that is reloading a level does not hold up the others.
                while in_flight:
                    for i,result in workers.finished(list(in_flight)):
                        observation,(actions,logp,values)=in_flight.pop(i)
                        terminated=result['terminated']
                        next_values={r:0. for r in ROLES} if terminated else pair.values(result['final_obs'])
                        for k,role in enumerate(ROLES):
                            buffers[i][role].add(observation[role],actions[k],logp[role],values[role],result['reward'],
                                next_values[role],terminated,result['truncated'] and not terminated)
                        summary['env_steps']+=1;session_steps+=1;collected+=1
                        ep=result['episode']
                        if ep:
                            level=ep.get('level') or '';stem=Path(level).stem
                            summary['episodes_completed']+=1;summary['successful_episodes']+=int(ep['success'])
                            summary['level_episodes'][stem]=summary['level_episodes'].get(stem,0)+1
                            if ep['success']:summary['level_successes'][stem]=summary['level_successes'].get(stem,0)+1
                            summary['worker_errors']=workers.errors
                            episode_log.write({'episode':episode,'worker':i,'env_steps':summary['env_steps'],'episode_steps':ep['steps'],
                                'team_return':ep['return'],'success':int(ep['success']),'gems_collected':ep['gems'],
                                'switches_activated':ep['switches'],'wall_seconds':ep['wall_seconds'],'progress':ep['progress'],'level':level,'error':ep['error'] or '',
                                'near_door':'' if ep.get('near_door') is None else ep['near_door'],
                                'start':ep.get('start') or '','mirrored':int(bool(ep.get('mirrored')))})
                            # Near-door episodes start part of the way in, so they do not count toward level weights.
                            if ep['progress'] is not None and ep.get('near_door') is None:reweight(level,ep['progress'])
                            kinds=summary.setdefault('starts',{})
                            for kind in [ep.get('start')]*bool(ep.get('start'))+['mirrored']*bool(ep.get('mirrored')):
                                count=kinds.setdefault(kind,{'episodes':0,'successes':0})
                                count['episodes']+=1;count['successes']+=int(ep['success'])
                            if ep.get('near_door') is not None and ep.get('start') not in ('scatter','device'):
                                summary['near_door_episodes']=summary.get('near_door_episodes',0)+1
                                summary['near_door_successes']=summary.get('near_door_successes',0)+int(ep['success'])
                                summary['near_door_reach']={Path(l).stem:round(r,1) for l,r in zip(workers.levels,workers.reach)}
                            if ep.get('device_radius') is not None:
                                summary['device_episodes']=summary.get('device_episodes',0)+1
                                summary['device_successes']=summary.get('device_successes',0)+int(ep['success'])
                                summary['device_advances']=summary.get('device_advances',0)+int(bool(ep.get('device_advanced')))
                                summary['device_reach']={Path(l).parent.name+'/'+Path(l).stem:round(r,1) for l,r in zip(workers.levels,workers.device_reach) if r>3}
                            recent.append(ep['return']);recent=recent[-40:]
                            note=f", error={ep['error']}" if ep['error'] else ''
                            if ep.get('device_note'):note+=f", {ep['device_note']}, advanced={ep.get('device_advanced')}"
                            progress='-' if ep['progress'] is None else f"{ep['progress']:.2f}"
                            print(f"Episode {episode} (game {i}, {stem}{'' if ep.get('near_door') is None else ', '+{'scatter':'scattered ','device':'at a device '}.get(ep.get('start'),'near door ')+format(ep['near_door'],'.0f')}{'' if ep.get('device_radius') is None else ', radius '+format(ep['device_radius'],'.1f')}{', mirrored' if ep.get('mirrored') else ''}): return={ep['return']:.3f}, progress={progress}, gems={ep['gems']}, success={ep['success']}{note}",flush=True)
                            episode+=1
                        if not stop.requested and collected+len(in_flight)<target:launch(i)
                merged={role:Rollout.concatenate([b[role] for b in buffers]) for role in ROLES}
                if merged[ROLES[0]].size>=2:
                    done=min(1.,(summary['env_steps']-first_step)/(args.total_steps-first_step))
                    if args.entropy_final is not None:
                        summary['entropy_coef']=pair.cfg.entropy_coef=first_entropy+(args.entropy_final-first_entropy)*done
                    if args.lr_final_fraction<1:
                        rate=summary['learning_rate']=pair.cfg.learning_rate*(1-(1-args.lr_final_fraction)*done)
                        for optimizer in pair.optimizers.values():
                            for group in optimizer.param_groups:group['lr']=rate
                    statistics=pair.update(merged,anchors,args.bc_coef)
                    summary['updates_completed']+=1
                    for role in ROLES:update_log.write({'update':summary['updates_completed'],'env_steps':summary['env_steps'],
                        'rollout_steps':merged[role].size,'role':role,**statistics[role]})
                    speed=session_steps/max(time.perf_counter()-collect_started,1e-9)
                    average=f'{np.mean(recent):.3f}' if recent else 'waiting'
                    print(f"Update {summary['updates_completed']} | joint steps={summary['env_steps']}/{args.total_steps} | return40={average} | "
                          f"steps/s={speed:.1f} | entropy={statistics['fireboy']['entropy']:.3f}/{statistics['watergirl']['entropy']:.3f} | "
                          f"successes={summary['successful_episodes']} | worker errors={workers.errors}",flush=True)
                    summary['steps_per_second']=speed
                    if summary['updates_completed']%args.checkpoint_every==0:checkpoint('periodic')
                    write_summary()
            summary['status']='stopped' if stop.requested else 'complete'
        checkpoint('final')
    except KeyboardInterrupt:
        summary['status']='interrupted'
    except Exception as error:
        summary.update(status='error',error=str(error),traceback=traceback.format_exc())
        print(traceback.format_exc(),flush=True)
    finally:
        if workers:workers.close()
        write_summary();print('Summary:',summary_path.resolve(),flush=True)
    return 0 if summary['status'] in ('complete','stopped') else 1


if __name__=='__main__':raise SystemExit(main())
