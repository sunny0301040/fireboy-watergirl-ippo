"""Continue a verified pure ego IPPO checkpoint with the joint-progress reward."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

from features import ROLES, egocentric_names
from workflow_utils import HERE, CsvLog, StopRequest, environment_fingerprint, new_directory, save_json_new
from .games import TeamGames
from .reward import NAME, PARTS


BASE = HERE / 'ippo_levels_run_20261217_213957_902102' / 'checkpoints' / 'step_001000000_u01303_final.pt'
PURE_SHA = 'f3f84cdf81bc46bb81e69007c13da78735f8db8dc6f8a7edf40478085fa2cf45'
COLUMNS = ('episode', 'worker', 'env_steps', 'level', 'episode_steps', 'team_return', 'success',
           'reason', 'gems_collected', 'switches_activated', 'wall_seconds', 'progress',
           'joint_progress', 'error', *PARTS)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weight(near, wins):
    # Keep a uniform floor; practise near-misses until clears become reliable.
    return 1. + 2. * min(1., max(0., near)) * (1. - wins)


def collect(pair, games, count, on_episode):
    from ippo_core import Rollout
    buffers = [{role: Rollout(count, games.size) for role in ROLES} for _ in games.observations]
    pending = {}
    taken = 0

    def send(i):
        obs = games.observations[i]
        pending[i] = obs, pair.act(obs)
        games.send(i, pending[i][1][0])

    for i in range(min(len(buffers), count)):
        send(i)
    while pending:
        for i, result in games.finished(list(pending)):
            obs, (actions, logp, values) = pending.pop(i)
            terminal = result['terminated']
            value = dict.fromkeys(ROLES, 0.) if terminal else pair.values(result['final_obs'])
            for j, role in enumerate(ROLES):
                buffers[i][role].add(obs[role], actions[j], logp[role], values[role], result['reward'],
                                     value[role], terminal, result['truncated'])
            taken += 1
            if result['episode']:
                on_episode(i, taken, result['episode'])
            if taken + len(pending) < count:
                send(i)
    return {r: Rollout.concatenate([b[r] for b in buffers]) for r in ROLES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, default=BASE)
    parser.add_argument('--total-steps', type=int, default=2_000_000, help='Cumulative, including the parent.')
    parser.add_argument('--envs', type=int, default=6)
    parser.add_argument('--stall-steps', type=int, default=400, help='Training only. Zero disables this cutoff.')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    import torch
    from ippo_core import IndependentPPO
    from train_levels import UPDATE_FIELDS
    torch.set_num_threads(1)
    pair, data = IndependentPPO.load(args.resume, restore_rng=True)
    prev = data['run_config']
    start, update = data['steps'], data['updates']
    parent_sha = digest(args.resume)
    if parent_sha != PURE_SHA and (prev.get('pure_origin_sha256') != PURE_SHA or prev.get('reward_condition') != NAME):
        parser.error('Expected the pure seed-2029 V8 checkpoint or a continuation from this trainer.')
    if prev.get('demonstration_pretraining') or prev.get('pool_demo_episodes'):
        parser.error('BC weights are ineligible for the pure experiment.')
    if args.total_steps - start < 2 or args.envs < 1 or args.stall_steps < 0:
        parser.error('Require at least two new steps, one worker and nonnegative stall limit.')
    sets = json.loads((HERE/'level_sets.json').read_text(encoding='utf-8'))
    levels = sets['train']
    if (pair.feature_names != egocentric_names() or levels != prev['levels']
            or set(levels).intersection(sets['validation'] + sets['test'])):
        parser.error('Unexpected split or observation layout.')
    out = args.out or new_directory('ippo_levels_run_team')
    out.mkdir(exist_ok=True)
    cfg = {k: prev[k] for k in ('levels', 'action_repeat', 'max_steps', 'level_switch_every', 'rollout', 'seed',
                                 'observation_size', 'observation', 'ppo', 'entropy_coef', 'checkpoint_every')}
    cfg.update(trainer='team_ippo.train', reward_condition=NAME, pure_origin_sha256=PURE_SHA,
               source_sha256={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
               environment_fingerprint=environment_fingerprint(), run_directory=str(out.resolve()),
               resume=str(args.resume.resolve()), parent_sha256=parent_sha, start_steps=start, start_updates=update,
               total_steps=args.total_steps, stall_steps=args.stall_steps, envs=args.envs, policy_seed_origin=prev['seed'],
               pool_demo_episodes=0, demo_actions=0, weight_levels=True, level_sampling='joint progress and wins')
    state = prev.get('sampling_state')
    if state is None:
        path = args.resume.parent.parent/'training_summary.json'
        state = {'progress': json.loads(path.read_text(encoding='utf-8'))['level_progress'], 'wins': {}}
    progress, wins = dict(state['progress']), dict(state['wins'])
    cfg['sampling_state'] = dict(progress=progress, wins=wins)
    save_json_new(out/'config.json', cfg)
    started = time.monotonic()
    stats = dict(status='starting', env_steps=start, updates_completed=update, steps_added=0, worker_errors=0,
                 episodes_completed=0, successful_episodes=0, level_episodes=Counter(), level_successes=Counter(),
                 outcomes=Counter(), level_progress=progress, level_win_rates=wins, latest_checkpoint=None)

    def save_summary():
        elapsed = time.monotonic() - started
        stats.update(elapsed_seconds=elapsed, steps_per_second=stats['steps_added']/max(elapsed,.001))
        tmp = out/'training_summary.tmp.json'
        tmp.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(out/'training_summary.json')

    def checkpoint(label):
        path = out/'checkpoints'/f"step_{stats['env_steps']:09d}_u{stats['updates_completed']:05d}_{label}.pt"
        pair.save(path, steps=stats['env_steps'], updates=stats['updates_completed'], run_config=cfg)
        stats['latest_checkpoint'] = str(path.resolve())
        print('Checkpoint', path, flush=True)

    def level_weight(file):
        key = Path(file).stem
        return weight(progress.get(key, 0.), wins.get(key, 0.))

    def episode(i, offset, row):
        if row['error']:
            stats['worker_errors'] += 1
            print('Browser restarted', i, row['error'], flush=True)
            return
        key = Path(row['level']).stem
        stats['level_episodes'][key] += 1
        stats['outcomes'][row['reason']] += 1
        stats['episodes_completed'] += 1
        if row['success']:
            stats['successful_episodes'] += 1
            stats['level_successes'][key] += 1
            print('Clear', key, row['episode_steps'], flush=True)
        joint = 1. if row['success'] else row['joint_progress']
        progress[key] = .8 * progress.get(key, joint) + .2 * joint
        wins[key] = .8 * wins.get(key, 0.) + .2 * row['success']
        games.weights[levels.index(row['level'])] = level_weight(row['level'])
        episodes.write(dict(episode=stats['episodes_completed'], worker=i, env_steps=stats['env_steps'] + offset, **row))

    games = None
    try:
        checkpoint('initial')
        save_summary()
        games = TeamGames(cfg, out/'maps', [level_weight(f) for f in levels])
        if games.names != pair.feature_names:
            raise ValueError('Live encoder differs from checkpoint.')
        stats['status'] = 'running'
        with CsvLog(out/'episodes.csv', COLUMNS) as episodes, CsvLog(out/'updates.csv', UPDATE_FIELDS) as updates, StopRequest() as stop:
            while stats['env_steps'] < args.total_steps and not stop.requested and not (out/'STOP').exists():
                remaining = args.total_steps - stats['env_steps']
                batch = min(cfg['envs'] * cfg['rollout'], remaining)
                if remaining - batch == 1:
                    batch -= 1
                rollouts = collect(pair, games, batch, episode)
                metrics = pair.update(rollouts)
                stats['env_steps'] += batch
                stats['steps_added'] += batch
                stats['updates_completed'] += 1
                for role in ROLES:
                    if not all(math.isfinite(v) for v in metrics[role].values()):
                        raise ValueError('Non-finite PPO metrics')
                    updates.write(dict(update=stats['updates_completed'], role=role, env_steps=stats['env_steps'],
                                       rollout_steps=batch, **metrics[role]))
                if (stats['updates_completed'] - update) % cfg['checkpoint_every'] == 0:
                    checkpoint('periodic')
                save_summary()
                print(f"{stats['env_steps']}/{args.total_steps} | {stats['steps_per_second']:.1f} steps/s | "
                      f"episodes {stats['episodes_completed']} | wins {stats['successful_episodes']} | "
                      f"errors {stats['worker_errors']}", flush=True)
        complete = stats['env_steps'] == args.total_steps
        checkpoint('final' if complete else 'stopped')
        stats['status'] = 'complete' if complete else 'stopped'
    except BaseException:
        stats.update(status='error', error=traceback.format_exc())
        raise
    finally:
        save_summary()
        if games:
            games.close()


if __name__ == '__main__':
    main()
