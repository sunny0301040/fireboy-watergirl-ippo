"""Paired IPPO fine-tuning on the same maps and step budgets. No demonstrations."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
import traceback

from features import ROLES, egocentric_names
from team_ippo.train import COLUMNS, PURE_SHA, digest
from workflow_utils import HERE, CsvLog, StopRequest, environment_fingerprint, save_json_new
from .doors import FIELDS
from .workers import SingleBrowser, Workers

PARENT = HERE / 'ippo_levels_run_team_20261218_122049/checkpoints/step_001668160_u02173_periodic.pt'
PARENT_SHA = 'a6f6f532ca94fc8d0a2f02092888132305bdb6a441419808feb9bd036624fa4e'
ARMS = {'control': 'joint_progress_v1', 'opening': 'joint_opening_v2'}
RATE = 3e-5


def schedule(levels, progress):
    """Cover all 36 maps once, interleaved with two extra blocks of near-finish maps."""
    if len(levels) != 36 or set(progress) != {Path(f).stem for f in levels}:
        raise ValueError('Training map list mismatch')
    order = list(levels)
    random.Random(2029).shuffle(order)
    near = sorted(levels, key=lambda f: -progress[Path(f).stem])[:6]
    return [near] + [order[i:i+6] for i in range(0, 36, 6)] + [near[::-1]]


def rollout(pair, games, count, episode):
    from ippo_core import Rollout
    buffers = [{r: Rollout(count, pair.obs_dim) for r in ROLES} for _ in games.connections]
    for step in range(count):
        # Always draw actions in worker order, independent of browser timing.
        pending = []
        for i, obs in enumerate(games.observations):
            actions, logp, values = pair.act(obs)
            pending.append((obs, actions, logp, values))
            games.send(i, actions)
        for i, (obs, actions, logp, values) in enumerate(pending):
            result = games._receive(i, 'step')
            games.observations[i] = result['obs']
            last = result['terminated']
            v = dict.fromkeys(ROLES, 0.) if last else pair.values(result['final_obs'])
            for j, role in enumerate(ROLES):
                buffers[i][role].add(obs[role], actions[j], logp[role], values[role],
                    result['reward'], v[role], last, result['truncated'])
            if result['episode']:
                episode(i, step * len(buffers) + i + 1, result['episode'])
    return {r: Rollout.concatenate([b[r] for b in buffers]) for r in ROLES}


def run(root, variant, stop, smoke=False, resume=None, single_browser=False):
    import torch
    from ippo_core import IndependentPPO
    from train_levels import UPDATE_FIELDS
    torch.set_num_threads(1)
    if digest(PARENT) != PARENT_SHA:
        raise ValueError('Unexpected parent SHA-256')
    path = resume or PARENT
    pair, data = IndependentPPO.load(path, restore_rng=True)
    old = data['run_config']
    if (old.get('pure_origin_sha256') != PURE_SHA or old.get('demo_actions') or old.get('pool_demo_episodes')
            or old.get('demonstration_pretraining') or pair.feature_names != egocentric_names()):
        raise ValueError('Expected pure 354-feature IPPO')
    splits = json.loads((HERE/'level_sets.json').read_text(encoding='utf-8'))
    levels = splits['train']
    if levels != old['levels'] or set(levels).intersection(splits['validation'] + splits['test']):
        raise ValueError('Training split mismatch')
    if environment_fingerprint() != old['environment_fingerprint']:
        raise ValueError('Environment has changed')
    if resume and (old.get('fork_sha256') != PARENT_SHA or old.get('arm') != variant
                   or old.get('smoke') or old.get('block_steps') != 2048):
        raise ValueError('Need an actual block checkpoint of the same experiment')
    plan = schedule(levels, old['sampling_state']['progress'])
    length = 2048
    if smoke:
        plan, length = [plan[0][:2]], 128
    n = len(plan[0])
    start, completed = data['steps'], data['updates']
    pos = (start - 1_668_160) // (n*length)
    if pos < 0 or pos >= len(plan) or start != 1_668_160 + pos*n*length:
        raise ValueError('Only resume at an unfinished block boundary')
    pair.cfg.learning_rate = RATE
    for opt in pair.optimizers.values():
        for group in opt.param_groups:
            group['lr'] = RATE
    out = root/variant
    out.mkdir(parents=True, exist_ok=False)
    cfg = {k:old[k] for k in ('levels','seed','pure_origin_sha256','sampling_state','observation',
        'observation_size','rollout','max_steps','action_repeat','environment_fingerprint','entropy_coef')}
    cfg.update(trainer='finish_ippo.train', fork_sha256=PARENT_SHA, resume=str(path), parent_sha256=digest(path),
        start_steps=start, start_updates=completed, total_steps=1_668_160+n*length*len(plan), arm=variant,
        reward_condition=ARMS[variant], envs=n, ppo=asdict(pair.cfg), smoke=smoke, stall_steps=400,
        stall_disabled_at_joint=.8, block_steps=length, schedule=plan, demo_actions=0, pool_demo_episodes=0,
        single_browser=single_browser,
        source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    save_json_new(out/'config.json', cfg)
    stats = dict(status='running', env_steps=start, updates_completed=completed, steps_added=0, block=pos,
        successful_episodes=0, episodes_completed=0, block_cuts=0, outcomes=Counter(), level_episodes=Counter(),
        level_successes=Counter(), worker_errors=0)
    begun = time.monotonic()

    def summary():
        secs = time.monotonic() - begun
        stats.update(elapsed_seconds=secs, steps_per_second=stats['steps_added']/max(.001,secs))
        temp = out/'summary.tmp'
        temp.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(out/'training_summary.json')

    def save(tag):
        file = out/'checkpoints'/f"step_{stats['env_steps']:09d}_u{stats['updates_completed']:05d}_{tag}.pt"
        pair.save(file, steps=stats['env_steps'], updates=stats['updates_completed'], run_config=cfg)
        stats['latest_checkpoint'] = str(file.resolve())

    def episode(i, offset, row):
        level = Path(row['level']).stem
        if row['reason'] == 'block_cut':
            stats['block_cuts'] += 1
        else:
            stats['episodes_completed'] += 1
            stats['outcomes'][row['reason']] += 1
            stats['level_episodes'][level] += 1
            if row['success']:
                stats['successful_episodes'] += 1
                stats['level_successes'][level] += 1
        episodes.write(dict(episode=stats['episodes_completed']+stats['block_cuts'], worker=i,
                            env_steps=stats['env_steps']+offset, block=b+1, **row))

    games = None
    try:
        save('initial')
        summary()
        games = (SingleBrowser if single_browser else Workers)(cfg, out/'maps')
        with CsvLog(out/'episodes.csv', (*COLUMNS, *FIELDS, 'block')) as episodes, CsvLog(out/'updates.csv', UPDATE_FIELDS) as updates:
            for b in range(pos, len(plan)):
                games.start_block(plan[b], variant, length, pair.feature_names)
                for _ in range(length//cfg['rollout']):
                    metrics = pair.update(rollout(pair, games, cfg['rollout'], episode))
                    steps = n*cfg['rollout']
                    stats['env_steps'] += steps
                    stats['steps_added'] += steps
                    stats['updates_completed'] += 1
                    for role in ROLES:
                        if not all(math.isfinite(x) for x in metrics[role].values()):
                            raise ValueError('Nonfinite update')
                        updates.write(dict(update=stats['updates_completed'], role=role, env_steps=stats['env_steps'],
                                           rollout_steps=steps, **metrics[role]))
                    summary()
                    print(f"{variant} {stats['env_steps']}/{cfg['total_steps']} | {stats['steps_per_second']:.1f} steps/s"
                          f" | {stats['successful_episodes']}/{stats['episodes_completed']} wins", flush=True)
                    if stop.requested or (root/'STOP').exists():
                        save('stopped')
                        stats['status'] = 'stopped'
                        return False
                stats['block'] = b+1
                save('final' if b+1==len(plan) else 'block')
                summary()
            stats['status'] = 'complete'
            return True
    except BaseException:
        stats.update(status='error', error=traceback.format_exc())
        raise
    finally:
        summary()
        if games:
            games.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--single-browser', action='store_true', help='Use one browser and separate pages for all environments.')
    args = parser.parse_args()
    if args.resume and (args.smoke or not args.arm):
        parser.error('Specify --arm to resume a completed block')
    with StopRequest() as stop:
        for arm in ([args.arm] if args.arm else ARMS):
            if stop.requested or (args.out/'STOP').exists() or not run(args.out, arm, stop, args.smoke, args.resume, args.single_browser):
                break


if __name__ == '__main__':
    main()
