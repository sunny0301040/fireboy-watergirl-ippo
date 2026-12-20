"""Train one batch of pure IPPO with frontier starts.

Usage: python -m frontier_ippo.train --targets forest_03 forest_03_1 --review forest_12 [--init CHECKPOINT] [options]

The policy starts from --init (default: the pure "mixed" checkpoint, 1,827,904 steps, no demonstrations), with fresh
Adam optimizers. Target levels take --target-share of the episodes, the review levels the rest; a target level's
weight grows with how rarely it is cleared from the spawn. On target levels, --start-share of the episodes begin at a
high-progress cell of the archive (states this run's own episodes or its explorers reached, restored by replaying their
action strings); review levels always begin at the spawn. Rewards are joint_progress_v1 times --reward-scale; while
the discount or reward scale differs from the parent checkpoint's, the first --critic-warmup steps train only the
critic. Checkpoints keep the firewater.ippo.v1 format, so evaluate_levels.py and team_ippo tools can load them.
Steps from replays and explorers are logged but not counted as training steps.

--enabling adds frontier_ippo/enabling.py's credit to the reward of the role that switched on a lever/pusher ->
platform group its partner then used (and charges it for a release that killed the partner). The team reward stays
shared and recorded as joint_progress_v1; each role keeps its own actor, critic and optimizer.

--no-wall makes the team reward read frontier_ippo/nowall.py's door distance, which never reads through a wall (a
closed tile may not read closer than the last ordinary tile); the reward is then recorded as joint_progress_v1_nowall.
The observation is unchanged, so checkpoints of either reward continue each other. episodes.csv keeps progress and
joint_progress as door_distance measures them and adds the no-wall values and each role's capped and leaking steps.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import traceback

from features import ROLES, egocentric_names
from team_ippo.reward import NAME, PARTS
from team_ippo.train import PURE_SHA, digest
from workflow_utils import HERE, CsvLog, StopRequest, environment_fingerprint, new_directory, save_json_new
from .archive import Archive
from .enabling import ASSIST, CAP, FAILURE, FIELDS as ENABLING_FIELDS, HOLD, HOLD_CAP
from .games import FrontierGames
from .nowall import FIELDS as NOWALL_FIELDS, LEAK_TILES, NAME as NOWALL_NAME
from .ppo import FIELDS, update

MIXED = HERE / 'ippo_levels_run_mixed_20261219_1119' / 'checkpoints' / 'step_001827904_u02381_final.pt'
MIXED_SHA = '0db84665d726ae9641e3a4cb8e85d0c5363a646b1e11f541213f995ba0035f0a'
REWARDS = (NAME, NOWALL_NAME)  # joint_progress_v1 and the same reward read without looking through walls
COLUMNS = ('episode', 'worker', 'env_steps', 'level', 'episode_steps', 'team_return', 'success', 'reason', 'gems_collected',
           'switches_activated', 'wall_seconds', 'progress', 'joint_progress', 'error', *PARTS,
           'start', 'start_steps', 'start_key', 'start_outcome', *ENABLING_FIELDS, *NOWALL_FIELDS)
EXPLORE_COLUMNS = ('report', 'env_steps', 'level', 'origin', 'replay_steps', 'explore_steps', 'new_cells', 'success',
                   'ended_in_replay', 'seconds')


def resolve(names, files):
    """Level stems or files -> training-set files; held-out levels are refused."""
    by_stem = {Path(f).stem: f for f in files}
    out = []
    for name in names:
        stem = Path(name).stem
        if stem not in by_stem:
            raise SystemExit(f'{name} is not a training level (validation and test levels stay held out).')
        out.append(by_stem[stem])
    return out


def check_lineage(path, data):
    """Only pure checkpoints: the seed-2029 V8 run, its joint-progress continuations (either reading of the distance),
    or this trainer's output."""
    cfg = data['run_config'] or {}
    sha = digest(path)
    if cfg.get('demonstration_pretraining') or cfg.get('pool_demo_episodes') or cfg.get('demo_actions') or cfg.get('bc_demos'):
        raise SystemExit('Checkpoints trained with demonstrations are not pure IPPO.')
    pure = sha == PURE_SHA or (cfg.get('pure_origin_sha256') == PURE_SHA and cfg.get('reward_condition') in REWARDS)
    if not pure:
        raise SystemExit('Expected the pure seed-2029 lineage (pure_origin_sha256 and joint_progress_v1 or its no-wall reading).')
    if data['feature_names'] != egocentric_names() or cfg.get('observation', 'ego') != 'ego':
        raise SystemExit('Expected the 354-dimensional ego observation.')
    return sha


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--targets', nargs='+', required=True, help='Training levels to learn (stems or files).')
    parser.add_argument('--review', nargs='*', default=[], help='Already cleared levels kept in the mix.')
    parser.add_argument('--init', type=Path, default=MIXED, help='Weights to start from (fresh optimizers).')
    parser.add_argument('--archive', type=Path, help='Archive of an earlier batch to continue.')
    parser.add_argument('--steps', type=int, default=300_000, help='Training steps in this batch.')
    parser.add_argument('--envs', type=int, default=6)
    parser.add_argument('--explorers', type=int, default=1, help='Go-Explore processes on the target levels (0 disables).')
    parser.add_argument('--explore-steps', type=int, default=40)
    parser.add_argument('--target-share', type=float, default=.7)
    parser.add_argument('--start-share', type=float, default=.5, help='Share of target episodes that begin at an archived cell.')
    parser.add_argument('--start-budget', type=int, default=400, help='Episode length after an archived start.')
    parser.add_argument('--stop-win', type=float, default=.6,
                        help='Stop early once every target clears this often from the spawn (recent average, >= 10 spawn episodes).')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=.997)
    parser.add_argument('--gae-lambda', type=float, default=.95)
    parser.add_argument('--entropy', type=float, default=.01)
    parser.add_argument('--reward-scale', type=float, default=.1)
    parser.add_argument('--critic-warmup', type=int, default=20_000)
    parser.add_argument('--rollout', type=int, default=128)
    parser.add_argument('--minibatch', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--target-kl', type=float, default=.03)
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--stall-steps', type=int, default=400)
    parser.add_argument('--level-switch-every', type=int, default=5, help='Episodes per level before drawing another '
                        '(a switch reloads the page; archived starts make episodes short).')
    parser.add_argument('--pool-every', type=int, default=2, help='Updates between start-pool broadcasts.')
    parser.add_argument('--checkpoint-every', type=int, default=20)
    parser.add_argument('--enabling', action='store_true',
                        help="Add the enabling credit (frontier_ippo/enabling.py) to the operator's own reward.")
    parser.add_argument('--no-wall', action='store_true',
                        help='Reward reads the door distance without looking through walls (frontier_ippo/nowall.py).')
    parser.add_argument('--seed', type=int, default=2029)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    import torch
    from ippo_core import IndependentPPO, PPOConfig
    torch.set_num_threads(1)
    sets = json.loads((HERE/'level_sets.json').read_text(encoding='utf-8'))
    targets, review = resolve(args.targets, sets['train']), resolve(args.review, sets['train'])
    if set(targets) & set(review) or len(set(targets)) != len(targets):
        parser.error('A level is listed twice.')
    levels = targets + review
    if args.steps < 2 or args.envs < 1 or not 0 <= args.start_share <= 1 or not 0 < args.target_share <= 1:
        parser.error('Invalid step count, worker count or shares.')
    pair, data = IndependentPPO.load(args.init, restore_rng=True)
    parent_sha = check_lineage(args.init, data)
    prev = data['run_config'] or {}
    start, update_count = data['steps'], data['updates']
    old_gamma, old_scale = data['ppo_config']['gamma'], prev.get('reward_scale', 1.)
    warmup = args.critic_warmup if (old_gamma != args.gamma or old_scale != args.reward_scale) else 0
    pair.cfg = PPOConfig(hidden_size=pair.cfg.hidden_size, learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda,
                         clip_range=.2, entropy_coef=args.entropy, value_coef=.5, max_grad_norm=.5, epochs=args.epochs,
                         minibatch_size=args.minibatch, target_kl=args.target_kl)
    pair.optimizers = {role: torch.optim.Adam(pair.models[role].parameters(), lr=args.lr, eps=1e-5) for role in ROLES}
    out = args.out or new_directory('ippo_levels_run_frontier')
    out.mkdir(parents=True, exist_ok=True)
    archive = Archive.load(args.archive) if args.archive else Archive()
    cfg = dict(trainer='frontier_ippo.train', levels=levels, targets=targets, review=review, action_repeat=8,
               max_steps=args.max_steps, stall_steps=args.stall_steps, level_switch_every=args.level_switch_every,
               rollout=args.rollout, seed=args.seed, observation='ego', observation_size=pair.obs_dim,
               reward_condition=NOWALL_NAME if args.no_wall else NAME, nowall=args.no_wall,
               nowall_leak_tiles=LEAK_TILES if args.no_wall else None,
               reward_scale=args.reward_scale, ppo=vars(pair.cfg).copy(), entropy_coef=args.entropy,
               envs=args.envs, explorers=args.explorers, explore_steps=args.explore_steps, target_share=args.target_share,
               start_share=args.start_share, start_budget=args.start_budget, critic_warmup=warmup, stop_win=args.stop_win,
               pure_origin_sha256=PURE_SHA, pool_demo_episodes=0, demo_actions=0, init=str(args.init.resolve()),
               parent_sha256=parent_sha, parent_trainer=prev.get('trainer'), start_steps=start, start_updates=update_count,
               total_steps=start + args.steps, archive_source=str(args.archive.resolve()) if args.archive else None,
               source_sha256={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
               environment_fingerprint=environment_fingerprint(), run_directory=str(out.resolve()),
               checkpoint_every=args.checkpoint_every, enabling=args.enabling,
               enabling_credit=dict(assist=ASSIST, hold=HOLD, hold_cap=HOLD_CAP, failure=FAILURE, cap=CAP) if args.enabling else None)
    save_json_new(out/'config.json', cfg)
    started = time.monotonic()
    stats = dict(status='starting', env_steps=start, updates_completed=update_count, steps_added=0, worker_errors=0,
                 episodes_completed=0, successful_episodes=0, outcomes=Counter(), starts=Counter(), replay_steps=0,
                 explore_reports=0, explore_steps=0, explore_replay_steps=0, explore_successes=0,
                 levels={Path(f).stem: dict(spawn_episodes=0, spawn_wins=0, archive_episodes=0, archive_wins=0,
                                            spawn_win_rate=0., best_joint=0.) for f in levels},
                 latest_checkpoint=None, stopped_early=False,
                 enabling=dict(fireboy=0., watergirl=0., assists=0, holds=0, failures=0, episodes_with_assist=0)
                 if args.enabling else None,
                 nowall=dict(**{f'{kind}_{role}': 0 for kind in ('capped', 'leaks') for role in ROLES}, episodes_with_leak=0)
                 if args.no_wall else None)

    def level_weights():
        rate = lambda f: stats['levels'][Path(f).stem]['spawn_win_rate']
        raw = {f: .25 + (1. - rate(f)) for f in targets}
        total = sum(raw.values())
        weights = [args.target_share * raw[f] / total for f in targets]
        if review:
            weights += [(1. - args.target_share) / len(review)] * len(review)
        else:
            weights = [w / args.target_share for w in weights]
        return weights

    def save_summary():
        elapsed = time.monotonic() - started
        stats.update(elapsed_seconds=elapsed, steps_per_second=stats['steps_added'] / max(elapsed, .001),
                     archive={Path(f).stem: archive.summary(f) for f in levels})
        tmp = out/'training_summary.tmp.json'
        tmp.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(out/'training_summary.json')

    def checkpoint(label):
        path = out/'checkpoints'/f"step_{stats['env_steps']:09d}_u{stats['updates_completed']:05d}_{label}.pt"
        pair.save(path, steps=stats['env_steps'], updates=stats['updates_completed'], run_config=cfg)
        archive.save(out/'archive.json')
        stats['latest_checkpoint'] = str(path.resolve())
        print('Checkpoint', path, flush=True)

    def pools():
        train = {f: dict(share=args.start_share, cells=archive.train_pool(f)) for f in targets}  # review levels: spawn only
        explore = {f: archive.explore_pool(f) for f in targets}
        return train, explore

    def on_result(i, offset, result):
        restart = result.get('restart')
        if restart:
            archive.record_start(restart)
            stats['starts'][restart['outcome']] += 1
            stats['replay_steps'] += restart['replay_steps']
        if result.get('report'):
            archive.add(result['report'], 'train')
        row = result['episode']
        if not row:
            return
        if row.get('error'):
            stats['worker_errors'] += 1
            print('Browser restarted', i, row['error'], flush=True)
            return
        level = stats['levels'][Path(row['level']).stem]
        stats['episodes_completed'] += 1
        stats['outcomes'][row['reason']] += 1
        if row['start'] == 'spawn':
            level['spawn_episodes'] += 1
            level['spawn_wins'] += row['success']
            level['spawn_win_rate'] = .8 * level['spawn_win_rate'] + .2 * row['success']
        else:
            level['archive_episodes'] += 1
            level['archive_wins'] += row['success']
        level['best_joint'] = max(level['best_joint'], row['joint_progress'])
        credit = stats['enabling']
        if credit is not None and 'enable_fireboy' in row:
            for role in ROLES:
                credit[role] = round(credit[role] + row[f'enable_{role}'], 4)
            for key in ('assists', 'holds', 'failures'):
                credit[key] += row[f'enable_{key}']
            credit['episodes_with_assist'] += row['enable_assists'] > 0
        walls = stats['nowall']
        if walls is not None and 'nowall_leaks_fireboy' in row:
            for kind in ('capped', 'leaks'):
                for role in ROLES:
                    walls[f'{kind}_{role}'] += row[f'nowall_{kind}_{role}']
            walls['episodes_with_leak'] += any(row[f'nowall_leaks_{role}'] for role in ROLES)
        if row['success']:
            stats['successful_episodes'] += 1
            print('Clear', Path(row['level']).stem, row['start'], row['start_steps'], row['episode_steps'], flush=True)
        episodes.write(dict(episode=stats['episodes_completed'], worker=i, env_steps=stats['env_steps'] + offset, **row))

    def learned():
        rows = [stats['levels'][Path(f).stem] for f in targets]
        return all(r['spawn_episodes'] >= 10 and r['spawn_win_rate'] >= args.stop_win for r in rows)

    games = None
    try:
        checkpoint('initial')
        save_summary()
        games = FrontierGames(cfg, out/'maps', level_weights())
        if games.names != pair.feature_names:
            raise ValueError('Live encoder differs from checkpoint.')
        games.broadcast(*pools())
        stats['status'] = 'running'
        with CsvLog(out/'episodes.csv', COLUMNS) as episodes, CsvLog(out/'updates.csv', FIELDS) as updates, \
                CsvLog(out/'explore.csv', EXPLORE_COLUMNS) as explore_log, StopRequest() as stop:
            from .collect import collect
            while stats['steps_added'] < args.steps and not stop.requested and not (out/'STOP').exists():
                remaining = args.steps - stats['steps_added']
                batch = min(cfg['envs'] * cfg['rollout'], remaining)
                if remaining - batch == 1:
                    batch -= 1
                rollouts = collect(pair, games, batch, args.reward_scale, on_result)
                critic_only = stats['steps_added'] < warmup
                metrics = update(pair, rollouts, critic_only=critic_only)
                stats['env_steps'] += batch
                stats['steps_added'] += batch
                stats['updates_completed'] += 1
                for role in ROLES:
                    if not all(math.isfinite(v) for v in metrics[role].values() if isinstance(v, (int, float))):
                        raise ValueError('Non-finite PPO metrics')
                    updates.write(dict(update=stats['updates_completed'], role=role, env_steps=stats['env_steps'],
                                       rollout_steps=batch, **metrics[role]))
                for report in games.explorer_reports():
                    new = archive.add(report, 'explore') if report['cells'] else 0
                    stats['explore_reports'] += 1
                    stats['explore_steps'] += report['explore_steps']
                    stats['explore_replay_steps'] += report['replay_steps']
                    stats['explore_successes'] += report['success']
                    explore_log.write(dict(report=stats['explore_reports'], env_steps=stats['env_steps'], level=report['level'],
                                           origin=report['origin'], replay_steps=report['replay_steps'],
                                           explore_steps=report['explore_steps'], new_cells=new, success=report['success'],
                                           ended_in_replay=int(report['ended_in_replay']), seconds=round(report['seconds'], 2)))
                games.weights[:] = level_weights()
                if (stats['updates_completed'] - update_count) % args.pool_every == 0:
                    games.broadcast(*pools())
                if (stats['updates_completed'] - update_count) % args.checkpoint_every == 0:
                    checkpoint('periodic')
                save_summary()
                print(f"{stats['steps_added']}/{args.steps} | {stats['steps_per_second']:.1f} steps/s | "
                      f"{'critic warm-up | ' if critic_only else ''}episodes {stats['episodes_completed']} | "
                      f"wins {stats['successful_episodes']} | starts {dict(stats['starts'])} | errors {stats['worker_errors']}"
                      + (f" | enabling assists {stats['enabling']['assists']}" if stats['enabling'] else '')
                      + (f" | capped 10+ tiles {stats['nowall']['leaks_fireboy'] + stats['nowall']['leaks_watergirl']}"
                         if stats['nowall'] else ''),
                      flush=True)
                if not critic_only and learned():
                    stats['stopped_early'] = True
                    print('Every target clears from the spawn; stopping early.', flush=True)
                    break
        complete = stats['steps_added'] >= args.steps or stats['stopped_early']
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
